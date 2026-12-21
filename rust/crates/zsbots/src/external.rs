//! [`ExternalBot`]: drives a bot process that speaks `docs/BOT_PROTOCOL.md` on stdio, behind the
//! same [`Bot`] interface as in-process bots.
//!
//! * The command runs as `sh -c <command>` in its own process group (so the bot and everything it
//!   starts can be killed together), with stdin/stdout piped and stderr sent to a log file (or
//!   discarded).
//! * [`Bot::init`] spawns it, sends `init` and waits for `ready` (with a timeout).
//! * Every observation is sent as one `state` line; the bot must answer with exactly one
//!   `action` line. Lines that are not protocol JSON are counted and ignored. The answer must come
//!   within the reply timeout.
//! * A bot that dies, closes its stdout, never says `ready` or misses the reply timeout is
//!   **failed**: it is killed and sends nothing for the rest of the game; [`Bot::failure`] says
//!   why. Nothing here ever blocks longer than the timeouts.
//!
//! The arena measures think time around [`ExternalBot::act_line`]: from writing the state to
//! reading the action.

use crate::bot::{Bot, BotContext};
use crate::obs::Observation;
use crate::sys;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct ExternalOptions {
    /// Working directory of the process (created if missing). `None`: the current directory.
    pub workdir: Option<PathBuf>,
    /// File that receives the bot's stderr. `None`: discarded.
    pub stderr_log: Option<PathBuf>,
    /// How long the bot may take to answer `init` with `ready`.
    pub ready_timeout: Duration,
    /// How long the bot may take to answer one `state`.
    pub reply_timeout: Duration,
    /// How long the bot gets to exit after `end` before it is killed.
    pub end_grace: Duration,
    /// Extra environment variables.
    pub env: Vec<(String, String)>,
    /// Longest accepted stdout line in bytes (longer lines are discarded as garbage).
    pub max_line: usize,
}

impl Default for ExternalOptions {
    fn default() -> Self {
        ExternalOptions {
            workdir: None,
            stderr_log: None,
            ready_timeout: Duration::from_secs(30),
            reply_timeout: Duration::from_secs(5),
            end_grace: Duration::from_millis(1000),
            env: Vec::new(),
            max_line: 4 << 20,
        }
    }
}

/// Counters about how the bot used the protocol.
#[derive(Clone, Debug, Default)]
pub struct ExternalStats {
    /// States answered.
    pub replies: u64,
    /// Lines that were not protocol messages (not JSON, no `type`, wrong type, overlong).
    pub garbage_lines: u64,
    /// `action` replies without the state's `tick` (or a later one); they are used anyway.
    pub tick_mismatches: u64,
    /// `action` replies for an earlier state than the current one (a bot that answered a state
    /// twice); they are skipped, so later replies stay matched to their states.
    pub stale_replies: u64,
    /// `action` values outside `null` / `1..=5` (treated as "send nothing").
    pub invalid_actions: u64,
    /// Sum of the bot's self-reported `ms`.
    pub reported_ms: f64,
}

enum FromReader {
    Line(String),
    Overlong,
    Eof,
}

struct Proc {
    child: Child,
    pgid: i32,
    slot: Option<usize>,
    stdin: Option<ChildStdin>,
    rx: Receiver<FromReader>,
    reader: Option<JoinHandle<()>>,
    eof: bool,
}

/// A protocol bot in a child process. See the module docs.
pub struct ExternalBot {
    label: String,
    command: String,
    opts: ExternalOptions,
    proc: Option<Proc>,
    name: Option<String>,
    failure: Option<String>,
    note: Option<String>,
    stats: ExternalStats,
    garbage_samples: Vec<String>,
}

/// What came of one state.
#[derive(Clone, Debug, PartialEq)]
pub struct Reply {
    /// The action to send (`None`: send nothing).
    pub action: Option<u8>,
    /// Whether the bot answered at all (false: it is failed now, or the arena is stopping).
    pub answered: bool,
}

impl ExternalBot {
    pub fn new(label: &str, command: &str, opts: ExternalOptions) -> ExternalBot {
        ExternalBot {
            label: label.to_string(),
            command: command.to_string(),
            opts,
            proc: None,
            name: None,
            failure: None,
            note: None,
            stats: ExternalStats::default(),
            garbage_samples: Vec::new(),
        }
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn stats(&self) -> &ExternalStats {
        &self.stats
    }

    /// The first few garbage lines (for diagnostics).
    pub fn garbage_samples(&self) -> &[String] {
        &self.garbage_samples
    }

    /// The child's process id while it runs.
    pub fn pid(&self) -> Option<u32> {
        self.proc.as_ref().map(|p| p.child.id())
    }

    fn fail(&mut self, reason: String) {
        if self.failure.is_none() {
            self.failure = Some(reason);
        }
        self.kill();
    }

    /// Kills the process group right away and reaps the child.
    fn kill(&mut self) {
        if let Some(mut proc) = self.proc.take() {
            // Group first, while the leader is unreaped (its id cannot be reused yet).
            sys::kill_group(proc.pgid, sys::SIGKILL);
            let _ = proc.child.kill();
            let _ = proc.child.wait();
            if let Some(slot) = proc.slot {
                sys::unregister_child_group(slot);
            }
            drop(proc.stdin.take());
            if let Some(reader) = proc.reader.take() {
                // The pipe is closed now that every process of the group is gone, unless a
                // grandchild escaped into another group; do not wait for it in that case.
                let deadline = Instant::now() + Duration::from_millis(500);
                while !reader.is_finished() && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(5));
                }
                if reader.is_finished() {
                    let _ = reader.join();
                }
            }
        }
    }

    fn spawn(&mut self) -> Result<(), String> {
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c").arg(&self.command);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped());
        match &self.opts.stderr_log {
            Some(path) => {
                if let Some(dir) = path.parent() {
                    let _ = std::fs::create_dir_all(dir);
                }
                let file = std::fs::File::create(path)
                    .map_err(|e| format!("cannot create {}: {e}", path.display()))?;
                cmd.stderr(Stdio::from(file));
            }
            None => {
                cmd.stderr(Stdio::null());
            }
        }
        if let Some(dir) = &self.opts.workdir {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
            cmd.current_dir(dir);
        }
        for (k, v) in &self.opts.env {
            cmd.env(k, v);
        }
        cmd.process_group(0);
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("cannot start '{}': {e}", self.command))?;
        let pgid = child.id() as i32;
        let slot = sys::register_child_group(pgid);
        let stdout = child.stdout.take().expect("piped stdout");
        let stdin = child.stdin.take();
        let (tx, rx) = mpsc::channel();
        let max_line = self.opts.max_line;
        let reader = std::thread::Builder::new()
            .name(format!("ext-{}", self.label))
            .spawn(move || read_lines(stdout, max_line, tx))
            .map_err(|e| format!("cannot start reader thread: {e}"))?;
        self.proc = Some(Proc {
            child,
            pgid,
            slot,
            stdin,
            rx,
            reader: Some(reader),
            eof: false,
        });
        Ok(())
    }

    fn write_line(&mut self, line: &str) -> Result<(), String> {
        let proc = self.proc.as_mut().ok_or("not running")?;
        let stdin = proc.stdin.as_mut().ok_or("stdin closed")?;
        let mut bytes = Vec::with_capacity(line.len() + 1);
        bytes.extend_from_slice(line.as_bytes());
        bytes.push(b'\n');
        stdin
            .write_all(&bytes)
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("cannot write to the bot: {e}"))
    }

    /// Waits for the next protocol message of type `want` until `deadline` (for `action`, one
    /// that is not stale: see [`ExternalStats::stale_replies`]). `Err` describes why none came;
    /// `Ok(None)` means the arena is stopping.
    fn wait_for(
        &mut self,
        want: &str,
        tick: Option<i32>,
        deadline: Instant,
    ) -> Result<Option<Value>, String> {
        loop {
            if sys::stop_requested() {
                return Ok(None);
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(format!("no '{want}' within the timeout"));
            }
            let slice = (deadline - now).min(Duration::from_millis(100));
            let proc = self.proc.as_mut().ok_or("not running")?;
            match proc.rx.recv_timeout(slice) {
                Ok(FromReader::Line(line)) => {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    match serde_json::from_str::<Value>(trimmed) {
                        Ok(v) if v.get("type").and_then(Value::as_str) == Some(want) => {
                            let stale = match (tick, v.get("tick").and_then(Value::as_i64)) {
                                (Some(now), Some(t)) => t < now as i64,
                                _ => false,
                            };
                            if !stale {
                                return Ok(Some(v));
                            }
                            self.stats.stale_replies += 1;
                        }
                        _ => self.garbage(trimmed),
                    }
                }
                Ok(FromReader::Overlong) => self.garbage("<overlong line>"),
                Ok(FromReader::Eof) | Err(RecvTimeoutError::Disconnected) => {
                    proc.eof = true;
                    let status = wait_briefly(&mut proc.child, Duration::from_millis(200));
                    return Err(format!("closed its stdout ({status})"));
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
        }
    }

    fn garbage(&mut self, line: &str) {
        self.stats.garbage_lines += 1;
        if self.garbage_samples.len() < 5 {
            let mut sample: String = line.chars().take(200).collect();
            if line.len() > 200 {
                sample.push('…');
            }
            self.garbage_samples.push(sample);
        }
    }

    /// Starts the process and does the `init` / `ready` handshake. On failure the bot is failed
    /// (see [`Bot::failure`]).
    pub fn start(&mut self, ctx: &BotContext) {
        if self.proc.is_some() || self.failure.is_some() {
            return;
        }
        if let Err(e) = self.spawn() {
            self.failure = Some(e);
            return;
        }
        let init = json!({"type": "init", "bot_id": ctx.me, "tick_ms": ctx.tick_ms}).to_string();
        if let Err(e) = self.write_line(&init) {
            self.fail(e);
            return;
        }
        let deadline = Instant::now() + self.opts.ready_timeout;
        match self.wait_for("ready", None, deadline) {
            Ok(Some(ready)) => {
                if let Some(name) = ready.get("name").and_then(Value::as_str) {
                    self.name = Some(name.to_string());
                }
            }
            Ok(None) => self.fail("arena stopped during start-up".to_string()),
            Err(e) => self.fail(format!("start-up: {e}")),
        }
    }

    /// Sends one protocol `state` line (`tick` is that state's tick) and waits for the answer.
    pub fn act_line(&mut self, state_line: &str, tick: i32) -> Reply {
        let silent = Reply {
            action: None,
            answered: false,
        };
        if self.failure.is_some() || self.proc.is_none() {
            return silent;
        }
        if let Err(e) = self.write_line(state_line) {
            self.fail(format!("tick {tick}: {e}"));
            return silent;
        }
        let deadline = Instant::now() + self.opts.reply_timeout;
        match self.wait_for("action", Some(tick), deadline) {
            Ok(Some(reply)) => {
                self.stats.replies += 1;
                if reply.get("tick").and_then(Value::as_i64) != Some(tick as i64) {
                    self.stats.tick_mismatches += 1;
                }
                if let Some(ms) = reply.get("ms").and_then(Value::as_f64) {
                    self.stats.reported_ms += ms;
                }
                self.note = reply
                    .get("note")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let action = match reply.get("action") {
                    None | Some(Value::Null) => None,
                    Some(v) => match v.as_u64() {
                        Some(a @ 1..=5) => Some(a as u8),
                        _ => {
                            self.stats.invalid_actions += 1;
                            None
                        }
                    },
                };
                Reply {
                    action,
                    answered: true,
                }
            }
            Ok(None) => silent,
            Err(e) => {
                self.fail(format!("tick {tick}: {e}"));
                silent
            }
        }
    }

    /// Sends `end`, gives the bot [`ExternalOptions::end_grace`] to exit, then kills whatever is
    /// left of its process group.
    pub fn shutdown(&mut self) {
        let Some(proc) = self.proc.as_mut() else {
            return;
        };
        if let Some(stdin) = proc.stdin.as_mut() {
            let _ = stdin.write_all(b"{\"type\":\"end\"}\n");
            let _ = stdin.flush();
        }
        drop(proc.stdin.take());
        // Wait for EOF on stdout: every process holding the pipe has exited (or closed it).
        let deadline = Instant::now() + self.opts.end_grace;
        while !proc.eof && Instant::now() < deadline {
            match proc.rx.recv_timeout(Duration::from_millis(20)) {
                Ok(FromReader::Eof) | Err(RecvTimeoutError::Disconnected) => proc.eof = true,
                _ => {}
            }
        }
        self.kill();
    }
}

impl Bot for ExternalBot {
    fn name(&self) -> String {
        self.name.clone().unwrap_or_else(|| self.label.clone())
    }

    fn init(&mut self, ctx: &BotContext) {
        self.start(ctx);
    }

    fn act(&mut self, obs: &Observation, _budget: Duration) -> Option<u8> {
        let line = obs.to_json().to_string();
        self.act_line(&line, obs.tick).action
    }

    fn note(&self) -> Option<String> {
        self.note.clone()
    }

    fn failure(&self) -> Option<String> {
        self.failure.clone()
    }

    fn finish(&mut self) {
        self.shutdown();
    }
}

impl Drop for ExternalBot {
    fn drop(&mut self) {
        self.kill();
    }
}

fn wait_briefly(child: &mut Child, limit: Duration) -> String {
    let deadline = Instant::now() + limit;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.to_string(),
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            Ok(None) => return "still running".to_string(),
            Err(e) => return format!("wait failed: {e}"),
        }
    }
}

/// Splits the bot's stdout into lines of at most `max_line` bytes.
fn read_lines(stdout: impl Read, max_line: usize, tx: mpsc::Sender<FromReader>) {
    let mut reader = BufReader::with_capacity(1 << 16, stdout);
    let mut line: Vec<u8> = Vec::new();
    let mut overlong = false;
    loop {
        let chunk = match reader.fill_buf() {
            Ok([]) => break,
            Ok(chunk) => chunk,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        };
        let (used, complete) = match chunk.iter().position(|&b| b == b'\n') {
            Some(i) => (i + 1, true),
            None => (chunk.len(), false),
        };
        if !overlong {
            let take = if complete { used - 1 } else { used };
            if line.len() + take > max_line {
                overlong = true;
                line.clear();
            } else {
                line.extend_from_slice(&chunk[..take]);
            }
        }
        reader.consume(used);
        if complete {
            let message = if overlong {
                FromReader::Overlong
            } else {
                if line.last() == Some(&b'\r') {
                    line.pop();
                }
                FromReader::Line(String::from_utf8_lossy(&line).into_owned())
            };
            line.clear();
            overlong = false;
            if tx.send(message).is_err() {
                return;
            }
        }
    }
    if !line.is_empty() && !overlong {
        let _ = tx.send(FromReader::Line(String::from_utf8_lossy(&line).into_owned()));
    }
    let _ = tx.send(FromReader::Eof);
}
