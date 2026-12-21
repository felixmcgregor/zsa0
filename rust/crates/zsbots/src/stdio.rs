//! Serves an in-process [`Bot`] as a `docs/BOT_PROTOCOL.md` stdio process, so the same bot runs
//! in the arena as an external process (`stdio:<label>=zs-bot <spec>`) and on the real engine
//! through `dotnet/SignalRShim`.
//!
//! * `init` -> [`Bot::init`] with a [`BotContext`] whose settings are
//!   [`Settings::competition`] unless [`ServeOptions::settings`] says otherwise (the protocol does
//!   not carry settings), then `ready` with [`Bot::name`].
//! * every `state` -> exactly one `action` line, also when the state cannot be parsed or the bot
//!   panics (then `action` is `null`). The bot gets `budget` =
//!   [`ServeOptions::budget`], default three quarters of `tick_ms`. Its [`Bot::note`] goes into an
//!   extra `note` key (ignored by drivers that do not know it).
//! * `end` or EOF -> [`Bot::finish`] and return.
//!
//! Diagnostics go to stderr; stdout only carries protocol lines.

use crate::bot::{Bot, BotContext};
use crate::bots::Registry;
use crate::obs::Observation;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};
use zooscape::engine::settings::Settings;

#[derive(Clone, Debug)]
pub struct ServeOptions {
    /// Settings the bot is told about (default: the competition settings).
    pub settings: Settings,
    /// Time budget per state; `None`: `3/4 * tick_ms` from the `init` message.
    pub budget: Option<Duration>,
}

impl Default for ServeOptions {
    fn default() -> Self {
        ServeOptions {
            settings: Settings::competition(),
            budget: None,
        }
    }
}

/// Serves `bot` on stdin/stdout with default options until `end` or EOF.
pub fn serve(bot: Box<dyn Bot>) -> io::Result<()> {
    serve_with(bot, &ServeOptions::default())
}

/// [`serve`] with options.
pub fn serve_with(bot: Box<dyn Bot>, opts: &ServeOptions) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    serve_io(bot, opts, stdin.lock(), stdout.lock())
}

fn write_line(out: &mut impl Write, value: &Value) -> io::Result<()> {
    let mut line = value.to_string();
    line.push('\n');
    out.write_all(line.as_bytes())?;
    out.flush()
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic".to_string())
}

/// The protocol loop over any reader/writer (used by tests).
pub fn serve_io(
    mut bot: Box<dyn Bot>,
    opts: &ServeOptions,
    input: impl BufRead,
    mut output: impl Write,
) -> io::Result<()> {
    let mut budget = opts.budget.unwrap_or(Duration::from_millis(150));
    let mut initialized = false;
    for line in input.lines() {
        let line = match line {
            Ok(line) => line,
            Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                eprintln!("[zs-bot] ignoring a line that is not UTF-8");
                continue;
            }
            Err(e) => return Err(e),
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let message: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[zs-bot] ignoring unparseable line: {e}");
                continue;
            }
        };
        match message.get("type").and_then(Value::as_str) {
            Some("init") => {
                if initialized {
                    eprintln!("[zs-bot] ignoring a second init");
                    continue;
                }
                let me = message
                    .get("bot_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let tick_ms = message.get("tick_ms").and_then(Value::as_u64).unwrap_or(200);
                if opts.budget.is_none() {
                    budget = Duration::from_millis((tick_ms * 3 / 4).max(1));
                }
                let ctx = BotContext {
                    me,
                    tick_ms,
                    settings: opts.settings.clone(),
                };
                if let Err(p) = catch_unwind(AssertUnwindSafe(|| bot.init(&ctx))) {
                    eprintln!("[zs-bot] init panicked: {}", panic_text(&*p));
                }
                initialized = true;
                write_line(&mut output, &json!({"type": "ready", "name": bot.name()}))?;
            }
            Some("state") => {
                let tick = message.get("tick").and_then(Value::as_i64).unwrap_or(0);
                let started = Instant::now();
                let action = match Observation::from_json(&message) {
                    Ok(obs) => match catch_unwind(AssertUnwindSafe(|| bot.act(&obs, budget))) {
                        Ok(action) => action,
                        Err(p) => {
                            eprintln!("[zs-bot] tick {tick}: act panicked: {}", panic_text(&*p));
                            None
                        }
                    },
                    Err(e) => {
                        eprintln!("[zs-bot] tick {tick}: {e}");
                        None
                    }
                };
                let ms = started.elapsed().as_secs_f64() * 1000.0;
                let mut reply = json!({
                    "type": "action",
                    "tick": tick,
                    "action": action,
                    "ms": (ms * 1000.0).round() / 1000.0,
                });
                if let Some(note) = bot.note() {
                    reply["note"] = Value::String(note);
                }
                write_line(&mut output, &reply)?;
            }
            Some("end") => break,
            other => eprintln!("[zs-bot] ignoring message of type {other:?}"),
        }
    }
    bot.finish();
    Ok(())
}

/// [`Settings::competition`] with the JSON overlay in `path` (same shape as the oracle's
/// `--settings`, see [`Settings::with_overlay`]).
pub fn load_settings(path: &str) -> Result<Settings, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let overlay: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    Settings::competition()
        .with_overlay(&overlay)
        .map_err(|e| format!("{path}: {e}"))
}

/// `zs-bot` as a library function, so other crates can ship stdio binaries with their own bots:
///
/// ```text
/// zs-bot <spec> [--settings FILE] [--max-ticks N] [--budget-ms N] [--list]
/// ```
///
/// `<spec>` is a builtin spec (`[builtin:]name[:k=v,...]`) looked up in `registry`. Returns the
/// process exit code.
pub fn cli_main(args: Vec<String>, registry: Registry) -> i32 {
    let usage = "usage: zs-bot <[builtin:]name[:key=value,...]> [--settings FILE] [--max-ticks N] [--budget-ms N] [--seed N]\n       zs-bot --list\nSpeaks docs/BOT_PROTOCOL.md on stdin/stdout.";
    let mut spec: Option<String> = None;
    let mut opts = ServeOptions::default();
    let mut seed: u64 = 1;
    let mut settings_file: Option<String> = None;
    let mut max_ticks: Option<i32> = None;
    let mut i = 1;
    let value = |i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        args.get(*i)
            .cloned()
            .ok_or_else(|| format!("{flag} needs a value"))
    };
    let result: Result<(), String> = (|| {
        while i < args.len() {
            let a = args[i].as_str();
            match a {
                "-h" | "--help" => {
                    println!("{usage}");
                    std::process::exit(0);
                }
                "--list" => {
                    for (name, help) in registry.list() {
                        println!("{name:<10} {help}");
                    }
                    std::process::exit(0);
                }
                "--settings" => settings_file = Some(value(&mut i, a)?),
                "--max-ticks" => {
                    max_ticks = Some(
                        value(&mut i, a)?
                            .parse()
                            .map_err(|_| "--max-ticks needs an integer".to_string())?,
                    );
                }
                "--budget-ms" => {
                    let ms: u64 = value(&mut i, a)?
                        .parse()
                        .map_err(|_| "--budget-ms needs an integer".to_string())?;
                    opts.budget = Some(Duration::from_millis(ms));
                }
                "--seed" => {
                    seed = value(&mut i, a)?
                        .parse()
                        .map_err(|_| "--seed needs an integer".to_string())?;
                }
                _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
                _ => {
                    if spec.replace(a.to_string()).is_some() {
                        return Err("more than one bot spec given".to_string());
                    }
                }
            }
            i += 1;
        }
        if let Some(path) = &settings_file {
            opts.settings = load_settings(path)?;
        }
        if let Some(n) = max_ticks {
            opts.settings.max_ticks = n;
        }
        Ok(())
    })();
    if let Err(e) = result {
        eprintln!("zs-bot: {e}\n{usage}");
        return 2;
    }
    let Some(spec) = spec else {
        eprintln!("zs-bot: no bot spec given\n{usage}");
        return 2;
    };
    let bot = match registry.make_spec(&spec, seed) {
        Ok(bot) => bot,
        Err(e) => {
            eprintln!("zs-bot: {e}");
            return 2;
        }
    };
    match serve_with(bot, &opts) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("zs-bot: I/O error: {e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::obs::animal_guid;
    use zooscape::engine::game::Game;

    #[test]
    fn protocol_round_trip() {
        let mut game = Game::new(&Settings::competition(), 3);
        game.tick();
        let ids: Vec<String> = (0..4).map(animal_guid).collect();
        let names: Vec<String> = (0..4).map(|i| format!("b{i}")).collect();
        let obs = Observation::from_game(&game, &ids, &names);
        let mut input = String::new();
        input.push_str(&json!({"type":"init","bot_id": animal_guid(1),"tick_ms":200}).to_string());
        input.push('\n');
        input.push_str("garbage that is not json\n");
        input.push_str(&obs.to_json().to_string());
        input.push('\n');
        input.push_str("{\"type\":\"state\",\"tick\":2,\"cells\":[]}\n");
        input.push_str("{\"type\":\"end\"}\n");
        let mut out = Vec::new();
        let bot = Registry::with_builtins().make_spec("greedy", 1).unwrap();
        serve_io(bot, &ServeOptions::default(), input.as_bytes(), &mut out).unwrap();
        let lines: Vec<Value> = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["type"], "ready");
        assert_eq!(lines[0]["name"], "greedy");
        assert_eq!(lines[1]["type"], "action");
        assert_eq!(lines[1]["tick"], 1);
        assert!(lines[1]["action"].as_u64().is_some());
        // The bad state still gets its one reply.
        assert_eq!(lines[2]["tick"], 2);
        assert!(lines[2]["action"].is_null());
    }
}
