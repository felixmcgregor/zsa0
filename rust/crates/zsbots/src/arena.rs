//! The arena: Zooscape games between bots on the exact Rust simulator.
//!
//! A library first ([`run`], [`play_game`], [`ArenaConfig`], [`Registry`]) so that other crates
//! can build their own arena binaries with extra bots; `zs-arena` is [`cli_main`] over
//! [`Registry::with_builtins`].
//!
//! # Players
//!
//! A player spec is `builtin:<name>[:key=value,...]` (an in-process bot from the [`Registry`]) or
//! `stdio:<label>=<shell command>` (an external process speaking `docs/BOT_PROTOCOL.md`, driven
//! by [`ExternalBot`]). Seat `s` is registration index `s`: the animal on the map's `s`-th spawn
//! point, id [`animal_guid`]`(s)`. Seats are assigned fixed (player `i` in seat `i`), rotated
//! (game `g` puts player `(s + g) % n` in seat `s`, exactly like `scripts/engine_match.py
//! --rotate-seats`) or shuffled (reproducibly from seed and game index).
//!
//! # A game
//!
//! `Game::new(settings, seed)`, then repeatedly: enqueue the commands that have arrived (timing
//! model below), run one engine tick, and, unless that tick ended the game, publish the state to
//! every bot (in-process bots get [`Bot::act_with_truth`], whose default ignores the truth;
//! external bots get the protocol JSON line). Like the real engine, nothing is published before
//! tick 1 and the final state is never published. The bots of a game think concurrently (one
//! thread per seat), so a tick costs the slowest bot's time, not the sum.
//!
//! # Timing model (`--timing model`, the default)
//!
//! It mirrors what the real engine does with a bot that processes every state in order (as
//! sisterbottina's SignalR handler does):
//!
//! * State `T` (the state after tick `T`) is published at virtual time `P_T = T * tick_ms`.
//! * Each bot handles states strictly in order, one at a time: it starts state `T` at
//!   `S_T = max(P_T, F_{T-1})` and finishes at `F_T = S_T + think_T`, where `think_T` is the
//!   measured wall-clock think time (in-process: time inside `act`; external: from writing the
//!   state line to reading the action line).
//! * Its command, if not `null`, arrives at `A_T = F_T + latency` (`--latency-ms`, default 2).
//! * Before engine tick `K` (virtual time `K * tick_ms`) every command that has arrived by then
//!   and was not enqueued yet is enqueued, in arrival order (exact ties broken randomly with the
//!   arena's own PRNG, seeded from seed and game index; the engine's RNG is never touched). A
//!   command that arrives later waits for a later tick.
//!
//! The engine pops one command per animal per tick and an empty queue repeats the last command
//! with its original stamp, so this reproduces the real engine's backlog: once a reply misses
//! its tick, two commands can meet in the queue and every later command is applied a tick late
//! until the bot sends nothing for a tick. Results count, per seat, `late_commands` (applied in
//! a tick after `T + 1`), `missed_ticks` (arrived after the start of tick `T + 1`),
//! `queued_behind` (the queue already held a command when it was enqueued: the real engine's
//! "Queue length > 1" log line, which `engine_match.py` reports as `queued%`), `dropped`
//! (cleared by a capture, or still queued at the end) and `rejected` (queue full).
//!
//! In-process bots get `--budget-ms` (default 150) as their budget; staying within it is their
//! own business: a slow bot just gets late commands, as on the real engine.
//!
//! The engine itself is instantaneous and punctual by default. `--engine-first-tick-ms` /
//! `--engine-tick-ms` model the real engine's tick durations under its `PeriodicTimer` (see
//! [`EngineSchedule`]): then tick `K` starts at the next timer fire (or right after an overrunning
//! tick `K-1`), state `K` is published when tick `K` ends, and commands are due when tick `K+1`
//! starts. On the real engine the JIT-cold first tick (~286 ms here) bunches states 1 and 2, which
//! leaves bots that answer every state with a one-command backlog until their first capture
//! (`ReferenceBot`: 11.6% of its commands queued behind another in the real-engine runs).
//!
//! `--timing fixed`: every reply counts as arriving in time for the next tick, in a random order
//! per tick. With deterministic bots a game is then a pure function of the seed (fast,
//! reproducible experiments); think times are still measured and reported.

use crate::bot::{Bot, BotContext};
use crate::bots::{parse_builtin_spec, BotArgs, Registry};
use crate::external::{ExternalBot, ExternalOptions, ExternalStats};
use crate::obs::{animal_guid, Observation};
use crate::rng::{hash_str, Rng64};
use crate::stats;
use crate::sys;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::io::Write;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use zooscape::engine::dump::state_hash;
use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;

// ------------------------------------------------------------------------------- configuration

/// One player of a game.
#[derive(Clone, Debug, PartialEq)]
pub enum PlayerSpec {
    /// `builtin:<name>[:k=v,...]`
    Builtin {
        name: String,
        params: BTreeMap<String, String>,
    },
    /// `stdio:<label>=<shell command>`
    Stdio { label: String, command: String },
}

impl PlayerSpec {
    pub fn parse(text: &str) -> Result<PlayerSpec, String> {
        if let Some(rest) = text.strip_prefix("stdio:") {
            let Some((label, command)) = rest.split_once('=') else {
                return Err(format!("'{text}': expected stdio:<label>=<shell command>"));
            };
            let label = label.trim();
            if label.is_empty()
                || !label
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "_.-".contains(c))
            {
                return Err(format!(
                    "'{label}': stdio labels are non-empty and use [A-Za-z0-9_.-]"
                ));
            }
            if command.trim().is_empty() {
                return Err(format!("'{text}': empty command"));
            }
            return Ok(PlayerSpec::Stdio {
                label: label.to_string(),
                command: command.trim().to_string(),
            });
        }
        if text.starts_with("builtin:") {
            let (name, params) = parse_builtin_spec(text)?;
            return Ok(PlayerSpec::Builtin { name, params });
        }
        Err(format!(
            "'{text}': expected builtin:<name>[:key=value,...] or stdio:<label>=<command>"
        ))
    }

    /// The label results are grouped by: `builtin:greedy`, `builtin:slow:ms=300`, `stdio:sister`.
    pub fn label(&self) -> String {
        match self {
            PlayerSpec::Builtin { name, params } => {
                if params.is_empty() {
                    format!("builtin:{name}")
                } else {
                    let p: Vec<String> = params.iter().map(|(k, v)| format!("{k}={v}")).collect();
                    format!("builtin:{name}:{}", p.join(","))
                }
            }
            PlayerSpec::Stdio { label, .. } => format!("stdio:{label}"),
        }
    }

    /// The nickname the animal gets in observations.
    pub fn nickname(&self) -> String {
        match self {
            PlayerSpec::Builtin { name, .. } => name.clone(),
            PlayerSpec::Stdio { label, .. } => label.clone(),
        }
    }

    pub fn is_external(&self) -> bool {
        matches!(self, PlayerSpec::Stdio { .. })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TimingMode {
    Model,
    Fixed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeatMode {
    Fixed,
    Rotate,
    Shuffle,
}

#[derive(Clone, Debug)]
pub struct ArenaConfig {
    /// One spec per animal (1 to 4); `settings.number_of_bots` is set to their number.
    pub players: Vec<PlayerSpec>,
    /// The seed of every game, in game order.
    pub seeds: Vec<i32>,
    /// Games played at the same time.
    pub jobs: usize,
    pub tick_ms: u64,
    pub budget_ms: u64,
    pub latency_ms: f64,
    pub timing: TimingMode,
    pub settings: Settings,
    pub seats: SeatMode,
    /// Overrides `Game::search_cap` (draws per spawn-cell search) when set.
    pub search_cap: Option<u32>,
    /// Results (`results.jsonl`), `run.json`, external bots' logs and working directories.
    pub out: Option<PathBuf>,
    pub replay_dir: Option<PathBuf>,
    /// Record a replay of every k-th game (game index % k == 0).
    pub replay_every: usize,
    pub ready_timeout: Duration,
    pub reply_timeout: Duration,
    /// No per-game lines on stdout.
    pub quiet: bool,
    /// Engine schedule model (both 0 by default: tick `K` starts at `K * tick_ms` and takes no
    /// time). The real engine runs ticks off a .NET `PeriodicTimer`: a tick that overruns its
    /// period makes the next tick start as soon as it ends (missed timer fires coalesce), and the
    /// states of both ticks are published close together. Its first tick is JIT-compiled and took
    /// ~286 ms on this machine (`engine.log`, real-engine runs of 2026-12-21), so on the real
    /// engine states 1 and 2 arrive within ~60 ms and a bot that answers every state carries a
    /// one-command backlog until it is captured or skips a tick. `engine_first_tick_ms` is the
    /// duration of tick 1, `engine_tick_ms` that of every other tick (milliseconds, virtual);
    /// states are published when their tick ends.
    pub engine_first_tick_ms: f64,
    pub engine_tick_ms: f64,
    /// Publish state `T` no earlier than `T * tick_ms` of wall-clock time after the game started,
    /// as the real engine does, instead of as soon as every bot has answered. Slower (a full game
    /// takes `max_ticks * tick_ms`), but bots that do work in background threads between states
    /// then get the same wall-clock time for it as on the real engine. Command timing is the same
    /// virtual model either way.
    pub realtime: bool,
}

impl Default for ArenaConfig {
    fn default() -> Self {
        ArenaConfig {
            players: Vec::new(),
            seeds: vec![1],
            jobs: 1,
            tick_ms: 200,
            budget_ms: 150,
            latency_ms: 2.0,
            timing: TimingMode::Model,
            settings: Settings::competition(),
            seats: SeatMode::Fixed,
            search_cap: None,
            out: None,
            replay_dir: None,
            replay_every: 1,
            ready_timeout: Duration::from_secs(30),
            reply_timeout: Duration::from_secs(5),
            quiet: false,
            realtime: false,
            engine_first_tick_ms: 0.0,
            engine_tick_ms: 0.0,
        }
    }
}

impl ArenaConfig {
    /// The settings a game actually runs with.
    pub fn game_settings(&self) -> Settings {
        let mut s = self.settings.clone();
        s.number_of_bots = self.players.len() as i32;
        s.tick_duration = self.tick_ms as i32;
        s
    }
}

/// `seat -> player index` for game `game`.
pub fn seat_order(mode: SeatMode, players: usize, game: usize, seed: i32) -> Vec<usize> {
    let mut order: Vec<usize> = (0..players).collect();
    match mode {
        SeatMode::Fixed => {}
        // engine_match.py: order = order[shift:] + order[:shift], shift = game % n
        SeatMode::Rotate => order.rotate_left(game % players.max(1)),
        SeatMode::Shuffle => {
            Rng64::from_parts(&[seed as u32 as u64, game as u64, 0x5eed]).shuffle(&mut order)
        }
    }
    order
}

/// FNV hash (16 hex digits) of the effective settings' canonical JSON.
pub fn settings_digest(settings: &Settings) -> String {
    state_hash(&serde_json::to_value(settings).unwrap_or(Value::Null))
}

// ------------------------------------------------------------------------------------ results

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SeatResult {
    pub seat: usize,
    /// Player label (see [`PlayerSpec::label`]).
    pub spec: String,
    /// The bot's own name (`ready` name for external bots).
    pub name: String,
    pub score: i32,
    pub captured: i32,
    pub power_ups_used: i32,
    /// 1-based, from the engine's ordering (`Game::ranking`).
    pub placement: usize,
    pub think_ms_mean: f64,
    pub think_ms_p95: f64,
    pub think_ms_max: f64,
    pub think_ms_first: f64,
    pub late_commands: u32,
    pub failed: bool,
    pub failure: Option<String>,
    /// States the bot was sent / answered.
    pub states: u32,
    pub answered: u32,
    /// Answers that were "send nothing".
    pub null_replies: u32,
    /// Commands produced / enqueued.
    pub commands: u32,
    pub enqueued: u32,
    pub missed_ticks: u32,
    pub queued_behind: u32,
    pub dropped: u32,
    pub rejected: u32,
    /// Largest delay between a state's publication and the bot starting on it (ms, virtual).
    pub max_backlog_ms: f64,
    pub distance: i32,
    pub ticks_on_spawn: i32,
    /// External bots only: non-protocol stdout lines, `action` values outside null/1..5 (sent
    /// as nothing), replies without the state's tick, replies to an earlier state (skipped).
    pub garbage_lines: u64,
    pub invalid_actions: u64,
    pub tick_mismatches: u64,
    pub stale_replies: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GameResult {
    pub game: usize,
    pub seed: i32,
    pub settings_digest: String,
    pub seats: Vec<SeatResult>,
    /// Seats, best first (the engine's `GameOver` order).
    pub ranking: Vec<usize>,
    /// `ScoreService.OrderedWinners`, `null` where the engine would throw.
    pub winners: Option<Vec<usize>>,
    pub ticks: i32,
    pub wall_s: f64,
    pub timing: String,
    pub realtime: bool,
    pub tick_ms: u64,
    pub budget_ms: u64,
    pub latency_ms: f64,
    pub engine_first_tick_ms: f64,
    pub engine_tick_ms: f64,
    pub max_ticks: i32,
    pub replay: Option<String>,
}

// ---------------------------------------------------------------------------------- seat workers

/// A seat's bot as the game loop drives it.
pub(crate) enum SeatBot {
    InProcess(Box<dyn Bot>),
    External(ExternalBot),
}

impl SeatBot {
    fn as_bot(&mut self) -> &mut dyn Bot {
        match self {
            SeatBot::InProcess(b) => b.as_mut(),
            SeatBot::External(e) => e,
        }
    }
}

/// What every bot of a game gets after a tick.
pub(crate) struct Publish {
    pub obs: Observation,
    /// The protocol line, when any seat is external.
    pub json: Option<String>,
    pub truth: Game,
    pub budget: Duration,
}

pub(crate) enum ToSeat {
    Init(BotContext),
    State(Arc<Publish>),
    End,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Acted {
    pub action: Option<u8>,
    pub think: Duration,
    pub answered: bool,
    pub note: Option<String>,
    pub failure: Option<String>,
}

pub(crate) enum FromSeat {
    Ready {
        name: String,
        failure: Option<String>,
    },
    Acted(Acted),
    Ended {
        ext: Option<ExternalStats>,
    },
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic".to_string())
}

fn seat_worker(mut bot: SeatBot, rx: Receiver<ToSeat>, tx: Sender<FromSeat>) {
    let mut failed: Option<String> = None;
    let mut finished = false;
    for message in rx.iter() {
        match message {
            ToSeat::Init(ctx) => {
                if let Err(p) = catch_unwind(AssertUnwindSafe(|| bot.as_bot().init(&ctx))) {
                    failed = Some(format!("init panicked: {}", panic_text(&*p)));
                }
                let failure = failed.clone().or_else(|| bot.as_bot().failure());
                failed = failure.clone();
                let name = bot.as_bot().name();
                if tx.send(FromSeat::Ready { name, failure }).is_err() {
                    break;
                }
            }
            ToSeat::State(publish) => {
                if failed.is_some() {
                    let acted = Acted {
                        failure: failed.clone(),
                        ..Acted::default()
                    };
                    if tx.send(FromSeat::Acted(acted)).is_err() {
                        break;
                    }
                    continue;
                }
                let started = Instant::now();
                let (action, answered) = match &mut bot {
                    SeatBot::InProcess(b) => match catch_unwind(AssertUnwindSafe(|| {
                        b.act_with_truth(&publish.obs, &publish.truth, publish.budget)
                    })) {
                        Ok(action) => (action, true),
                        Err(p) => {
                            failed = Some(format!(
                                "tick {}: act panicked: {}",
                                publish.obs.tick,
                                panic_text(&*p)
                            ));
                            (None, false)
                        }
                    },
                    SeatBot::External(e) => {
                        let line = match &publish.json {
                            Some(line) => line.clone(),
                            None => publish.obs.to_json().to_string(),
                        };
                        let reply = e.act_line(&line, publish.obs.tick);
                        (reply.action, reply.answered)
                    }
                };
                let think = started.elapsed();
                if failed.is_none() {
                    failed = bot.as_bot().failure();
                }
                let acted = Acted {
                    action: if answered { action } else { None },
                    think,
                    answered,
                    note: bot.as_bot().note(),
                    failure: failed.clone(),
                };
                if tx.send(FromSeat::Acted(acted)).is_err() {
                    break;
                }
            }
            ToSeat::End => {
                let _ = catch_unwind(AssertUnwindSafe(|| bot.as_bot().finish()));
                finished = true;
                let ext = match &bot {
                    SeatBot::External(e) => Some(e.stats().clone()),
                    SeatBot::InProcess(_) => None,
                };
                let _ = tx.send(FromSeat::Ended { ext });
                break;
            }
        }
    }
    if !finished {
        let _ = catch_unwind(AssertUnwindSafe(|| bot.as_bot().finish()));
    }
}

/// The game loop's handle on one seat worker thread.
pub(crate) struct Seat {
    tx: Sender<ToSeat>,
    rx: Receiver<FromSeat>,
    handle: Option<JoinHandle<()>>,
    ending: bool,
}

impl Seat {
    pub(crate) fn spawn(bot: SeatBot, name: String) -> Result<Seat, String> {
        let (to_tx, to_rx) = mpsc::channel();
        let (from_tx, from_rx) = mpsc::channel();
        let handle = std::thread::Builder::new()
            .name(name)
            .spawn(move || seat_worker(bot, to_rx, from_tx))
            .map_err(|e| format!("cannot start a seat thread: {e}"))?;
        Ok(Seat {
            tx: to_tx,
            rx: from_rx,
            handle: Some(handle),
            ending: false,
        })
    }

    pub(crate) fn send(&self, message: ToSeat) {
        let _ = self.tx.send(message);
    }

    /// The worker always answers every message unless it died (a bug): then `None`.
    pub(crate) fn recv(&self) -> Option<FromSeat> {
        self.rx.recv().ok()
    }

    /// Asks the bot to finish (external bots get `end` and a grace period); [`Seat::end`] waits.
    pub(crate) fn begin_end(&mut self) {
        if !self.ending {
            self.ending = true;
            self.send(ToSeat::End);
        }
    }

    pub(crate) fn end(&mut self) -> Option<ExternalStats> {
        self.begin_end();
        let mut ext = None;
        while let Some(message) = self.recv() {
            if let FromSeat::Ended { ext: e } = message {
                ext = e;
                break;
            }
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        ext
    }
}

impl Drop for Seat {
    fn drop(&mut self) {
        if self.handle.is_some() {
            self.end();
        }
    }
}

// ---------------------------------------------------------------------------------- game loop

/// `path` made absolute against the current directory (not resolving links).
pub fn absolute(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    std::env::current_dir()
        .map(|d| d.join(path))
        .unwrap_or_else(|_| path.to_path_buf())
}

/// Root of the repository (for `$ZSA0_ROOT` in external commands).
pub fn repo_root() -> PathBuf {
    if let Ok(root) = std::env::var("ZSA0_ROOT") {
        return PathBuf::from(root);
    }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest
        .join("../../..")
        .canonicalize()
        .unwrap_or_else(|_| manifest.to_path_buf())
}

pub(crate) fn make_seat_bot(
    cfg: &ArenaConfig,
    registry: &Registry,
    spec: &PlayerSpec,
    game: usize,
    seed: i32,
    seat: usize,
    tag: &str,
) -> Result<SeatBot, String> {
    match spec {
        PlayerSpec::Builtin { name, params } => {
            let bot_seed = Rng64::from_parts(&[
                seed as u32 as u64,
                game as u64,
                seat as u64,
                hash_str(&spec.label()),
                hash_str(tag),
            ])
            .next_u64();
            let bot = registry.make(&BotArgs {
                name: name.clone(),
                params: params.clone(),
                seed: bot_seed,
            })?;
            Ok(SeatBot::InProcess(bot))
        }
        PlayerSpec::Stdio { label, command } => {
            let mut opts = ExternalOptions {
                ready_timeout: cfg.ready_timeout,
                reply_timeout: cfg.reply_timeout,
                ..ExternalOptions::default()
            };
            opts.env.push(("ZSA0_ROOT".into(), repo_root().display().to_string()));
            opts.env.push(("ZS_ARENA_GAME".into(), game.to_string()));
            opts.env.push(("ZS_ARENA_SEAT".into(), seat.to_string()));
            opts.env.push(("ZS_ARENA_SEED".into(), seed.to_string()));
            if let Some(out) = &cfg.out {
                // Absolute, so that a command that resolves $ZS_ARENA_WORKDIR from inside the
                // working directory finds the same place.
                let out = absolute(out);
                let work = out.join("work").join(format!("g{game:04}_s{seat}{tag}"));
                opts.env.push(("ZS_ARENA_WORKDIR".into(), work.display().to_string()));
                opts.workdir = Some(work);
                opts.stderr_log = Some(
                    out.join("logs")
                        .join(format!("g{game:04}_s{seat}{tag}_{label}.stderr.log")),
                );
            }
            Ok(SeatBot::External(ExternalBot::new(label, command, opts)))
        }
    }
}

/// Virtual start/end times of engine ticks under a `PeriodicTimer` (see
/// [`ArenaConfig::engine_first_tick_ms`]).
#[derive(Clone, Debug)]
pub struct EngineSchedule {
    period: f64,
    first_duration: f64,
    duration: f64,
    /// Timer fire that started the current tick, its start and end.
    fire: f64,
    start: f64,
    end: f64,
    tick: i32,
}

impl EngineSchedule {
    pub fn new(period: f64, first_duration: f64, duration: f64) -> EngineSchedule {
        EngineSchedule {
            period,
            first_duration: first_duration.max(0.0),
            duration: duration.max(0.0),
            fire: 0.0,
            start: 0.0,
            end: 0.0,
            tick: 0,
        }
    }

    /// When tick `k` (the next one) starts: at the next timer fire, or right when the previous
    /// tick ends if a fire happened while it was running (missed fires coalesce into one).
    pub fn start(&mut self, k: i32) -> f64 {
        debug_assert_eq!(k, self.tick + 1);
        let next_fire = self.fire + self.period;
        if k > 1 && next_fire <= self.end {
            self.fire = (self.end / self.period).floor() * self.period;
            self.start = self.end;
        } else {
            self.fire = next_fire;
            self.start = next_fire;
        }
        self.tick = k;
        self.start
    }

    /// When tick `k` (the one just started) ends and its state is published.
    pub fn end(&mut self, k: i32) -> f64 {
        debug_assert_eq!(k, self.tick);
        let d = if k == 1 && self.first_duration > 0.0 {
            self.first_duration
        } else {
            self.duration
        };
        self.end = self.start + d;
        self.end
    }

    /// When the tick after the current one will start (needs [`EngineSchedule::end`] first).
    pub fn next_start(&self) -> f64 {
        let next_fire = self.fire + self.period;
        if next_fire <= self.end {
            self.end
        } else {
            next_fire
        }
    }
}

struct Pending {
    arrival: f64,
    tie: u64,
    action: u8,
    state_tick: i32,
}

#[derive(Default)]
struct SeatTrack {
    free_at: f64,
    pending: VecDeque<Pending>,
    failure: Option<String>,
    think_ms: Vec<f64>,
    states: u32,
    answered: u32,
    nulls: u32,
    commands: u32,
    missed: u32,
    max_backlog: f64,
}

struct CmdRecord {
    seat: usize,
    state_tick: i32,
    applied: Option<i32>,
    queue_len: Option<usize>,
}

/// Writes `docs/REPLAY_FORMAT.md` files.
struct ReplayWriter {
    out: std::io::BufWriter<std::fs::File>,
    path: PathBuf,
}

impl ReplayWriter {
    fn create(path: PathBuf) -> std::io::Result<ReplayWriter> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let file = std::fs::File::create(&path)?;
        Ok(ReplayWriter {
            out: std::io::BufWriter::with_capacity(1 << 20, file),
            path,
        })
    }

    fn line(&mut self, value: &Value) {
        let _ = writeln!(self.out, "{value}");
    }

    fn tick(&mut self, game: &Game, notes: &[(usize, String)]) {
        let mut line = json!({"type": "tick", "state": game.dump()});
        if !notes.is_empty() {
            let mut map = serde_json::Map::new();
            for (seat, note) in notes {
                map.insert(seat.to_string(), Value::String(note.clone()));
            }
            line["note"] = Value::Object(map);
        }
        self.line(&line);
    }

    /// Flushes and gzips the file (keeps it uncompressed if `gzip` is not available).
    fn finish(mut self) -> PathBuf {
        let _ = self.out.flush();
        drop(self.out);
        let gz = PathBuf::from(format!("{}.gz", self.path.display()));
        let ok = std::process::Command::new("gzip")
            .arg("-f")
            .arg(&self.path)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if ok && gz.exists() {
            gz
        } else {
            self.path
        }
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    // Nearest rank.
    let rank = ((q * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    sorted[rank - 1]
}

/// A bot that is fed the same observations as a seat's bot, for action-by-action comparisons
/// (`zs-arena shadow`).
pub(crate) struct ShadowSeat {
    pub seat: usize,
    pub spec: PlayerSpec,
}

/// Per-state comparison of a seat's bot with its shadow.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ShadowStats {
    pub seat: usize,
    pub compared: u64,
    pub agreed: u64,
    /// The first mismatches: `(tick, seat action, shadow action)`.
    pub mismatches: Vec<(i32, Option<u8>, Option<u8>)>,
    pub shadow_failure: Option<String>,
    pub shadow_think_ms_mean: f64,
}

/// Plays one game. `game` is the game index (seat rotation, PRNG streams, file names).
pub fn play_game(
    cfg: &ArenaConfig,
    registry: &Registry,
    game: usize,
    seed: i32,
) -> Result<GameResult, String> {
    play_game_inner(cfg, registry, game, seed, &[]).map(|(result, _)| result)
}

pub(crate) fn play_game_inner(
    cfg: &ArenaConfig,
    registry: &Registry,
    game_index: usize,
    seed: i32,
    shadows: &[ShadowSeat],
) -> Result<(GameResult, Vec<ShadowStats>), String> {
    let started = Instant::now();
    let n = cfg.players.len();
    if n == 0 || n > 4 {
        return Err(format!("{n} players; a game takes 1 to 4"));
    }
    let settings = cfg.game_settings();
    let mut game = Game::try_new(&settings, seed).map_err(|e| format!("seed {seed}: {e}"))?;
    if let Some(cap) = cfg.search_cap {
        game.search_cap = cap;
    }
    let order = seat_order(cfg.seats, n, game_index, seed);
    let specs: Vec<&PlayerSpec> = order.iter().map(|&p| &cfg.players[p]).collect();
    let ids: Vec<String> = (0..n).map(animal_guid).collect();
    let nicknames: Vec<String> = specs.iter().map(|s| s.nickname()).collect();
    let mut prng = Rng64::from_parts(&[seed as u32 as u64, game_index as u64, 0xa7e4a]);
    let tick_ms = cfg.tick_ms as f64;
    let budget = Duration::from_millis(cfg.budget_ms);
    let any_external =
        specs.iter().any(|s| s.is_external()) || shadows.iter().any(|s| s.spec.is_external());

    // Bots and their worker threads.
    let mut seats: Vec<Seat> = Vec::with_capacity(n);
    for (seat, spec) in specs.iter().enumerate() {
        let bot = make_seat_bot(cfg, registry, spec, game_index, seed, seat, "")?;
        seats.push(Seat::spawn(bot, format!("g{game_index}-s{seat}"))?);
    }
    let mut shadow_seats: Vec<Seat> = Vec::with_capacity(shadows.len());
    for (k, shadow) in shadows.iter().enumerate() {
        let bot = make_seat_bot(cfg, registry, &shadow.spec, game_index, seed, shadow.seat, "-shadow")?;
        shadow_seats.push(Seat::spawn(bot, format!("g{game_index}-shadow{k}"))?);
    }
    let ctx = |seat: usize| BotContext {
        me: ids[seat].clone(),
        tick_ms: cfg.tick_ms,
        settings: settings.clone(),
    };
    for (seat, s) in seats.iter().enumerate() {
        s.send(ToSeat::Init(ctx(seat)));
    }
    for (k, s) in shadow_seats.iter().enumerate() {
        s.send(ToSeat::Init(ctx(shadows[k].seat)));
    }
    let mut tracks: Vec<SeatTrack> = (0..n).map(|_| SeatTrack::default()).collect();
    let mut names: Vec<String> = nicknames.clone();
    for (seat, s) in seats.iter().enumerate() {
        match s.recv() {
            Some(FromSeat::Ready { name, failure }) => {
                names[seat] = name;
                tracks[seat].failure = failure;
            }
            _ => tracks[seat].failure = Some("seat thread died during init".to_string()),
        }
    }
    let mut shadow_stats: Vec<ShadowStats> = shadows
        .iter()
        .map(|s| ShadowStats {
            seat: s.seat,
            ..ShadowStats::default()
        })
        .collect();
    let mut shadow_think: Vec<Vec<f64>> = vec![Vec::new(); shadows.len()];
    for (k, s) in shadow_seats.iter().enumerate() {
        match s.recv() {
            Some(FromSeat::Ready { failure, .. }) => shadow_stats[k].shadow_failure = failure,
            _ => shadow_stats[k].shadow_failure = Some("shadow thread died during init".into()),
        }
    }

    let mut replay = match &cfg.replay_dir {
        Some(dir) if game_index % cfg.replay_every.max(1) == 0 => {
            let path = dir.join(format!("g{game_index:04}_seed{seed}.replay.jsonl"));
            match ReplayWriter::create(path) {
                Ok(w) => Some(w),
                Err(e) => {
                    eprintln!("arena: cannot write a replay: {e}");
                    None
                }
            }
        }
        _ => None,
    };
    if let Some(w) = replay.as_mut() {
        let players: Vec<Value> = (0..n)
            .map(|seat| json!({"name": names[seat], "kind": specs[seat].label()}))
            .collect();
        w.line(&json!({
            "type": "header",
            "seed": seed,
            "settings": serde_json::to_value(&settings).unwrap_or(Value::Null),
            "players": players,
            "source": "rust",
            "arena": {"game": game_index, "timing": cfg.timing, "tick_ms": cfg.tick_ms,
                      "budget_ms": cfg.budget_ms, "latency_ms": cfg.latency_ms,
                      "realtime": cfg.realtime,
                      "engine_first_tick_ms": cfg.engine_first_tick_ms,
                      "engine_tick_ms": cfg.engine_tick_ms},
        }));
        w.tick(&game, &[]);
    }

    let seq_base = game.next_seq;
    let wall_start = Instant::now();
    let mut schedule = EngineSchedule::new(tick_ms, cfg.engine_first_tick_ms, cfg.engine_tick_ms);
    let mut commands: Vec<CmdRecord> = Vec::new();
    let mut interrupted = false;

    loop {
        // Enqueue what has arrived before tick k starts.
        let k = game.tick + 1;
        let deadline = schedule.start(k);
        let mut due: Vec<(usize, Pending)> = Vec::new();
        for (seat, track) in tracks.iter_mut().enumerate() {
            while track
                .pending
                .front()
                .is_some_and(|p| cfg.timing == TimingMode::Fixed || p.arrival <= deadline)
            {
                due.push((seat, track.pending.pop_front().expect("front")));
            }
        }
        due.sort_by(|a, b| {
            a.1.arrival
                .total_cmp(&b.1.arrival)
                .then(a.1.tie.cmp(&b.1.tie))
        });
        for (seat, p) in due {
            let seq = game.next_seq;
            let queue_len = game.enqueue(seat, p.action);
            if game.next_seq == seq + 1 {
                debug_assert_eq!((seq - seq_base) as usize, commands.len());
                commands.push(CmdRecord {
                    seat,
                    state_tick: p.state_tick,
                    applied: None,
                    queue_len,
                });
            }
        }

        // Engine tick k: the queue fronts are what it pops.
        let fronts: Vec<Option<u64>> = game
            .animals
            .iter()
            .map(|a| a.queue.front().map(|c| c.seq))
            .collect();
        let over = game.tick();
        for seq in fronts.into_iter().flatten() {
            if let Some(record) = commands.get_mut((seq - seq_base) as usize) {
                record.applied = Some(k);
            }
        }
        if over {
            if let Some(w) = replay.as_mut() {
                w.tick(&game, &[]);
            }
            break;
        }
        if sys::stop_requested() {
            interrupted = true;
            break;
        }

        // Publish state k when tick k ends; commands for it are due when tick k + 1 starts.
        let published_at = schedule.end(k);
        let next_start = schedule.next_start();
        if cfg.realtime {
            let due = wall_start + Duration::from_secs_f64(published_at / 1000.0);
            while !sys::stop_requested() {
                let now = Instant::now();
                if now >= due {
                    break;
                }
                std::thread::sleep((due - now).min(Duration::from_millis(100)));
            }
        }
        let obs = Observation::from_game(&game, &ids, &nicknames);
        let json = any_external.then(|| obs.to_json().to_string());
        let publish = Arc::new(Publish {
            obs,
            json,
            truth: game.clone(),
            budget,
        });
        for (seat, s) in seats.iter().enumerate() {
            if tracks[seat].failure.is_none() {
                s.send(ToSeat::State(publish.clone()));
            }
        }
        for (k2, s) in shadow_seats.iter().enumerate() {
            if shadow_stats[k2].shadow_failure.is_none() {
                s.send(ToSeat::State(publish.clone()));
            }
        }
        let mut notes: Vec<(usize, String)> = Vec::new();
        let mut actions: Vec<Option<u8>> = vec![None; n];
        for (seat, s) in seats.iter().enumerate() {
            if tracks[seat].failure.is_some() {
                continue;
            }
            let acted = match s.recv() {
                Some(FromSeat::Acted(a)) => a,
                _ => Acted {
                    failure: Some("seat thread died".to_string()),
                    ..Acted::default()
                },
            };
            let track = &mut tracks[seat];
            track.states += 1;
            if let Some(note) = acted.note.clone() {
                notes.push((seat, note));
            }
            if acted.answered {
                track.answered += 1;
                let think = acted.think.as_secs_f64() * 1000.0;
                track.think_ms.push(think);
                let start = published_at.max(track.free_at);
                track.max_backlog = track.max_backlog.max(start - published_at);
                track.free_at = start + think;
                match acted.action {
                    Some(action) => {
                        track.commands += 1;
                        let arrival = match cfg.timing {
                            TimingMode::Model => track.free_at + cfg.latency_ms,
                            TimingMode::Fixed => published_at,
                        };
                        if cfg.timing == TimingMode::Model && arrival > next_start {
                            track.missed += 1;
                        }
                        actions[seat] = Some(action);
                        track.pending.push_back(Pending {
                            arrival,
                            tie: prng.next_u64(),
                            action,
                            state_tick: k,
                        });
                    }
                    None => track.nulls += 1,
                }
            }
            if acted.failure.is_some() && track.failure.is_none() {
                track.failure = acted.failure;
            }
        }
        for (k2, s) in shadow_seats.iter().enumerate() {
            if shadow_stats[k2].shadow_failure.is_some() {
                continue;
            }
            let seat = shadows[k2].seat;
            let acted = match s.recv() {
                Some(FromSeat::Acted(a)) => a,
                _ => Acted {
                    failure: Some("shadow thread died".to_string()),
                    ..Acted::default()
                },
            };
            let st = &mut shadow_stats[k2];
            if acted.answered && tracks[seat].failure.is_none() {
                shadow_think[k2].push(acted.think.as_secs_f64() * 1000.0);
                st.compared += 1;
                if acted.action == actions[seat] {
                    st.agreed += 1;
                } else if st.mismatches.len() < 20 {
                    st.mismatches.push((k, actions[seat], acted.action));
                }
            }
            if acted.failure.is_some() && st.shadow_failure.is_none() {
                st.shadow_failure = acted.failure;
            }
        }
        if let Some(w) = replay.as_mut() {
            w.tick(&game, &notes);
        }
    }

    // Shut the bots down, all at once.
    for s in seats.iter_mut().chain(shadow_seats.iter_mut()) {
        s.begin_end();
    }
    let mut ext_stats: Vec<Option<ExternalStats>> = Vec::with_capacity(n);
    for s in seats.iter_mut() {
        ext_stats.push(s.end());
    }
    for s in shadow_seats.iter_mut() {
        s.end();
    }
    let replay_path = replay.map(|w| w.finish());
    if interrupted {
        return Err("interrupted".to_string());
    }

    // Results.
    let ranking = game.ranking();
    let mut seat_results = Vec::with_capacity(n);
    for seat in 0..n {
        let animal = &game.animals[seat];
        let track = &mut tracks[seat];
        let mut think = track.think_ms.clone();
        let first = think.first().copied().unwrap_or(0.0);
        think.sort_by(f64::total_cmp);
        let mean = if think.is_empty() {
            0.0
        } else {
            think.iter().sum::<f64>() / think.len() as f64
        };
        let mine = commands.iter().filter(|c| c.seat == seat);
        let (mut late, mut enqueued, mut queued_behind, mut dropped, mut rejected) = (0, 0, 0, 0, 0);
        for c in mine {
            match c.queue_len {
                None => rejected += 1,
                Some(len) => {
                    enqueued += 1;
                    if len > 1 {
                        queued_behind += 1;
                    }
                    match c.applied {
                        Some(t) if t > c.state_tick + 1 => late += 1,
                        Some(_) => {}
                        None => dropped += 1,
                    }
                }
            }
        }
        let placement = ranking.iter().position(|&i| i == seat).map_or(0, |p| p + 1);
        seat_results.push(SeatResult {
            seat,
            spec: specs[seat].label(),
            name: names[seat].clone(),
            score: animal.score,
            captured: animal.captured,
            power_ups_used: animal.power_ups_used,
            placement,
            think_ms_mean: round3(mean),
            think_ms_p95: round3(percentile(&think, 0.95)),
            think_ms_max: round3(think.last().copied().unwrap_or(0.0)),
            think_ms_first: round3(first),
            late_commands: late,
            failed: track.failure.is_some(),
            failure: track.failure.clone(),
            states: track.states,
            answered: track.answered,
            null_replies: track.nulls,
            commands: track.commands,
            enqueued,
            missed_ticks: track.missed,
            queued_behind,
            dropped,
            rejected,
            max_backlog_ms: round3(track.max_backlog),
            distance: animal.distance,
            ticks_on_spawn: animal.ticks_on_spawn,
            garbage_lines: ext_stats[seat].as_ref().map_or(0, |e| e.garbage_lines),
            invalid_actions: ext_stats[seat].as_ref().map_or(0, |e| e.invalid_actions),
            tick_mismatches: ext_stats[seat].as_ref().map_or(0, |e| e.tick_mismatches),
            stale_replies: ext_stats[seat].as_ref().map_or(0, |e| e.stale_replies),
        });
    }
    for (k, st) in shadow_stats.iter_mut().enumerate() {
        let t = &shadow_think[k];
        st.shadow_think_ms_mean = if t.is_empty() {
            0.0
        } else {
            round3(t.iter().sum::<f64>() / t.len() as f64)
        };
    }
    let result = GameResult {
        game: game_index,
        seed,
        settings_digest: settings_digest(&settings),
        seats: seat_results,
        ranking,
        winners: game.ordered_winners(),
        ticks: game.tick,
        wall_s: round3(started.elapsed().as_secs_f64()),
        timing: match cfg.timing {
            TimingMode::Model => "model".to_string(),
            TimingMode::Fixed => "fixed".to_string(),
        },
        realtime: cfg.realtime,
        tick_ms: cfg.tick_ms,
        budget_ms: cfg.budget_ms,
        latency_ms: cfg.latency_ms,
        engine_first_tick_ms: cfg.engine_first_tick_ms,
        engine_tick_ms: cfg.engine_tick_ms,
        max_ticks: settings.max_ticks,
        replay: replay_path.map(|p| p.display().to_string()),
    };
    Ok((result, shadow_stats))
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// One line per game for the console.
pub fn describe(r: &GameResult) -> String {
    let mut ranked: Vec<&SeatResult> = r.seats.iter().collect();
    ranked.sort_by_key(|s| s.placement);
    let body: Vec<String> = ranked
        .iter()
        .map(|s| {
            format!(
                "{}.{}[s{}]={}{}",
                s.placement,
                s.spec,
                s.seat,
                s.score,
                if s.failed { "(FAILED)" } else { "" }
            )
        })
        .collect();
    let late: u32 = r.seats.iter().map(|s| s.late_commands).sum();
    let enq: u32 = r.seats.iter().map(|s| s.enqueued).sum();
    format!(
        "game {:>4} seed {}: {}  ({:.1}s, {} ticks, late {}/{})",
        r.game,
        r.seed,
        body.join("  "),
        r.wall_s,
        r.ticks,
        late,
        enq
    )
}

/// Checks the config: player count, builtin names and parameters, settings.
pub fn validate(cfg: &ArenaConfig, registry: &Registry) -> Result<(), String> {
    if cfg.players.is_empty() || cfg.players.len() > 4 {
        return Err(format!("{} players given; a game takes 1 to 4", cfg.players.len()));
    }
    if cfg.seeds.is_empty() {
        return Err("no games to play".to_string());
    }
    for spec in &cfg.players {
        if let PlayerSpec::Builtin { name, params } = spec {
            registry.make(&BotArgs {
                name: name.clone(),
                params: params.clone(),
                seed: 1,
            })?;
        }
    }
    let settings = cfg.game_settings();
    Game::try_new(&settings, cfg.seeds[0]).map_err(|e| format!("settings: {e}"))?;
    if cfg.tick_ms == 0 {
        return Err("--tick-ms must be positive".to_string());
    }
    Ok(())
}

/// Plays every game of `cfg` (`cfg.jobs` at a time), appending each result to
/// `<out>/results.jsonl` as soon as it is known. Returns the results in game order; games that
/// failed to run are reported on stderr and left out. Stops early (keeping what was finished)
/// when SIGINT/SIGTERM arrive, if [`sys::install_signal_handlers`] was called.
pub fn run(cfg: &ArenaConfig, registry: &Registry) -> Result<Vec<GameResult>, String> {
    validate(cfg, registry)?;
    let results_file = match &cfg.out {
        Some(out) => {
            std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
            let path = out.join("results.jsonl");
            Some(Mutex::new(
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
                    .map_err(|e| format!("{}: {e}", path.display()))?,
            ))
        }
        None => None,
    };
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<GameResult>> = Mutex::new(Vec::new());
    let jobs = cfg.jobs.clamp(1, cfg.seeds.len());
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| loop {
                if sys::stop_requested() {
                    break;
                }
                let game = next.fetch_add(1, Ordering::SeqCst);
                if game >= cfg.seeds.len() {
                    break;
                }
                let seed = cfg.seeds[game];
                match play_game(cfg, registry, game, seed) {
                    Ok(result) => {
                        if let Some(file) = &results_file {
                            let line = serde_json::to_string(&result).expect("serialisable");
                            let mut f = file.lock().unwrap();
                            let _ = writeln!(f, "{line}");
                            let _ = f.flush();
                        }
                        if !cfg.quiet {
                            println!("{}", describe(&result));
                        }
                        results.lock().unwrap().push(result);
                    }
                    Err(e) => {
                        if e != "interrupted" {
                            eprintln!("arena: game {game} (seed {seed}) failed: {e}");
                        }
                    }
                }
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|r| r.game);
    Ok(results)
}

// ------------------------------------------------------------------------------------------ CLI

const USAGE: &str = "\
usage:
  zs-arena [run] --players SPEC... [options]   play games (results.jsonl + summary)
  zs-arena summarize RESULTS.jsonl... [--compare A,B]...
  zs-arena shadow --driver SPEC --shadow SPEC [options]   compare two bots action by action
  zs-arena list                                 builtin bots

player SPEC: builtin:<name>[:key=value,...] | stdio:<label>=<shell command>
  (stdio commands run with `sh -c` in <out>/work/g<game>_s<seat>; $ZSA0_ROOT, $ZS_ARENA_WORKDIR,
   $ZS_ARENA_SEAT, $ZS_ARENA_GAME, $ZS_ARENA_SEED are set)

run options:
  --players SPEC...      1 to 4 specs in seat order (or -p SPEC, repeated)
  --games N              number of games (default: one per --seeds entry, else 1)
  --seed S               seed of game 0; game i uses S+i
  --seeds a,b,c          explicit seeds (cycled if --games is larger)
  --jobs J               games at the same time (default 1)
  --tick-ms MS           tick length (default 200)
  --budget-ms MS         budget passed to in-process bots (default 150)
  --latency-ms MS        command latency in the timing model (default 2)
  --timing model|fixed   timing model (default model; see the arena module docs)
  --settings FILE        JSON overlay on the competition settings
  --max-ticks N          override MaxTicks
  --search-cap N         draws per spawn-cell search (default: the engine port's 240)
  --shuffle-seats | --rotate-seats
  --out DIR              output directory (default runs/arena/<timestamp>)
  --replay-dir DIR       write replays (docs/REPLAY_FORMAT.md) there
  --replay-every K       replay every K-th game (default 1)
  --ready-timeout-ms MS  external bots: time to answer init (default 30000)
  --reply-timeout-ms MS  external bots: time to answer a state (default 5000)
  --compare A,B          paired comparison in the summary (default: every pair of specs)
  --quiet                no per-game lines
  --realtime             publish state T at T*tick_ms of wall time (like the real engine) instead
                         of as soon as all bots answered; command timing is modelled either way
  --engine-first-tick-ms MS  duration of engine tick 1 (default 0; the real C# engine's JIT-cold
                         first tick took ~286 ms here, which delays state 1 and bunches states 1-2)
  --engine-tick-ms MS    duration of every other engine tick (default 0; real engine ~5-15 ms)

shadow options (fixed timing; the driver plays, the shadow gets the same observations):
  --driver SPEC --shadow SPEC [--seats 0,1,2,3] [--others SPEC] [--games N] [--seed S]
  [--seeds ...] [--max-ticks N] [--jobs J] [--out DIR] [--settings FILE] [--reply-timeout-ms MS]
";

struct Args {
    items: Vec<String>,
    pos: usize,
}

impl Args {
    fn next(&mut self) -> Option<String> {
        let item = self.items.get(self.pos).cloned();
        self.pos += 1;
        item
    }

    fn value(&mut self, flag: &str) -> Result<String, String> {
        self.next().ok_or_else(|| format!("{flag} needs a value"))
    }

    fn parse<T: std::str::FromStr>(&mut self, flag: &str) -> Result<T, String> {
        let v = self.value(flag)?;
        v.parse()
            .map_err(|_| format!("{flag}: '{v}' is not a valid value"))
    }

    /// Values up to the next `--flag`.
    fn values(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        while let Some(v) = self.items.get(self.pos) {
            if v.starts_with("--") {
                break;
            }
            out.push(v.clone());
            self.pos += 1;
        }
        out
    }
}

fn timestamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    // Civil date from days since 1970-01-01 (H. Hinnant's algorithm), UTC.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}{m:02}{d:02}-{:02}{:02}{:02}",
        rem / 3600,
        (rem / 60) % 60,
        rem % 60
    )
}

fn parse_seeds(text: &str) -> Result<Vec<i32>, String> {
    text.split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            s.trim()
                .parse::<i32>()
                .map_err(|_| format!("bad seed '{s}'"))
        })
        .collect()
}

fn game_seeds(seed: Option<i32>, seeds: Option<Vec<i32>>, games: Option<usize>) -> Result<Vec<i32>, String> {
    let list: Vec<i32> = match (seed, seeds) {
        (Some(_), Some(_)) => return Err("--seed and --seeds are mutually exclusive".into()),
        (_, Some(list)) => {
            if list.is_empty() {
                return Err("--seeds is empty".into());
            }
            let count = games.unwrap_or(list.len());
            (0..count).map(|i| list[i % list.len()]).collect()
        }
        (Some(s), None) => (0..games.unwrap_or(1) as i32).map(|i| s.wrapping_add(i)).collect(),
        (None, None) => {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(1);
            let mut rng = Rng64::new(nanos ^ std::process::id() as u64);
            (0..games.unwrap_or(1))
                .map(|_| 1 + rng.below(2_000_000_000) as i32)
                .collect()
        }
    };
    if list.iter().any(|&s| s <= 0) {
        return Err("seeds must be positive (the engine host replaces seeds <= 0 by random ones)".into());
    }
    Ok(list)
}

fn parse_compare(text: &str) -> Result<(String, String), String> {
    text.split_once(',')
        .map(|(a, b)| (a.trim().to_string(), b.trim().to_string()))
        .ok_or_else(|| format!("--compare expects A,B, got '{text}'"))
}

/// `zs-arena` over any registry. Returns the exit code.
pub fn cli_main(args: Vec<String>, registry: Registry) -> i32 {
    let mut a = Args { items: args, pos: 1 };
    let first = a.items.get(1).cloned();
    let result = match first.as_deref() {
        None | Some("-h") | Some("--help") | Some("help") => {
            print!("{USAGE}");
            return 0;
        }
        Some("list") => {
            for (name, help) in registry.list() {
                println!("{name:<10} {help}");
            }
            return 0;
        }
        Some("summarize") | Some("summarise") => {
            a.pos = 2;
            cli_summarize(&mut a)
        }
        Some("shadow") => {
            a.pos = 2;
            crate::shadow::cli_shadow(&mut ShadowArgs(a), &registry)
        }
        Some("run") => {
            a.pos = 2;
            cli_run(&mut a, &registry)
        }
        Some(_) => cli_run(&mut a, &registry),
    };
    match result {
        Ok(code) => code,
        Err(e) => {
            eprintln!("zs-arena: {e}");
            2
        }
    }
}

/// Argument cursor handed to the `shadow` subcommand.
pub(crate) struct ShadowArgs(Args);

impl ShadowArgs {
    pub(crate) fn next(&mut self) -> Option<String> {
        self.0.next()
    }
    pub(crate) fn value(&mut self, flag: &str) -> Result<String, String> {
        self.0.value(flag)
    }
    pub(crate) fn parse<T: std::str::FromStr>(&mut self, flag: &str) -> Result<T, String> {
        self.0.parse(flag)
    }
}

pub(crate) fn seeds_from(
    seed: Option<i32>,
    seeds: Option<Vec<i32>>,
    games: Option<usize>,
) -> Result<Vec<i32>, String> {
    game_seeds(seed, seeds, games)
}

pub(crate) fn parse_seed_list(text: &str) -> Result<Vec<i32>, String> {
    parse_seeds(text)
}

pub(crate) fn default_out(kind: &str) -> PathBuf {
    repo_root().join("runs").join(kind).join(timestamp())
}

fn cli_run(a: &mut Args, registry: &Registry) -> Result<i32, String> {
    let mut cfg = ArenaConfig::default();
    let mut specs: Vec<String> = Vec::new();
    let (mut seed, mut seeds, mut games) = (None, None, None);
    let mut settings_file: Option<String> = None;
    let mut max_ticks: Option<i32> = None;
    let mut compare: Vec<(String, String)> = Vec::new();
    while let Some(flag) = a.next() {
        match flag.as_str() {
            "--players" => {
                let v = a.values();
                if v.is_empty() {
                    return Err("--players needs at least one spec".into());
                }
                specs.extend(v);
            }
            "-p" | "--player" => specs.push(a.value(&flag)?),
            "--games" => games = Some(a.parse::<usize>(&flag)?),
            "--seed" => seed = Some(a.parse::<i32>(&flag)?),
            "--seeds" => seeds = Some(parse_seeds(&a.value(&flag)?)?),
            "--jobs" => cfg.jobs = a.parse(&flag)?,
            "--tick-ms" => cfg.tick_ms = a.parse(&flag)?,
            "--budget-ms" => cfg.budget_ms = a.parse(&flag)?,
            "--latency-ms" => cfg.latency_ms = a.parse(&flag)?,
            "--timing" => {
                cfg.timing = match a.value(&flag)?.as_str() {
                    "model" => TimingMode::Model,
                    "fixed" => TimingMode::Fixed,
                    other => return Err(format!("--timing: '{other}' is not model|fixed")),
                }
            }
            "--settings" => settings_file = Some(a.value(&flag)?),
            "--max-ticks" => max_ticks = Some(a.parse(&flag)?),
            "--search-cap" => cfg.search_cap = Some(a.parse(&flag)?),
            "--shuffle-seats" => cfg.seats = SeatMode::Shuffle,
            "--rotate-seats" => cfg.seats = SeatMode::Rotate,
            "--out" => cfg.out = Some(PathBuf::from(a.value(&flag)?)),
            "--replay-dir" => cfg.replay_dir = Some(PathBuf::from(a.value(&flag)?)),
            "--replay-every" => cfg.replay_every = a.parse(&flag)?,
            "--ready-timeout-ms" => {
                cfg.ready_timeout = Duration::from_millis(a.parse(&flag)?)
            }
            "--reply-timeout-ms" => {
                cfg.reply_timeout = Duration::from_millis(a.parse(&flag)?)
            }
            "--compare" => compare.push(parse_compare(&a.value(&flag)?)?),
            "--quiet" => cfg.quiet = true,
            "--realtime" => cfg.realtime = true,
            "--engine-first-tick-ms" => cfg.engine_first_tick_ms = a.parse(&flag)?,
            "--engine-tick-ms" => cfg.engine_tick_ms = a.parse(&flag)?,
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(0);
            }
            other => return Err(format!("unknown option '{other}' (see --help)")),
        }
    }
    if specs.is_empty() {
        return Err("no --players given (see --help)".into());
    }
    cfg.players = specs
        .iter()
        .map(|s| PlayerSpec::parse(s))
        .collect::<Result<_, _>>()?;
    cfg.seeds = game_seeds(seed, seeds, games)?;
    if let Some(path) = &settings_file {
        cfg.settings = crate::stdio::load_settings(path)?;
    }
    if let Some(n) = max_ticks {
        cfg.settings.max_ticks = n;
    }
    let out = cfg.out.clone().unwrap_or_else(|| default_out("arena"));
    cfg.out = Some(out.clone());
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let run_info = json!({
        "argv": a.items,
        "players": cfg.players.iter().map(|p| p.label()).collect::<Vec<_>>(),
        "seeds": cfg.seeds,
        "jobs": cfg.jobs,
        "tick_ms": cfg.tick_ms,
        "budget_ms": cfg.budget_ms,
        "latency_ms": cfg.latency_ms,
        "timing": cfg.timing,
        "seats": format!("{:?}", cfg.seats).to_lowercase(),
        "realtime": cfg.realtime,
        "engine_first_tick_ms": cfg.engine_first_tick_ms,
        "engine_tick_ms": cfg.engine_tick_ms,
        "settings": serde_json::to_value(cfg.game_settings()).unwrap_or(Value::Null),
        "settings_digest": settings_digest(&cfg.game_settings()),
        "started": timestamp(),
    });
    let _ = std::fs::write(
        out.join("run.json"),
        serde_json::to_string_pretty(&run_info).unwrap_or_default() + "\n",
    );
    sys::install_signal_handlers();
    if !cfg.quiet {
        println!(
            "{} game(s), {} at a time, timing {:?}, tick {} ms, output in {}",
            cfg.seeds.len(),
            cfg.jobs.max(1),
            cfg.timing,
            cfg.tick_ms,
            out.display()
        );
    }
    let started = Instant::now();
    let results = run(&cfg, registry)?;
    let wall = started.elapsed().as_secs_f64();
    println!();
    print!("{}", stats::format_summary(&results, &compare));
    println!(
        "{} game(s) in {:.1}s ({:.1} games/hour); results: {}",
        results.len(),
        wall,
        if wall > 0.0 { results.len() as f64 * 3600.0 / wall } else { 0.0 },
        out.join("results.jsonl").display()
    );
    if sys::stop_requested() {
        eprintln!("interrupted");
        return Ok(130);
    }
    Ok(if results.len() == cfg.seeds.len() { 0 } else { 1 })
}

fn cli_summarize(a: &mut Args) -> Result<i32, String> {
    let mut files = Vec::new();
    let mut compare = Vec::new();
    while let Some(item) = a.next() {
        match item.as_str() {
            "--compare" => compare.push(parse_compare(&a.value("--compare")?)?),
            _ if item.starts_with("--") => return Err(format!("unknown option '{item}'")),
            _ => files.push(item),
        }
    }
    if files.is_empty() {
        return Err("summarize: no results files given".into());
    }
    let mut results = Vec::new();
    for file in &files {
        results.extend(read_results(Path::new(file))?);
    }
    print!("{}", stats::format_summary(&results, &compare));
    Ok(0)
}

/// Reads a `results.jsonl` (lines that are not game results are skipped).
pub fn read_results(path: &Path) -> Result<Vec<GameResult>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<GameResult>(line) {
            Ok(r) if !r.seats.is_empty() => out.push(r),
            Ok(_) => {}
            Err(e) => eprintln!("{}:{}: skipped ({e})", path.display(), i + 1),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn player_specs() {
        let s = PlayerSpec::parse("builtin:slow:ms=300,base=random").unwrap();
        assert_eq!(s.label(), "builtin:slow:base=random,ms=300");
        assert_eq!(s.nickname(), "slow");
        let s = PlayerSpec::parse("stdio:sister=dotnet x.dll --workdir a=b").unwrap();
        assert_eq!(
            s,
            PlayerSpec::Stdio {
                label: "sister".into(),
                command: "dotnet x.dll --workdir a=b".into()
            }
        );
        assert_eq!(s.label(), "stdio:sister");
        assert!(PlayerSpec::parse("greedy").is_err());
        assert!(PlayerSpec::parse("stdio:bad label=x").is_err());
        assert!(PlayerSpec::parse("stdio:x=").is_err());
    }

    #[test]
    fn rotation_matches_engine_match() {
        // engine_match.py: order = order[shift:] + order[:shift]
        assert_eq!(seat_order(SeatMode::Rotate, 4, 1, 7), vec![1, 2, 3, 0]);
        assert_eq!(seat_order(SeatMode::Rotate, 4, 6, 7), vec![2, 3, 0, 1]);
        let mut s = seat_order(SeatMode::Shuffle, 4, 3, 9);
        assert_eq!(s, seat_order(SeatMode::Shuffle, 4, 3, 9));
        s.sort();
        assert_eq!(s, vec![0, 1, 2, 3]);
    }

    #[test]
    fn timestamp_format() {
        let t = timestamp();
        assert_eq!(t.len(), 15);
        assert!(t.starts_with("20"));
    }

    fn quick_cfg(players: &[&str], timing: TimingMode, max_ticks: i32) -> ArenaConfig {
        let mut cfg = ArenaConfig {
            players: players.iter().map(|p| PlayerSpec::parse(p).unwrap()).collect(),
            timing,
            quiet: true,
            ..ArenaConfig::default()
        };
        cfg.settings.max_ticks = max_ticks;
        cfg
    }

    #[test]
    fn fixed_timing_is_reproducible() {
        let cfg = quick_cfg(
            &["builtin:greedy", "builtin:random", "builtin:refbot", "builtin:greedy"],
            TimingMode::Fixed,
            150,
        );
        let r = Registry::with_builtins();
        let a = play_game(&cfg, &r, 0, 77).unwrap();
        let b = play_game(&cfg, &r, 0, 77).unwrap();
        let scores = |g: &GameResult| g.seats.iter().map(|s| (s.score, s.captured)).collect::<Vec<_>>();
        assert_eq!(scores(&a), scores(&b));
        assert_eq!(a.ticks, 150);
        assert!(a.seats.iter().all(|s| s.late_commands == 0 && s.states == 149));
        // Placements are a permutation.
        let mut p: Vec<usize> = a.seats.iter().map(|s| s.placement).collect();
        p.sort();
        assert_eq!(p, vec![1, 2, 3, 4]);
    }

    #[test]
    fn engine_schedule_follows_periodic_timer() {
        // Punctual, instantaneous engine: tick k starts and ends at k * period.
        let mut s = EngineSchedule::new(200.0, 0.0, 0.0);
        for k in 1..5 {
            assert_eq!(s.start(k), 200.0 * k as f64);
            assert_eq!(s.end(k), 200.0 * k as f64);
            assert_eq!(s.next_start(), 200.0 * (k + 1) as f64);
        }
        // The real engine's slow first tick: 200 -> 486, tick 2 right away (fire at 400 was
        // missed), tick 3 back on the timer at 600.
        let mut s = EngineSchedule::new(200.0, 286.0, 5.0);
        assert_eq!((s.start(1), s.end(1), s.next_start()), (200.0, 486.0, 486.0));
        assert_eq!((s.start(2), s.end(2), s.next_start()), (486.0, 491.0, 600.0));
        assert_eq!((s.start(3), s.end(3)), (600.0, 605.0));
        // Several missed fires coalesce into one immediate tick.
        let mut s = EngineSchedule::new(200.0, 650.0, 0.0);
        assert_eq!((s.start(1), s.end(1)), (200.0, 850.0));
        assert_eq!(s.start(2), 850.0);
        assert_eq!(s.end(2), 850.0);
        assert_eq!(s.start(3), 1000.0);
    }

    #[test]
    fn slow_first_engine_tick_leaves_fast_bots_a_backlog() {
        let mut cfg = quick_cfg(&["builtin:greedy", "builtin:idle"], TimingMode::Model, 60);
        let r = Registry::with_builtins();
        let punctual = play_game(&cfg, &r, 0, 12).unwrap();
        assert_eq!(punctual.seats[0].queued_behind, 0);
        cfg.engine_first_tick_ms = 286.0;
        cfg.engine_tick_ms = 5.0;
        let real = play_game(&cfg, &r, 0, 12).unwrap();
        let g = &real.seats[0];
        // The answer to state 1 (published at 486) misses tick 2 (starts at 486); from then on
        // one command is always waiting (no capture in 60 ticks against an idle opponent).
        assert_eq!(g.missed_ticks, 1, "{g:?}");
        assert!(g.queued_behind >= 55 && g.late_commands >= 55, "{g:?}");
    }

    #[test]
    fn realtime_paces_states_without_changing_the_game() {
        let mut cfg = quick_cfg(&["builtin:greedy", "builtin:refbot"], TimingMode::Fixed, 30);
        cfg.tick_ms = 10;
        let r = Registry::with_builtins();
        let fast = play_game(&cfg, &r, 0, 8).unwrap();
        cfg.realtime = true;
        let started = Instant::now();
        let paced = play_game(&cfg, &r, 0, 8).unwrap();
        // States 1..29 are published at 10..290 ms.
        assert!(started.elapsed() >= Duration::from_millis(290));
        let scores = |g: &GameResult| g.seats.iter().map(|s| s.score).collect::<Vec<_>>();
        assert_eq!(scores(&fast), scores(&paced));
    }

    #[test]
    fn slow_bot_gets_late_commands_in_the_model() {
        // 30 ms per state at 20 ms ticks: every reply misses its tick.
        let mut cfg = quick_cfg(&["builtin:slow:ms=30", "builtin:greedy"], TimingMode::Model, 40);
        cfg.tick_ms = 20;
        let r = Registry::with_builtins();
        let g = play_game(&cfg, &r, 0, 5).unwrap();
        let slow = &g.seats[0];
        let fast = &g.seats[1];
        // It falls further behind every state: everything enqueued is late, and the last
        // replies have not even arrived when the game ends.
        assert!(slow.missed_ticks > 30, "{slow:?}");
        assert!(slow.enqueued > 20 && slow.late_commands == slow.enqueued, "{slow:?}");
        assert!(slow.enqueued < slow.commands, "{slow:?}");
        assert!(slow.max_backlog_ms > 100.0, "{slow:?}");
        assert_eq!(fast.late_commands, 0, "{fast:?}");
    }
}
