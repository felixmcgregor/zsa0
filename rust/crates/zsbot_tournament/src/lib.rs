//! Tournament: the three search bots (`uct`, `macro`, `beam`) and sisterbottina under identical
//! conditions. See PLAN.md (phase 2) at the repository root; results are in `runs/tournament/`.
//!
//! * [`registry`]: the zsbots builtins plus `uct`, `macro`, `beam` (each at its shipped
//!   defaults, from its own crate) and `sister-rs` (the verified Rust port of sisterbottina).
//!   `zs-tournament-arena` is `zsbots::arena::cli_main` over it.
//! * [`run_game`]: plays one game through `zsbots::arena::play_game` (same game loop, timing
//!   model and results as `zs-arena`) with every in-process bot wrapped in [`Instrumented`],
//!   which changes nothing the bot sees or does, and records:
//!   - per move: the bot's think time (inside the arena's timed region) and its work, parsed
//!     from its own replay note (`uct`: tree iterations `it=`; `macro`: expansions `it=` and
//!     simulated ticks `sim=`; `beam`: child simulations `n=` and beam width `W=`);
//!   - the seed every in-process bot gets: derived from the game seed, the seat and the bot name
//!     only ([`derive_seed`]), so `sister-rs` seat `s` of game seed `S` is the same opponent in
//!     every run, and recorded in the game record;
//!   - one observer (the first in-process seat to act) copies a few fields of the true state
//!     after every published tick; after the game they give per-seat power-up pickups and uses
//!     by type, Scavenger points per use, captures and their cost, streak resets, scoring ticks,
//!     and per power-up spawn the path distance (with wrap) of every animal and who took it.
//!   `zs-tournament game` runs one job and writes `<run-dir>/games/<job>.json`; the scheduler
//!   `scripts/tournament.py` runs the job lists (seed-major, load-gated) and
//!   `scripts/analyze.py` turns the records into the tables of the report.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use zooscape::engine::game::{cell, Game};
use zooscape::engine::settings::{PowerUpType, Settings};
use zsbots::arena::{self, ArenaConfig, GameResult, PlayerSpec, SeatMode, TimingMode};
use zsbots::bot::{Bot, BotContext};
use zsbots::bots::{BotArgs, Registry};
use zsbots::obs::{animal_guid, Observation};
use zsbots::rng::{hash_str, Rng64};

/// The zsbots builtins plus `uct`, `macro`, `beam` and `sister-rs`.
pub fn registry() -> Registry {
    let mut r = Registry::with_builtins();
    zsbot_uct::register(&mut r);
    zsbot_macro::register(&mut r);
    zsbot_beam::register(&mut r);
    zsbot_sister::register(&mut r);
    r
}

/// Seed of the in-process bot `name` in seat `seat` of a game with seed `game_seed`.
pub fn derive_seed(game_seed: i32, seat: usize, name: &str) -> u64 {
    Rng64::from_parts(&[game_seed as u32 as u64, seat as u64, hash_str(name), 0x7075_726e])
        .next_u64()
}

// --------------------------------------------------------------------------- per-tick snapshots

/// The fields of one animal the analysis needs, from the true state.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct AnimalSnap {
    pub x: i16,
    pub y: i16,
    pub score: i32,
    pub captured: i32,
    /// Held power-up type (`PowerUpType` as i8), -1 for none.
    pub held: i8,
    /// Active power-up type, -1 for none.
    pub active: i8,
    pub active_ticks: i16,
    pub used: i32,
    pub streak: f32,
}

/// The true state after one published tick (only what the analysis needs).
#[derive(Clone, Debug, Default)]
pub struct Snap {
    pub tick: i32,
    pub animals: Vec<AnimalSnap>,
    /// `(cell index, contents)` of power-up cells (power pellets included).
    pub powerups: Vec<(u32, u8)>,
}

fn pu_i8(p: Option<PowerUpType>) -> i8 {
    p.map_or(-1, |k| k as i8)
}

impl Snap {
    pub fn of(game: &Game) -> Snap {
        let animals = game
            .animals
            .iter()
            .map(|a| AnimalSnap {
                x: a.x as i16,
                y: a.y as i16,
                score: a.score,
                captured: a.captured,
                held: pu_i8(a.held),
                active: pu_i8(a.active.map(|x| x.kind)),
                active_ticks: a.active.map_or(0, |x| x.ticks_remaining as i16),
                used: a.power_ups_used,
                streak: a.streak_mult as f32,
            })
            .collect();
        let powerups = game
            .cells
            .iter()
            .enumerate()
            .filter(|(_, &c)| matches!(c, cell::POWER_PELLET | cell::CHAMELEON_CLOAK | cell::SCAVENGER | cell::BIG_MOOSE_JUICE))
            .map(|(i, &c)| (i as u32, c))
            .collect();
        Snap {
            tick: game.tick,
            animals,
            powerups,
        }
    }
}

// ------------------------------------------------------------------------------- shared sink

/// Static map data the analysis needs (from the first observed truth).
#[derive(Clone, Debug, Default)]
pub struct MapData {
    pub width: i32,
    pub height: i32,
    pub traversable: Vec<bool>,
}

/// What the wrappers of one game hand back.
#[derive(Default)]
pub struct GameSink {
    pub seats: Vec<SeatStats>,
    pub snaps: Vec<Snap>,
    pub map: Option<MapData>,
    observer_taken: bool,
}

/// Distribution summary of a per-move quantity.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Dist {
    pub n: usize,
    pub mean: f64,
    pub min: f64,
    pub p10: f64,
    pub p50: f64,
    pub p90: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

impl Dist {
    pub fn of(values: &[f64]) -> Dist {
        if values.is_empty() {
            return Dist::default();
        }
        let mut v = values.to_vec();
        v.sort_by(f64::total_cmp);
        // Nearest rank, like the arena's percentiles.
        let pct = |q: f64| v[((q * v.len() as f64).ceil() as usize).clamp(1, v.len()) - 1];
        Dist {
            n: v.len(),
            mean: round3(v.iter().sum::<f64>() / v.len() as f64),
            min: round3(v[0]),
            p10: round3(pct(0.10)),
            p50: round3(pct(0.50)),
            p90: round3(pct(0.90)),
            p95: round3(pct(0.95)),
            p99: round3(pct(0.99)),
            max: round3(v[v.len() - 1]),
        }
    }
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// Per-seat figures recorded by [`Instrumented`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SeatStats {
    pub seat: usize,
    pub name: String,
    /// The builtin name (`uct`, `macro`, `beam`, `sister-rs`, ...).
    pub kind: String,
    pub seed: u64,
    pub moves: usize,
    /// Think time per move (ms), measured around the bot's `act_with_truth`.
    pub think_ms: Dist,
    pub think_first_ms: f64,
    pub think_over_150: usize,
    pub think_over_160: usize,
    pub think_over_180: usize,
    pub think_over_200: usize,
    /// Moves answered with "send nothing".
    pub nothing_sent: usize,
    /// Work per move from the bot's note: `work_unit` / `work2_unit` say what it counts.
    pub work_unit: String,
    pub work: Dist,
    pub work2_unit: String,
    pub work2: Dist,
    /// Moves whose note shows a fallback (no search result, tracker lost, no plan).
    pub fallbacks: usize,
    /// macro: first steps replaced by the safety check (`SAFE->` / `TRAPPED`).
    pub safety_overrides: usize,
    /// beam: moves that sent nothing because one of its commands was still queued.
    pub queue_waits: usize,
    pub init_error: Option<String>,
}

// ------------------------------------------------------------------------------ the wrapper

type Maker = Box<dyn Fn(u64) -> Result<Box<dyn Bot>, String> + Send>;

/// Wraps an in-process bot without changing what it sees or sends. The inner bot is built in
/// `init`, once the seat is known, with the seed [`derive_seed`]`(game seed, seat, name)`.
pub struct Instrumented {
    kind: String,
    maker: Maker,
    game_seed: i32,
    inner: Option<Box<dyn Bot>>,
    init_error: Option<String>,
    seat: usize,
    seed: u64,
    sink: Arc<Mutex<GameSink>>,
    observer: bool,
    claimed: bool,
    think: Vec<f64>,
    nothing: usize,
    /// Filled by `note()`, which the arena calls once after every `act`, outside its timed
    /// region (`note` takes `&self`, hence the cell).
    notes: RefCell<NoteStats>,
    finished: bool,
}

/// Work counters parsed from the inner bot's notes.
#[derive(Default)]
struct NoteStats {
    /// Moves whose note was parsed (`note()` may be called again for the same move).
    parsed: usize,
    work: Vec<f64>,
    work2: Vec<f64>,
    fallbacks: usize,
    safety: usize,
    queue_waits: usize,
}

impl Instrumented {
    pub fn new(kind: &str, maker: Maker, sink: Arc<Mutex<GameSink>>, game_seed: i32) -> Instrumented {
        Instrumented {
            kind: kind.to_string(),
            maker,
            game_seed,
            inner: None,
            init_error: None,
            seat: usize::MAX,
            seed: 0,
            sink,
            observer: false,
            claimed: false,
            think: Vec::with_capacity(2048),
            nothing: 0,
            notes: RefCell::new(NoteStats::default()),
            finished: false,
        }
    }

    fn units(&self) -> (&'static str, &'static str) {
        match self.kind.as_str() {
            "uct" => ("iterations", ""),
            "macro" => ("expansions", "sim_ticks"),
            "beam" => ("sims", "width"),
            _ => ("", ""),
        }
    }

    /// Parses the work counters out of the inner bot's note for the last move.
    fn parse_note(kind: &str, ns: &mut NoteStats, note: &str) {
        match kind {
            "uct" => {
                if let Some(v) = num_after(note, "it=") {
                    ns.work.push(v as f64);
                }
                if note.starts_with("fallback") {
                    ns.fallbacks += 1;
                }
            }
            "macro" => {
                if let Some(v) = num_after(note, "it=") {
                    ns.work.push(v as f64);
                }
                if let Some(v) = num_after(note, "sim=") {
                    ns.work2.push(v as f64);
                }
                if note.contains("SAFE->") || note.contains("TRAPPED(") {
                    ns.safety += 1;
                }
                if note.contains("no decision") || note.contains("not tracking") {
                    ns.fallbacks += 1;
                }
            }
            "beam" => {
                if note.contains("still queued") {
                    ns.queue_waits += 1;
                } else if note.contains("no plan") || note.contains("not tracking") {
                    ns.fallbacks += 1;
                } else {
                    if let Some(v) = num_after(note, "n=") {
                        ns.work.push(v as f64);
                    }
                    if let Some(v) = num_after(note, "W=") {
                        ns.work2.push(v as f64);
                    }
                }
            }
            _ => {}
        }
    }

    fn stats(&self) -> SeatStats {
        let (u1, u2) = self.units();
        let over = |ms: f64| self.think.iter().filter(|&&t| t > ms).count();
        let ns = self.notes.borrow();
        SeatStats {
            seat: self.seat,
            name: self.inner.as_ref().map_or_else(|| self.kind.clone(), |b| b.name()),
            kind: self.kind.clone(),
            seed: self.seed,
            moves: self.think.len(),
            think_ms: Dist::of(&self.think),
            think_first_ms: round3(self.think.first().copied().unwrap_or(0.0)),
            think_over_150: over(150.0),
            think_over_160: over(160.0),
            think_over_180: over(180.0),
            think_over_200: over(200.0),
            nothing_sent: self.nothing,
            work_unit: u1.to_string(),
            work: Dist::of(&ns.work),
            work2_unit: u2.to_string(),
            work2: Dist::of(&ns.work2),
            fallbacks: ns.fallbacks,
            safety_overrides: ns.safety,
            queue_waits: ns.queue_waits,
            init_error: self.init_error.clone(),
        }
    }
}

/// The number right after `key` where `key` starts the text or follows a space.
fn num_after(text: &str, key: &str) -> Option<u64> {
    let mut from = 0;
    while let Some(pos) = text[from..].find(key) {
        let at = from + pos;
        let ok = at == 0 || text.as_bytes()[at - 1] == b' ';
        let rest = &text[at + key.len()..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if ok && !digits.is_empty() {
            return digits.parse().ok();
        }
        from = at + key.len();
    }
    None
}

impl Bot for Instrumented {
    fn name(&self) -> String {
        self.inner.as_ref().map_or_else(|| self.kind.clone(), |b| b.name())
    }

    fn init(&mut self, ctx: &BotContext) {
        self.seat = (0..8).find(|&i| animal_guid(i) == ctx.me).unwrap_or(usize::MAX);
        self.seed = derive_seed(self.game_seed, self.seat, &self.kind);
        match (self.maker)(self.seed) {
            Ok(mut bot) => {
                bot.init(ctx);
                self.inner = Some(bot);
            }
            Err(e) => self.init_error = Some(format!("cannot build {}: {e}", self.kind)),
        }
    }

    fn act(&mut self, obs: &Observation, budget: Duration) -> Option<u8> {
        let Some(bot) = self.inner.as_mut() else {
            return None;
        };
        let t0 = Instant::now();
        let r = bot.act(obs, budget);
        self.think.push(t0.elapsed().as_secs_f64() * 1000.0);
        if r.is_none() {
            self.nothing += 1;
        }
        r
    }

    fn act_with_truth(&mut self, obs: &Observation, truth: &Game, budget: Duration) -> Option<u8> {
        if !self.claimed {
            self.claimed = true;
            let mut sink = self.sink.lock().unwrap();
            if !sink.observer_taken {
                sink.observer_taken = true;
                self.observer = true;
                sink.map = Some(MapData {
                    width: truth.width(),
                    height: truth.height(),
                    traversable: truth.shared.traversable.clone(),
                });
            }
        }
        if self.observer {
            let snap = Snap::of(truth);
            self.sink.lock().unwrap().snaps.push(snap);
        }
        let Some(bot) = self.inner.as_mut() else {
            return None;
        };
        let t0 = Instant::now();
        let r = bot.act_with_truth(obs, truth, budget);
        self.think.push(t0.elapsed().as_secs_f64() * 1000.0);
        if r.is_none() {
            self.nothing += 1;
        }
        r
    }

    /// The arena calls this once right after every act, outside its timed region.
    fn note(&self) -> Option<String> {
        let note = self.inner.as_ref().and_then(|b| b.note());
        let mut ns = self.notes.borrow_mut();
        if ns.parsed < self.think.len() {
            ns.parsed = self.think.len();
            if let Some(n) = &note {
                Instrumented::parse_note(&self.kind, &mut ns, n);
            }
        }
        note
    }

    fn failure(&self) -> Option<String> {
        self.init_error
            .clone()
            .or_else(|| self.inner.as_ref().and_then(|b| b.failure()))
    }

    fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        if let Some(b) = self.inner.as_mut() {
            b.finish();
        }
        let stats = self.stats();
        self.sink.lock().unwrap().seats.push(stats);
    }
}

/// [`registry`] with every bot wrapped in [`Instrumented`] for one game with seed `game_seed`.
pub fn instrumented_registry(sink: Arc<Mutex<GameSink>>, game_seed: i32) -> Registry {
    let base = Arc::new(registry());
    let mut r = Registry::empty();
    for (name, help) in base.list() {
        let base = base.clone();
        let sink = sink.clone();
        let kind = name.clone();
        r.register(&name, &help, move |a: &BotArgs| {
            let base = base.clone();
            let args = a.clone();
            let maker: Maker = Box::new(move |seed: u64| {
                base.make(&BotArgs {
                    seed,
                    ..args.clone()
                })
            });
            Ok(Box::new(Instrumented::new(&kind, maker, sink.clone(), game_seed)))
        });
    }
    r
}

// --------------------------------------------------------------------------------- analysis

/// Path distances (4-neighbour, wrapping round the edges like animals) from `(x, y)`.
pub fn bfs(map: &MapData, x: i32, y: i32) -> Vec<i32> {
    let (w, h) = (map.width, map.height);
    let n = (w * h) as usize;
    let mut dist = vec![-1i32; n];
    let start = (y * w + x) as usize;
    if start >= n {
        return dist;
    }
    dist[start] = 0;
    let mut queue = VecDeque::with_capacity(n);
    queue.push_back((x, y));
    while let Some((cx, cy)) = queue.pop_front() {
        let d = dist[(cy * w + cx) as usize];
        for (dx, dy) in [(0, -1), (0, 1), (-1, 0), (1, 0)] {
            let nx = (cx + dx + w) % w;
            let ny = (cy + dy + h) % h;
            let ni = (ny * w + nx) as usize;
            if dist[ni] < 0 && map.traversable[ni] {
                dist[ni] = d + 1;
                queue.push_back((nx, ny));
            }
        }
    }
    dist
}

fn pu_name(contents: u8) -> &'static str {
    match contents {
        cell::POWER_PELLET => "power_pellet",
        cell::CHAMELEON_CLOAK => "cloak",
        cell::SCAVENGER => "scavenger",
        cell::BIG_MOOSE_JUICE => "moose_juice",
        _ => "?",
    }
}

fn held_contents(held: i8) -> u8 {
    match held {
        1 => cell::CHAMELEON_CLOAK,
        2 => cell::SCAVENGER,
        3 => cell::BIG_MOOSE_JUICE,
        _ => cell::EMPTY,
    }
}

/// One power-up that appeared on the board.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpawnEvent {
    pub kind: String,
    pub tick: i32,
    pub x: i32,
    pub y: i32,
    /// Path distance from every seat's animal at the spawn tick (-1 = unreachable).
    pub dist: Vec<i32>,
    /// Seats holding a power-up at the spawn tick (they cannot pick up anything but a power pellet).
    pub holding: Vec<bool>,
    pub taken_by: Option<usize>,
    pub taken_tick: Option<i32>,
}

/// Per-seat game figures from the snapshots.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SeatPlay {
    pub seat: usize,
    pub pickups: BTreeMap<String, u32>,
    pub uses: BTreeMap<String, u32>,
    /// Score gained over each Scavenger activation (5 ticks, includes its ordinary pellets).
    pub scavenger_points: Vec<i64>,
    /// Power pellets eaten while Big Moose Juice was active.
    pub moose_power_pellets: u32,
    /// Ticks between pickup and use, per used item.
    pub hold_ticks: Vec<i32>,
    pub captures: u32,
    pub capture_loss: i64,
    pub streak_resets: u32,
    pub scoring_ticks: u32,
    /// Score after ticks 250, 500, ..., 1750 and at the last observed tick.
    pub score_at: Vec<i32>,
}

/// Turns the snapshots into per-seat figures and spawn events.
pub fn analyse(snaps: &[Snap], map: Option<&MapData>, seats: usize) -> (Vec<SeatPlay>, Vec<SpawnEvent>) {
    let mut play: Vec<SeatPlay> = (0..seats)
        .map(|s| SeatPlay {
            seat: s,
            ..SeatPlay::default()
        })
        .collect();
    let mut spawns: Vec<SpawnEvent> = Vec::new();
    // cell -> index into spawns of the power-up currently there
    let mut open: BTreeMap<u32, usize> = BTreeMap::new();
    let mut picked_at: Vec<Option<i32>> = vec![None; seats];
    let mut scav_acc: Vec<Option<i64>> = vec![None; seats];
    let checkpoints = [250, 500, 750, 1000, 1250, 1500, 1750];
    let width = map.map_or(51, |m| m.width);
    for (k, snap) in snaps.iter().enumerate() {
        let prev = if k > 0 { Some(&snaps[k - 1]) } else { None };
        // Power-ups that vanished: who took them.
        if let Some(p) = prev {
            for &(c, contents) in &p.powerups {
                if snap.powerups.iter().any(|&(c2, k2)| c2 == c && k2 == contents) {
                    continue;
                }
                let (x, y) = ((c as i32) % width, (c as i32) / width);
                let on: Vec<usize> = (0..seats.min(snap.animals.len()))
                    .filter(|&s| snap.animals[s].x as i32 == x && snap.animals[s].y as i32 == y)
                    .collect();
                let taker = if contents == cell::POWER_PELLET {
                    on.iter()
                        .copied()
                        .find(|&s| snap.animals[s].score > p.animals[s].score)
                        .or_else(|| on.first().copied())
                } else {
                    on.iter()
                        .copied()
                        .find(|&s| snap.animals[s].held >= 0 && held_contents(snap.animals[s].held) == contents && p.animals[s].held != snap.animals[s].held)
                        .or_else(|| on.first().copied())
                };
                if let Some(idx) = open.remove(&c) {
                    spawns[idx].taken_by = taker;
                    spawns[idx].taken_tick = Some(snap.tick);
                }
                if let Some(s) = taker {
                    *play[s].pickups.entry(pu_name(contents).to_string()).or_default() += 1;
                    if contents == cell::POWER_PELLET {
                        let moose = |a: &AnimalSnap| a.active == PowerUpType::BigMooseJuice as i8;
                        if moose(&p.animals[s]) || moose(&snap.animals[s]) {
                            play[s].moose_power_pellets += 1;
                        }
                    } else {
                        picked_at[s] = Some(snap.tick);
                    }
                }
            }
        }
        // Power-ups that appeared.
        for &(c, contents) in &snap.powerups {
            let existed = prev.is_some_and(|p| p.powerups.iter().any(|&(c2, k2)| c2 == c && k2 == contents));
            if existed {
                continue;
            }
            let (x, y) = ((c as i32) % width, (c as i32) / width);
            let dist: Vec<i32> = (0..seats.min(snap.animals.len()))
                .map(|s| match map {
                    Some(m) => {
                        let d = bfs(m, snap.animals[s].x as i32, snap.animals[s].y as i32);
                        d[c as usize]
                    }
                    None => -1,
                })
                .collect();
            let holding: Vec<bool> = (0..seats.min(snap.animals.len())).map(|s| snap.animals[s].held >= 0).collect();
            open.insert(c, spawns.len());
            spawns.push(SpawnEvent {
                kind: pu_name(contents).to_string(),
                tick: snap.tick,
                x,
                y,
                dist,
                holding,
                taken_by: None,
                taken_tick: None,
            });
        }
        // Per-animal changes.
        for s in 0..seats.min(snap.animals.len()) {
            let a = &snap.animals[s];
            let Some(p) = prev.map(|p| &p.animals[s]) else {
                continue;
            };
            if a.score > p.score {
                play[s].scoring_ticks += 1;
            }
            let captured = a.captured > p.captured;
            if captured {
                play[s].captures += (a.captured - p.captured) as u32;
                play[s].capture_loss += (p.score as i64 - a.score as i64).max(0);
            } else if p.streak > 1.0 && a.streak <= 1.0 {
                play[s].streak_resets += 1;
            }
            if a.used > p.used {
                let kind = match p.held {
                    1 => "cloak",
                    2 => "scavenger",
                    3 => "moose_juice",
                    _ => "?",
                };
                *play[s].uses.entry(kind.to_string()).or_default() += 1;
                if let Some(t) = picked_at[s].take() {
                    play[s].hold_ticks.push(snap.tick - t);
                }
                // A pickup in the same tick as the use (use, then step onto another power-up).
                if a.held >= 0 {
                    picked_at[s] = Some(snap.tick);
                }
            }
            // Scavenger windows.
            let scav = PowerUpType::Scavenger as i8;
            let delta = a.score as i64 - p.score as i64;
            if a.active == scav && (p.active != scav || a.used > p.used) {
                if let Some(acc) = scav_acc[s].take() {
                    play[s].scavenger_points.push(acc);
                }
                scav_acc[s] = Some(delta.max(0));
            } else if a.active == scav || p.active == scav {
                if let Some(acc) = scav_acc[s].as_mut() {
                    if !captured {
                        *acc += delta;
                    }
                }
                if a.active != scav {
                    if let Some(acc) = scav_acc[s].take() {
                        play[s].scavenger_points.push(acc);
                    }
                }
            }
        }
        if checkpoints.contains(&snap.tick) {
            for s in 0..seats.min(snap.animals.len()) {
                play[s].score_at.push(snap.animals[s].score);
            }
        }
    }
    if let Some(last) = snaps.last() {
        for s in 0..seats.min(last.animals.len()) {
            if let Some(acc) = scav_acc[s].take() {
                play[s].scavenger_points.push(acc);
            }
            play[s].score_at.push(last.animals[s].score);
        }
    }
    (play, spawns)
}

// ------------------------------------------------------------------------------- one game

/// One tournament game.
#[derive(Clone, Debug)]
pub struct GameJob {
    pub game_index: usize,
    pub seed: i32,
    /// Player specs in seat order.
    pub players: Vec<String>,
    pub budget_ms: u64,
    pub timing: TimingMode,
    pub engine_first_tick_ms: f64,
    pub engine_tick_ms: f64,
    pub max_ticks: i32,
    pub replay_dir: Option<PathBuf>,
    /// Working directory for external bots and their logs.
    pub work_dir: PathBuf,
}

/// Plays `job` and returns the arena result and the record (instrumentation and analysis).
pub fn run_game(job: &GameJob) -> Result<(GameResult, Value), String> {
    let sink = Arc::new(Mutex::new(GameSink::default()));
    let reg = instrumented_registry(sink.clone(), job.seed);
    let players: Vec<PlayerSpec> = job
        .players
        .iter()
        .map(|s| PlayerSpec::parse(s))
        .collect::<Result<_, _>>()?;
    // Catch bad parameters before the game starts.
    let base = registry();
    for p in &players {
        if let PlayerSpec::Builtin { name, params } = p {
            base.make(&BotArgs {
                name: name.clone(),
                params: params.clone(),
                seed: 1,
            })?;
        }
    }
    let mut settings = Settings::competition();
    settings.max_ticks = job.max_ticks;
    let cfg = ArenaConfig {
        players,
        seeds: vec![job.seed],
        jobs: 1,
        budget_ms: job.budget_ms,
        timing: job.timing,
        settings,
        seats: SeatMode::Fixed,
        out: Some(job.work_dir.clone()),
        replay_dir: job.replay_dir.clone(),
        replay_every: 1,
        quiet: true,
        engine_first_tick_ms: job.engine_first_tick_ms,
        engine_tick_ms: job.engine_tick_ms,
        ..ArenaConfig::default()
    };
    let started = Instant::now();
    let result = arena::play_game(&cfg, &reg, job.game_index, job.seed)?;
    let wall = started.elapsed().as_secs_f64();
    let sink = sink.lock().unwrap();
    let n = job.players.len();
    let (play, spawns) = analyse(&sink.snaps, sink.map.as_ref(), n);
    let mut seat_stats: Vec<Value> = vec![Value::Null; n];
    for s in &sink.seats {
        if s.seat < n {
            seat_stats[s.seat] = serde_json::to_value(s).unwrap_or(Value::Null);
        }
    }
    let record = json!({
        "game_index": job.game_index,
        "seed": job.seed,
        "players": job.players,
        "budget_ms": job.budget_ms,
        "timing": job.timing,
        "engine_first_tick_ms": job.engine_first_tick_ms,
        "engine_tick_ms": job.engine_tick_ms,
        "max_ticks": job.max_ticks,
        "wall_s": round3(wall),
        "snapshots": sink.snaps.len(),
        "instrumented": seat_stats,
        "play": play,
        "spawns": spawns,
    });
    Ok((result, record))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_numbers() {
        assert_eq!(num_after("U(=) it=1234+0 dep=7", "it="), Some(1234));
        assert_eq!(num_after("t5 U  v=1.0k | plan x | it=200 n=31 d=3 sim=14000 12ms", "sim="), Some(14000));
        assert_eq!(num_after("send UUDD v=12 W=110 D=39 n=8800 60ms | U:1", "n="), Some(8800));
        assert_eq!(num_after("send UUDD v=12 W=110 D=39 n=8800 60ms | U:1", "W="), Some(110));
        assert_eq!(num_after("xit=5", "it="), None);
    }

    #[test]
    fn registry_has_all_bots() {
        let r = registry();
        for name in ["uct", "macro", "beam", "sister-rs", "refbot", "greedy"] {
            assert!(r.contains(name), "{name}");
        }
    }

    #[test]
    fn seeds_depend_on_seat_and_game() {
        assert_ne!(derive_seed(1, 0, "sister-rs"), derive_seed(1, 1, "sister-rs"));
        assert_ne!(derive_seed(1, 0, "sister-rs"), derive_seed(2, 0, "sister-rs"));
        assert_eq!(derive_seed(7, 3, "sister-rs"), derive_seed(7, 3, "sister-rs"));
    }
}
