//! Rust port of sisterbottina (`EC2025_submit/ec-bot-2025`, the heuristic Dijkstra/A* bot that
//! was submitted to the Entelect Challenge 2025): a fast in-process opponent for the arena, an
//! opponent model for search bots ([`model::SisterModel`]) and a way to study its weaknesses.
//! The real bot (`dotnet/BotBridge`) stays the evaluation reference.
//!
//! MEASURED AGREEMENT (details in "Verification" below): in deterministic mode the port and the
//! C# sources (patched only for reproducible tie-breaks) send the same command in 151,523 of
//! 151,523 states (43 games) and 16,600 of 16,600 fuzzed states. In normal (random) mode it
//! agrees with the real bot in 93.36% of states (4 sisters, 159,920 states), exactly the 93.33%
//! at which the real bot agrees with a second copy of itself (and the port with itself: 93.48%),
//! in every situation; scores, captures and power-ups match within noise (4-sister captures are
//! borderline, see below). One decision takes 0.44 ms (mean, idle machine).
//!
//! # What is ported
//!
//! `BotService.ProcessState` and everything it calls, literally: the state kept between states
//! (`_lastPos`, `_secondlastPos`, `numWait`, `zookeeperInAreaCount`, `_peakPelletsInArea`, the
//! bot's own `ScoreStreak` estimate, `_currentDirection`, dead ends, warp points), the
//! power-up decision block, `DijkstraMain.DijkstraSearch` (cost function, visited keys of the
//! last four path cells, the `minSteps`/`maxPellets` target growth, step limit 3000),
//! `AStarMain.AStarSearchPellet`, `BotSearch.EscapeZookeeper`,
//! `BotSearch.CalculateMaxPellets3`, `Search.FindDeadEnds`, `Search.CheckWarp`, the (buggy)
//! warp distances of `ASearch`, `Search.GetAction` and the zookeeper/animal area sets of
//! `Utils`. Code paths that `BotService` never enables (`useClusterCost`,
//! `useClusterBoostSimple`, `useClusterBoost2`, `densestDirectionBoost`, `densestCluster`,
//! `PelletEvaluator3Ahead`) are not ported. Modules: [`grid`] (helpers), [`search`] (the three
//! searches), [`service`] (`ProcessState`), [`view`] (input from an observation or a simulator
//! game), [`model`] (opponent model).
//!
//! # Sources of nondeterminism in the C# and how the port handles them
//!
//! * **Priority-queue ties.** The three searches order their `SortedSet` by cost, then by
//!   `tuple.GetHashCode()`. The tuple contains a freshly allocated path `List`, whose identity
//!   hash is mixed by `System.HashCode` (random seed per process): an effectively uniform random
//!   key per frontier entry. The port draws a 64-bit key per entry from its seeded PRNG
//!   ([`search::Ties::Random`]), which gives the same distribution and is deterministic given
//!   the seed. (A `SortedSet` also drops an entry whose cost *and* 32-bit hash equal another's;
//!   by the birthday bound that is rare, roughly once per 10^4-10^5 searches, and not modelled.)
//! * **`new Random()`** (unseeded) in `Search.GetAction` (random move when the path has fewer
//!   than two cells: `Next(1, 4)` then a uniformly chosen non-wall, non-zookeeper neighbour) and
//!   in `DijkstraSearch`'s direction shuffle. The port uses its seeded PRNG for the former; the
//!   shuffle cannot change any result (children are ordered by cost and their own random key,
//!   and nothing in an expansion depends on its siblings), so it only draws its four numbers in
//!   deterministic mode to keep the oracle's stream aligned.
//! * **The background dead-end Task** is started on the first state and its result is only used
//!   once a later state finds it completed. On the real engine (200 ms between states) and in
//!   BotBridge (which waits for it after replying) that is always the second state; the port
//!   computes the same set and makes it visible from the second call (`dead_delay=1`, default).
//! * **The tick-1 NullReferenceException.** On its first state `_deadEnds` is still null, and
//!   `DijkstraSearch` dereferences it as soon as it expands a node whose neighbour is the node's
//!   parent or the last/second-last position. The spawn sits in a 3x3 empty box, so whether that
//!   happens depends on the map and the random tie-breaks; when it does, the bot sends nothing
//!   and `_lastPos` is not updated. The port models every C# exception explicitly
//!   ([`search::Exc`]: null dead ends, `string.Join` on null dead ends when a search hits its step
//!   limit on the first state, `path[i]` out of range in the Big Moose Juice check): the state
//!   updates made before the throw persist and the bot sends nothing, as with the SignalR client.
//! * **HashSet/Dictionary enumeration order** never influences a decision: every C# set is only
//!   used for membership or counting (dead ends, visited, collected, zookeeper areas), and lists
//!   (animals, zookeepers, power-up cells in the engine's x-major `Cells` order, warp points) are
//!   iterated in the same order as in the C#.
//! * **Stopwatch** timers only feed log lines and console colours; the searches are bounded by
//!   step counts, so CPU load never changes a decision.
//!
//! # Deterministic mode (verification against the C#)
//!
//! `det=1` switches the tie keys to FNV-1a 64 of the entry's path and the `Random` calls to one
//! seeded `System.Random` (`detseed`, default 12345), exactly what `oracle/` patches into a copy
//! of the C# sources (`a.GetHashCode()` -> `DetTie.Key(a.path)`, `new Random()` ->
//! `DetTie.Rng`). Port and patched C# must then agree on every single action, which tests every
//! line of the port except the tie-break distribution itself.
//!
//! # Bot specs
//!
//! `builtin:sister-rs[:seed=N,det=1,detseed=N,dead_delay=N]`. The bot needs no time budget: its
//! work is bounded by the C# step limits (see the measured think times below). Binaries:
//! `zs-sister-arena` (`zs-arena` with `sister-rs` registered), `zs-sister-bot` (stdio),
//! `zs-sister-eval` (the measurements below: `shadow` with per-situation agreement and the
//! opponent-model test, `fuzz` against the oracle, `bench`).
//!
//! # Verification
//!
//! Measured 2026-12-21 with `zs-sister-eval`, fixed timing (every reply is applied in the next
//! tick, random command order per tick), competition settings unless noted. "Real bot" is
//! sisterbottina's own code through `dotnet/BotBridge`. Raw output: `runs/bots/sister/`. Load
//! averages during the game batches were 10-67 (other jobs on the machine); with fixed timing
//! and step-bounded searches that cannot change a result, only the timings below.
//!
//! **Exact logic (deterministic mode against the patched C# oracle, `oracle/`).** 151,523 of
//! 151,523 commands identical in 43 games: 4 sisters (9 games, 59,164 states incl. 2 games cut at
//! 400 ticks), 1 sister + 3 refbots (9 games, 17,991), and the `small21_fast`, `small31_fast`,
//! `fast_spawns` and `tiny_eat_all` overlays of `zooscape/tests/settings` (25 games, 74,368).
//! Plus 16,600 of 16,600 states from `zs-sister-eval fuzz`, which mutates observations into rare
//! situations (only dead-end pellets left, zookeepers next to the bot, random held/active
//! power-ups, extra power-up cells, ticks past 975, position jumps, animals next to the bot).
//! Covered: Dijkstra, power-up A*, pellet A* (786 states, small maps), EscapeZookeeper (4,112
//! states, all from the fuzzer: it never triggered in a full game), wait, item use (1,196) and
//! all three exceptions (null dead ends, `path[i]` out of range, `string.Join` on null dead
//! ends). `tests/golden_det.rs` replays three of these games without dotnet.
//!
//! **Random mode against the real bot.** The real bot drives; the port and a second real bot
//! shadow the same observations. The second real bot measures how often the real bot agrees
//! with itself (its tie-breaks are random), which is the ceiling:
//!
//! | lineup | states | port = real | real = real (ceiling) |
//! |---|---|---|---|
//! | 4 sisters, 20 games | 159,920 | 93.36% [93.24, 93.48] | 93.33% [93.20, 93.45] |
//! | 1 sister + 3 refbots, 16 games | 31,984 | 92.42% [92.12, 92.70] | 92.31% [92.01, 92.60] |
//!
//! By situation (4 sisters; port / ceiling, states): zookeeper within Manhattan distance 4:
//! 94.86 / 94.77% (28,949); zookeeper at 5-9: 94.94 / 95.17% (27,721); zookeeper at 10+: 92.51 /
//! 92.43% (103,250); far from everything (no zookeeper within 9, nothing held or active, no
//! power-up within 10): 92.29 / 92.20% (83,148); holding a cloak: 93.71 / 93.15% (4,625),
//! scavenger: 93.41 / 93.74% (3,883), moose juice: 94.97 / 93.85% (537); cloak active: 94.04 /
//! 93.75% (3,489); power-up within 10: 94.72 / 94.66% (18,473); first state: 80 / 80% (80). Two
//! port shadows on port-driven games (same 20 seeds) agree with each other in 93.48% [93.36,
//! 93.60] (zookeeper within 4: 94.85%, far from everything: 92.29%), so port = real, real = real
//! and port = port coincide: the remaining disagreement is the bot's own randomness, and the port
//! draws its random choices with the same spread as the C#.
//!
//! **Scores** (per-animal means, 95% CI over games; seeds: real 8201-8240 and 8301-8316, port
//! 8201-8300 and 8301-8400):
//!
//! | lineup | metric | port | real | port - real |
//! |---|---|---|---|---|
//! | 4 sisters (port 100 games, real 40) | score | 527,964 ± 6,659 | 537,918 ± 11,739 | -9,955 ± 13,496 |
//! | | captured | 0.345 ± 0.065 | 0.269 ± 0.081 | +0.076 ± 0.104 |
//! | | power-ups used | 5.24 ± 0.16 | 5.52 ± 0.25 | -0.28 ± 0.30 |
//! | 1 sister + 3 refbots (100 / 16) | sister score | 573,741 ± 17,028 | 567,048 ± 43,190 | +6,694 ± 46,426 |
//! | | sister captured | 0.48 ± 0.15 | 0.38 ± 0.27 | +0.11 ± 0.31 |
//! | | sister power-ups | 3.76 ± 0.37 | 3.00 ± 0.80 | +0.76 ± 0.88 |
//! | | refbot score | 68,316 ± 5,687 | 75,996 ± 16,865 | -7,680 ± 17,798 |
//!
//! All these differences are inside their 95% intervals. Paired by seed on the 40 common
//! 4-sister seeds, captures differ by +0.16 ± 0.14 per animal, just outside (score -13,585 ±
//! 13,743, power-ups -0.21 ± 0.37). No mechanism is known: the logic is exact, the per-situation
//! agreement (zookeeper-near states included) equals the ceiling, and the real bot's own capture
//! rate varies a lot between runs (0.3 in lockstep and 1.1 on the real engine in
//! `runs/reports/arena.json`).
//!
//! **Opponent model** ([`model`]; 4 sisters, 20 games; every 5th state the next 10 ticks are
//! simulated from the true state with all four animals driven by their models): the predicted
//! command k states ahead matches the real one in 93.7% (k=1), 78.3% (k=5) and 68.2% (k=10) of
//! cases, the predicted position after k ticks in 93.7%, 73.3% and 58.3%. Following the last
//! planned path instead of re-deciding: commands 93.4 / 68.4 / 51.8%, positions 93.7 / 62.8 /
//! 38.1%. With 1 sister + 3 refbots, predicting the sister from the zstracker root of a refbot
//! seat instead of the true state loses almost nothing: k=5 73.9% (true state 74.1%), k=10
//! 61.1% (61.8%); the refbots are not modelled and keep their last command in the simulation. Cost (load average about 20): one model decision 0.61 ms (mean), cloning a game plus
//! four models 12 µs.
//!
//! **Speed** (`zs-sister-eval bench`, 4 in-process sisters, 8 games, 63,936 decisions, one
//! thread). Load average 4-5 on 14 cores: 0.44 ms mean, p50 0.40, p90 0.76, p99 1.57, p99.9 2.52,
//! max 6.9 ms; first decision (includes dead ends plus warp points, 0.07 ms) 0.15 ms mean, 0.29
//! ms max. Load average 17-21: 0.56 ms mean, p99 2.27, max 12.3 ms. The real bot through
//! BotBridge in the 4-sister agreement games (load about 20): 13.2 ms mean, p99 61 ms (stdio
//! round trip included).
//!
//! **In-process = stdio.** `builtin:sister-rs:seed=N` and the same spec served by
//! `zs-sister-bot` give identical games in `zs-sister-arena run --timing fixed` (5 games, 10,005
//! states, every position, score and command equal).

pub mod grid;
pub mod model;
pub mod search;
pub mod service;
pub mod view;

use search::{BotRng, Ties};
use service::{Branch, SisterState, Work, WAIT};
use std::time::Duration;
use view::View;
use zooscape::engine::dotnet_random::DotNetRandom;
use zooscape::engine::game::Game;
use zsbots::bot::{Bot, BotContext};
use zsbots::bots::{BotArgs, Registry};
use zsbots::obs::Observation;
use zsbots::rng::Rng64;

/// How the port draws its random numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Seeded PRNG for tie keys and random moves (faithful distribution).
    Random { seed: u64 },
    /// Path-hash tie keys and a seeded `System.Random`, as in the patched C# oracle.
    Det { seed: i32 },
}

/// Fresh bot state for a mode.
pub fn new_state(mode: Mode) -> SisterState {
    match mode {
        Mode::Random { seed } => {
            let mut r = Rng64::from_parts(&[seed, 0x0051_57e2]);
            let ties = Ties::Random(Rng64::new(r.next_u64()));
            let rng = BotRng::Random(Rng64::new(r.next_u64()));
            SisterState::new(ties, rng)
        }
        Mode::Det { seed } => SisterState::new(Ties::Det, BotRng::Det(Box::new(DotNetRandom::new(seed)))),
    }
}

/// sisterbottina as an in-process [`Bot`].
pub struct SisterBot {
    mode: Mode,
    dead_delay: u64,
    me: String,
    state: SisterState,
    work: Work,
    note: Option<String>,
}

impl SisterBot {
    pub fn new(mode: Mode) -> SisterBot {
        SisterBot {
            mode,
            dead_delay: 1,
            me: String::new(),
            state: new_state(mode),
            work: Work::default(),
            note: None,
        }
    }

    /// From registry arguments: `seed`, `det`, `detseed`, `dead_delay`.
    pub fn from_args(a: &BotArgs) -> Result<SisterBot, String> {
        a.only(&["det", "detseed", "dead_delay"])?;
        let mode = if a.get_bool("det", false)? {
            Mode::Det { seed: a.get_i64("detseed", 12345)? as i32 }
        } else {
            Mode::Random { seed: a.seed()? }
        };
        let mut b = SisterBot::new(mode);
        b.dead_delay = a.get_u64("dead_delay", 1)?;
        b.state.dead_end_delay = b.dead_delay;
        Ok(b)
    }

    /// The bot's internal state (read-only).
    pub fn state(&self) -> &SisterState {
        &self.state
    }

    /// `ProcessState` on a view; `None` = send nothing.
    pub fn decide(&mut self, v: &View) -> Option<u8> {
        let r = self.state.process_state(v, &mut self.work);
        self.note = Some(describe(&self.state, &r));
        match r {
            Ok(a) if (1..=5).contains(&a) => Some(a),
            _ => None,
        }
    }
}

/// One-line description of the last decision (shown in replays).
pub fn describe(s: &SisterState, r: &Result<u8, search::Exc>) -> String {
    let what = match r {
        Ok(WAIT) => "wait".to_string(),
        Ok(a) => ["?", "up", "down", "left", "right", "use"].get(*a as usize).unwrap_or(&"?").to_string(),
        Err(e) => format!("threw {e:?}"),
    };
    let branch = match s.last_branch {
        Branch::None => "-",
        Branch::Wait => "wait",
        Branch::Escape => "escape",
        Branch::PowerUp => "power-up A*",
        Branch::AStar => "pellet A*",
        Branch::Dijkstra => "dijkstra",
        Branch::Exception => "exception",
    };
    let head: Vec<String> = s.current_path.iter().skip(1).take(6).map(|(y, x)| format!("{x},{y}")).collect();
    format!(
        "{what} | {branch} target={} streak={:.1} zkcount={} path[{}]: {}",
        s.last_target,
        s.streak.multiplier,
        s.zookeeper_in_area_count,
        s.current_path.len(),
        head.join(" ")
    )
}

impl Bot for SisterBot {
    fn name(&self) -> String {
        "sister-rs".to_string()
    }

    fn init(&mut self, ctx: &BotContext) {
        self.me = ctx.me.clone();
        self.state = new_state(self.mode);
        self.state.dead_end_delay = self.dead_delay;
        self.work = Work::default();
        self.note = None;
    }

    fn act(&mut self, obs: &Observation, _budget: Duration) -> Option<u8> {
        let v = View::from_obs(obs, &self.me);
        self.decide(&v)
    }

    fn act_with_truth(&mut self, obs: &Observation, _truth: &Game, budget: Duration) -> Option<u8> {
        // The bot only ever uses the observation.
        self.act(obs, budget)
    }

    fn note(&self) -> Option<String> {
        self.note.clone()
    }
}

/// Adds `sister-rs` to a registry.
pub fn register(r: &mut Registry) {
    r.register(
        "sister-rs",
        "Rust port of sisterbottina [seed=N det=0|1 detseed=N dead_delay=1]",
        |a| Ok(Box::new(SisterBot::from_args(a)?)),
    );
}

/// The zsbots builtins plus `sister-rs`.
pub fn registry() -> Registry {
    let mut r = Registry::with_builtins();
    register(&mut r);
    r
}
