//! Hidden-state tracker: turns the stream of [`Observation`]s one bot receives (plus the
//! actions it sent) into a full [`Game`] that search can simulate from. See `PLAN.md`, phase 2.
//!
//! # API
//!
//! ```ignore
//! let mut tracker = Tracker::new(&ctx);
//! // for every published state, in order; `last` = what this bot replied to the previous one
//! tracker.update(&obs, last);
//! let mut game = tracker.root();          // point estimate right after `obs.tick`
//! game.enqueue(tracker.me(), action);     // + predicted actions for the others
//! game.tick();
//! let sample = tracker.sample_root(seed); // determinized hypothesis for root sampling
//! ```
//!
//! # What is inferred, and how
//!
//! Everything a bot sees is copied from the observation (cells, positions, scores, captures,
//! distances, viability, held/active power-ups). The rest is reconstructed by replaying each
//! engine tick against the observation (`infer.rs`):
//!
//! * **Animal phase** ([`replica`]): for every animal the command it executed (own: from our
//!   queue model, including "applied a tick late" and "lost", with the late probability
//!   learned online from the ticks that reveal it, see [`Tracker::p_late`]; others: from the
//!   displacement, with wrap-around; captured animals: every move consistent with the
//!   capture), then the engine's per-animal steps in command order (all orders are tried
//!   when animals compete for a cell or a scavenger box). The scoring operations are replayed
//!   for every streak
//!   hypothesis and only those that reproduce the observed score survive, which pins
//!   multiplier and missed-pellet counter exactly (and re-pins them after any doubt as soon as
//!   a pellet is eaten).
//! * **Zookeeper phase** ([`zkrule`]): each zookeeper keeps a set of `(target, counter)`
//!   hypotheses; each is run through the exact zookeeper rule against the world it saw at its
//!   turn (animals where the animal phase left them, caged if an earlier zookeeper caught
//!   them, stale viability) and only hypotheses that reproduce the observed move survive.
//!   From the first tick on the rule is deterministic given the observations, so the set stays
//!   a single exact hypothesis; it only widens after gaps, a late start or an inconsistency.
//! * **Spawning**: eaten pellets get a posterior over their respawn tick ([`respawn`]);
//!   power-up, obstacle and zookeeper countdowns are forward-filtered ([`dist`]), with the
//!   chance that a power-up spawn search fails estimated from the current map.
//! * The engine RNG is unknowable: [`Tracker::root`] gets a fresh one seeded from the
//!   observation, [`Tracker::sample_root`] one seeded from its argument.
//!
//! * **Missing states**: a single missing state (tick `T` then `T + 2`) is bridged by
//!   simulating the two ticks with the engine for every combination of the animals' possible
//!   actions (plus pellets that may have respawned in between and other command orders) and
//!   replaying the per-tick inference through the first simulated intermediate state that
//!   explains the observation; longer gaps widen the hypothesis sets, which then re-converge.
//! * **Late start** (first observation after tick 1): everything hidden starts wide and
//!   re-converges (zookeeper targets/counters through their moves, streaks with the next
//!   pellet); the cumulative counters `ticks_on_spawn` and `power_ups_used` stay estimates.
//!
//! [`Tracker::update`] never panics (a panic inside is caught and the tracker restarts from
//! the observation); unexpected states trigger a lenient resync.
//!
//! # What cannot be known
//!
//! The engine RNG (so respawn ticks, spawn timers and spawn positions are only distributions),
//! an opponent's direction after a blocked move, opponents' backlogs of late commands, whether
//! our own command was applied late while we keep sending the same one, and how a cloaked
//! animal was caught when both capture phases fit (only one counts a tick in the cage).
//! `diagnostics()` lists what is currently uncertain.

pub mod dist;
pub mod drivers;
pub mod eval;
mod infer;
pub mod replica;
pub mod respawn;
pub mod zkrule;

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

use dist::{IntervalDist, SplitMix, TimerBelief};
use replica::StreakParams;
use respawn::Eaten;
use serde_json::{json, Value};
use zkrule::ZkState;
use zooscape::engine::dotnet_random::DotNetRandom;
use zooscape::engine::game::{Command, Game};
use zooscape::engine::settings::Settings;
use zsbots::bot::BotContext;
use zsbots::obs::Observation;

/// Prior probability that one of our commands reaches the engine after the tick it was meant
/// for (it is then applied a tick late and a one-command backlog forms).
pub const DEFAULT_P_LATE: f64 = 0.02;
/// Prior probability that a command never reaches the engine's queue.
pub const P_LOST: f64 = 0.001;
/// Draws a real-engine power-up spawn search makes before its 10 ms timeout (median measured
/// with the oracle; also the simulator's default cap).
pub const SEARCH_DRAWS: f64 = 240.0;

/// One streak hypothesis (`ScoreStreak.Multiplier`, `ScoreStreak.MissedPellets`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Streak {
    pub mult: f64,
    pub missed: i32,
    pub w: f64,
}

/// What the tracker believes about one animal beyond what is observed.
#[derive(Clone, Debug)]
pub(crate) struct AnimalBelief {
    pub streak: Vec<Streak>,
    pub ticks_on_spawn: i32,
    pub tos_exact: bool,
    pub power_ups_used: i32,
    pub puu_exact: bool,
    /// `CurrentDirection`.
    pub dir: u8,
    /// Other animals: the command the engine repeats for them (`None` after a capture or
    /// before their first command). Our own animal uses [`Inner::own`] instead.
    pub last_action: Option<u8>,
    pub last_seq: u64,
    pub first_cmd_seq: Option<u64>,
}

/// One hypothesis about our own command queue (`AnimalQueue`).
#[derive(Clone, Debug)]
pub(crate) struct OwnHyp {
    /// Pending commands (action, stamp), front first.
    pub queue: Vec<(u8, u64)>,
    pub last: Option<(u8, u64)>,
    pub w: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct ZkBelief {
    pub hyps: Vec<(ZkState, f64)>,
    /// `CurrentDirection` (the last move; exact from the observed displacement).
    pub dir: u8,
    /// Tick the zookeeper appeared in (`-1` if it was already there when tracking started).
    pub spawned: i32,
}

#[derive(Clone)]
pub(crate) struct Inner {
    /// The point estimate after the latest observation (its `rng` is a placeholder).
    pub base: Game,
    /// `reg[k]`: registration index of the `k`-th animal of an observation.
    pub reg: Vec<usize>,
    /// `inv[i]`: position in an observation of the animal with registration index `i`.
    pub inv: Vec<usize>,
    pub me: usize,
    pub animals: Vec<AnimalBelief>,
    pub own: Vec<OwnHyp>,
    pub zks: Vec<ZkBelief>,
    pub eaten: Vec<Eaten>,
    pub pu: TimerBelief,
    pub ob: TimerBelief,
    pub zt: TimerBelief,
    pub respawn_prior: IntervalDist,
    pub sp: StreakParams,
    /// The tracker saw the game from its first published state.
    pub exact_start: bool,
    /// Respawn-tick errors of entries that resolved (|median estimate - actual|), for
    /// diagnostics.
    pub respawn_err_sum: f64,
    pub respawn_err_n: u64,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Stats {
    pub updates: u64,
    pub gaps: u64,
    pub restarts: u64,
    pub late_starts: u64,
    pub resyncs: u64,
    /// Single missing states explained exactly by simulating through them.
    pub bridged: u64,
    pub zk_widened: u64,
    pub streak_widened: u64,
    pub own_resyncs: u64,
    pub stale: u64,
    pub panics: u64,
    pub init_errors: u64,
    pub multi_scenario: u64,
    pub total_us: f64,
    pub max_us: f64,
    pub last_us: f64,
    /// Work of the latest update: scenario combinations replayed, command orders replayed,
    /// scenarios that matched, zookeeper turns evaluated.
    pub last_work: [u64; 4],
    /// Latest regular update after we sent a command: prior and posterior probability that
    /// it ran on time from an empty queue.
    pub own_fresh: Option<(f64, f64)>,
    pub notes: Vec<String>,
}

impl Stats {
    pub(crate) fn note(&mut self, text: String) {
        if self.notes.len() < 16 {
            self.notes.push(text);
        }
    }
}

/// Online estimate of how often our commands arrive late: a posterior on a grid of rates,
/// fed by the ticks that reveal whether our latest command ran on time (we changed the
/// command and the observation shows which one ran). A run of `k` commands sent since our
/// queue was last known to be empty that ends on time has likelihood `(1 - p)^k`; one that
/// ends with a backlog `1 - (1 - p)^k`.
#[derive(Clone, Debug)]
struct LateRate {
    p: Vec<f64>,
    log_post: Vec<f64>,
    /// `set_p_late(p, false)`.
    fixed: Option<f64>,
    /// Commands sent since the queue was last known to be empty.
    run: u32,
    /// A backlog is known to exist.
    backlog: bool,
    /// For diagnostics: runs that ended late, commands seen on time.
    late_runs: u64,
    on_time: u64,
}

/// Weight of the configured late probability, in commands.
const LATE_PRIOR_COMMANDS: f64 = 50.0;

impl LateRate {
    fn new(p0: f64) -> LateRate {
        // Log-spaced rates from 1e-4 to 0.5; prior Beta(50 p0, 50 (1 - p0)) (times the grid
        // spacing, which is proportional to p).
        let n = 64;
        let p: Vec<f64> = (0..n).map(|k| 1e-4 * (0.5f64 / 1e-4).powf(k as f64 / (n - 1) as f64)).collect();
        let (a, b) = (LATE_PRIOR_COMMANDS * p0, LATE_PRIOR_COMMANDS * (1.0 - p0));
        let log_post = p.iter().map(|&x| a * x.ln() + (b - 1.0) * (1.0 - x).ln()).collect();
        LateRate { p, log_post, fixed: None, run: 0, backlog: false, late_runs: 0, on_time: 0 }
    }

    /// Posterior mean.
    fn p(&self) -> f64 {
        if let Some(p) = self.fixed {
            return p;
        }
        let max = self.log_post.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (mut num, mut den) = (0.0, 0.0);
        for (&x, &l) in self.p.iter().zip(&self.log_post) {
            let w = (l - max).exp();
            num += w * x;
            den += w;
        }
        if den > 0.0 && num.is_finite() {
            (num / den).clamp(1e-4, 0.5)
        } else {
            DEFAULT_P_LATE
        }
    }

    /// After a regular one-tick update. `fresh`: prior and posterior probability that the
    /// command we sent ran on time from an empty queue (`None` if we sent nothing);
    /// `backlog`: posterior mass of "our queue holds a backlog".
    fn observe(&mut self, fresh: Option<(f64, f64)>, backlog: f64) {
        if self.backlog {
            if backlog < 1e-3 {
                // Drained (we sent nothing) or cleared by a capture.
                self.backlog = false;
                self.run = 0;
            }
            return;
        }
        let Some((prior, post)) = fresh else {
            if backlog < 1e-3 {
                self.run = 0;
            }
            return;
        };
        self.run += 1;
        // Likelihood ratio of the observation: our fresh command ran vs. an older one did.
        let ratio = (post / prior.max(1e-12)) / ((1.0 - post).max(1e-12) / (1.0 - prior).max(1e-12));
        let k = self.run as f64;
        if ratio > 100.0 {
            for (l, &x) in self.log_post.iter_mut().zip(&self.p) {
                *l += k * (1.0 - x).ln();
            }
            self.on_time += self.run as u64;
            self.run = 0;
        } else if ratio < 0.01 {
            for (l, &x) in self.log_post.iter_mut().zip(&self.p) {
                *l += (1.0 - (1.0 - x).powf(k)).max(1e-300).ln();
            }
            self.late_runs += 1;
            self.run = 0;
            self.backlog = true;
        }
    }
}

/// See the crate documentation.
pub struct Tracker {
    settings: Settings,
    me_id: String,
    p_late: f64,
    late: LateRate,
    inner: Option<Inner>,
    stats: Stats,
}

impl Tracker {
    pub fn new(ctx: &BotContext) -> Tracker {
        Tracker {
            settings: ctx.settings.clone(),
            me_id: ctx.me.clone(),
            p_late: DEFAULT_P_LATE,
            late: LateRate::new(DEFAULT_P_LATE),
            inner: None,
            stats: Stats::default(),
        }
    }

    /// Prior probability that one of our commands is applied a tick late (default
    /// [`DEFAULT_P_LATE`]). The tracker refines it online from the ticks that reveal whether
    /// a command was on time ([`p_late`](Self::p_late)); `adaptive = false` keeps it fixed.
    pub fn set_p_late(&mut self, p: f64, adaptive: bool) {
        self.p_late = p.clamp(1e-6, 0.5);
        let mut rate = LateRate::new(self.p_late);
        rate.run = self.late.run;
        rate.backlog = self.late.backlog;
        if !adaptive {
            rate.fixed = Some(self.p_late);
        }
        self.late = rate;
    }

    /// The late-command probability currently used for our own queue.
    pub fn p_late(&self) -> f64 {
        self.late.p()
    }

    /// Feed the next published state. `my_last_action` is what this bot replied to the
    /// previous observation it received (`None` if it sent nothing, and for the first one).
    pub fn update(&mut self, obs: &Observation, my_last_action: Option<u8>) {
        let start = Instant::now();
        self.stats.notes.clear();
        self.stats.last_work = [0; 4];
        let outcome = catch_unwind(AssertUnwindSafe(|| self.update_inner(obs, my_last_action)));
        if outcome.is_err() {
            self.stats.panics += 1;
            self.inner = None;
            let retry = catch_unwind(AssertUnwindSafe(|| self.start(obs, my_last_action)));
            if retry.is_err() {
                self.inner = None;
            }
        }
        let us = start.elapsed().as_secs_f64() * 1e6;
        self.stats.last_us = us;
        self.stats.total_us += us;
        self.stats.max_us = self.stats.max_us.max(us);
    }

    fn update_inner(&mut self, obs: &Observation, a: Option<u8>) {
        self.stats.updates += 1;
        let Some(inner) = &mut self.inner else {
            self.start(obs, a);
            return;
        };
        if !infer::compatible(inner, obs) {
            self.stats.restarts += 1;
            self.stats.note("observation incompatible with the tracked game: restart".into());
            self.inner = None;
            self.start(obs, a);
            return;
        }
        let prev = inner.base.tick;
        if obs.tick <= prev {
            self.stats.stale += 1;
            return;
        }
        if obs.tick == prev + 1 {
            self.stats.own_fresh = None;
            infer::step(inner, obs, a, self.late.p(), &mut self.stats);
            let backlog = inner.own.iter().filter(|h| !h.queue.is_empty()).map(|h| h.w).sum::<f64>();
            self.late.observe(self.stats.own_fresh, backlog);
        } else {
            self.stats.gaps += 1;
            self.late.run = 0;
            self.late.backlog = false;
            if obs.tick == prev + 2 && infer::bridge(inner, obs, a, self.late.p(), &mut self.stats) {
                self.stats.bridged += 1;
            } else {
                infer::gap_step(inner, obs, a, &mut self.stats);
            }
        }
    }

    fn start(&mut self, obs: &Observation, a: Option<u8>) {
        self.late.run = 0;
        self.late.backlog = false;
        match infer::init(&self.settings, &self.me_id, obs, a, self.late.p(), &mut self.stats) {
            Ok(inner) => self.inner = Some(inner),
            Err(e) => {
                self.stats.init_errors += 1;
                self.stats.note(format!("cannot start tracking: {e}"));
                self.inner = None;
            }
        }
    }

    /// This bot's index in `Game::animals` (registration order: the cages ordered by x, then
    /// y). 0 before the first observation.
    pub fn me(&self) -> usize {
        self.inner.as_ref().map(|i| i.me).unwrap_or(0)
    }

    /// The tick of the latest observation (`-1` before the first one).
    pub fn tick(&self) -> i32 {
        self.inner.as_ref().map(|i| i.base.tick).unwrap_or(-1)
    }

    pub fn is_tracking(&self) -> bool {
        self.inner.is_some()
    }

    /// Number of `(multiplier, missed pellets)` hypotheses kept for animal `i` (1 = known).
    pub fn streak_hypotheses(&self, i: usize) -> usize {
        self.inner.as_ref().and_then(|inner| inner.animals.get(i)).map_or(0, |a| a.streak.len())
    }

    /// Whether animal `i`'s `(ticks_on_spawn, power_ups_used)` in the root are known exactly
    /// (both are cumulative counters some histories leave ambiguous; `false` = an estimate).
    pub fn counters_exact(&self, i: usize) -> (bool, bool) {
        match self.inner.as_ref().and_then(|inner| inner.animals.get(i)) {
            Some(a) => (a.tos_exact, a.puu_exact),
            None => (false, false),
        }
    }

    /// The point estimate of the engine state right after the latest observation, ready to
    /// step: enqueue our next action for [`me`](Self::me) (and predicted actions for the
    /// others), then `tick()`. A clone of a maintained game (the static map and the zookeeper
    /// first-step memo are shared), with a fresh RNG seeded from the observation.
    ///
    /// Panics if called before the first successful [`update`](Self::update) and the
    /// context's settings do not describe a startable game.
    pub fn root(&self) -> Game {
        match &self.inner {
            Some(inner) => {
                let mut g = inner.base.clone();
                g.rng = DotNetRandom::new(infer::observation_seed(&inner.base));
                g
            }
            None => Game::new(&self.settings, 1),
        }
    }

    /// A determinized sample of the hidden parts (zookeeper hypotheses, streaks, our queue,
    /// respawn ticks, spawn timers) with an RNG seeded from `seed`.
    pub fn sample_root(&self, seed: u64) -> Game {
        let Some(inner) = &self.inner else {
            return Game::new(&self.settings, (seed as i32) | 1);
        };
        let mut rng = SplitMix::new(seed ^ 0x7a6f_6f73_6361_7065);
        let mut g = inner.base.clone();
        let now = g.tick;
        for (z, belief) in g.zookeepers.iter_mut().zip(&inner.zks) {
            if belief.hyps.len() > 1 {
                let weights: Vec<f64> = belief.hyps.iter().map(|h| h.1).collect();
                let h = belief.hyps[rng.weighted(&weights)].0;
                z.target = h.target;
                z.ticks_since_target = h.counter;
            }
        }
        for (a, belief) in g.animals.iter_mut().zip(&inner.animals) {
            if belief.streak.len() > 1 {
                let weights: Vec<f64> = belief.streak.iter().map(|s| s.w).collect();
                let s = belief.streak[rng.weighted(&weights)];
                a.streak_mult = s.mult;
                a.streak_missed = s.missed;
            }
        }
        if inner.own.len() > 1 {
            let weights: Vec<f64> = inner.own.iter().map(|h| h.w).collect();
            let h = &inner.own[rng.weighted(&weights)];
            infer::set_own_queue(&mut g.animals[inner.me], h);
        }
        let mut respawn: Vec<(i32, u32)> = Vec::with_capacity(inner.eaten.len());
        for e in &inner.eaten {
            if g.cells[e.cell as usize] == zooscape::engine::game::cell::PELLET {
                continue;
            }
            if let Some(tick) = e.sample(now, &mut rng) {
                respawn.push((tick, e.cell));
            }
        }
        infer::set_respawn(&mut g, respawn);
        g.ticks_until_powerup = inner.pu.sample(&mut rng);
        g.ticks_until_obstacle = inner.ob.sample(&mut rng);
        g.ticks_until_zookeeper = inner.zt.sample(&mut rng);
        g.rng = DotNetRandom::new(rng.next_u64() as i32);
        g
    }

    /// Hypothesis counts, confidences and what is currently uncertain.
    pub fn diagnostics(&self) -> Value {
        let s = &self.stats;
        let mut out = json!({
            "tracking": self.inner.is_some(),
            "updates": s.updates,
            "gaps": s.gaps,
            "restarts": s.restarts,
            "late_starts": s.late_starts,
            "resyncs": s.resyncs,
            "bridged_gaps": s.bridged,
            "zk_widened": s.zk_widened,
            "streak_widened": s.streak_widened,
            "own_resyncs": s.own_resyncs,
            "stale_observations": s.stale,
            "panics": s.panics,
            "init_errors": s.init_errors,
            "multi_scenario_ticks": s.multi_scenario,
            "p_late": {"configured": self.p_late, "estimate": self.late.p(), "fixed": self.late.fixed.is_some(),
                       "late_runs_seen": self.late.late_runs, "on_time_seen": self.late.on_time},
            "update_us_last": s.last_us,
            "update_us_mean": if s.updates > 0 { s.total_us / s.updates as f64 } else { 0.0 },
            "update_us_max": s.max_us,
            "last_update_work": {"combos": s.last_work[0], "orders": s.last_work[1],
                                  "matching": s.last_work[2], "zookeeper_turns": s.last_work[3]},
            "notes": s.notes,
        });
        let Some(inner) = &self.inner else {
            return out;
        };
        let now = inner.base.tick;
        let mut uncertain: Vec<String> = Vec::new();
        let zks: Vec<Value> = inner
            .zks
            .iter()
            .enumerate()
            .map(|(j, z)| {
                if z.hyps.len() > 1 {
                    uncertain.push(format!("zookeeper {j}: {} hypotheses", z.hyps.len()));
                }
                let mut top = z.hyps.clone();
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                json!({
                    "spawned_tick": z.spawned,
                    "hypotheses": z.hyps.len(),
                    "top": top.iter().take(4).map(|(h, w)| json!([h.target, h.counter, w])).collect::<Vec<_>>(),
                })
            })
            .collect();
        let animals: Vec<Value> = inner
            .animals
            .iter()
            .enumerate()
            .map(|(i, a)| {
                if a.streak.len() > 1 {
                    uncertain.push(format!("animal {i}: {} streak hypotheses", a.streak.len()));
                }
                if !a.tos_exact {
                    uncertain.push(format!("animal {i}: ticks_on_spawn estimated"));
                }
                json!({
                    "streak_hypotheses": a.streak.len(),
                    "streak": a.streak.iter().map(|s| json!([s.mult, s.missed, s.w])).collect::<Vec<_>>(),
                    "ticks_on_spawn_exact": a.tos_exact,
                    "power_ups_used_exact": a.puu_exact,
                    "dir": a.dir,
                    "last_action": a.last_action,
                })
            })
            .collect();
        if inner.own.len() > 1 {
            uncertain.push(format!("own queue: {} hypotheses", inner.own.len()));
        }
        let own: Vec<Value> = inner
            .own
            .iter()
            .map(|h| {
                json!({
                    "queue": h.queue.iter().map(|c| c.0).collect::<Vec<u8>>(),
                    "last": h.last.map(|c| c.0),
                    "weight": h.w,
                })
            })
            .collect();
        let alive: Vec<f64> = inner.eaten.iter().map(|e| e.alive(now)).collect();
        let timer = |t: &TimerBelief| {
            let (lo, hi) = t.support(1e-4);
            json!({"median": t.median(), "mean": t.mean(), "support": [lo, hi],
                   "p_attempt_next_tick": t.attempt_prob()})
        };
        let extra = json!({
            "tick": now,
            "me": inner.me,
            "exact_start": inner.exact_start,
            "zookeepers": zks,
            "animals": animals,
            "own_queue": own,
            "respawn": {
                "tracked": inner.eaten.len(),
                "in_root": inner.base.respawn.len(),
                "mean_alive": if alive.is_empty() { 1.0 } else { alive.iter().sum::<f64>() / alive.len() as f64 },
                "resolved": inner.respawn_err_n,
                "resolved_mae": if inner.respawn_err_n > 0 { inner.respawn_err_sum / inner.respawn_err_n as f64 } else { 0.0 },
            },
            "timers": {
                "powerup": timer(&inner.pu),
                "obstacle": timer(&inner.ob),
                "zookeeper": timer(&inner.zt),
            },
            "uncertain": uncertain,
        });
        if let (Some(o), Value::Object(e)) = (out.as_object_mut(), extra) {
            o.extend(e);
        }
        out
    }
}

/// A command with the given action and stamp.
pub(crate) fn command(action: u8, seq: u64) -> Command {
    Command { action, seq }
}
