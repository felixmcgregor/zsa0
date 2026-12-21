//! The tracker evaluation behind `zs-tracker-eval`: games on the exact simulator with the
//! [`crate::drivers`] bots, one [`Tracker`] per animal fed exactly what that animal's bot would
//! receive, and after every tick a field-by-field comparison of `tracker.root()` with the true
//! engine state, plus a prediction test (true future commands replayed from the tracker's root
//! and, as the reference, from the true state with a different RNG seed).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::dist::SplitMix;
use crate::drivers::{Driver, DriverKind};
use crate::Tracker;
use serde_json::{json, Value};
use zooscape::engine::dotnet_random::DotNetRandom;
use zooscape::engine::game::{events, Game};
use zooscape::engine::settings::Settings;
use zsbots::bot::{Bot, BotContext};
use zsbots::obs::{animal_guid, Observation};

/// CPU time of the calling thread in microseconds (Linux; NaN elsewhere). Update timings are
/// reported both as wall-clock and as thread CPU time, because on a shared, oversubscribed
/// machine wall-clock spikes mostly measure preemption.
#[cfg(target_os = "linux")]
pub fn thread_cpu_us() -> f64 {
    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }
    extern "C" {
        fn clock_gettime(clock: i32, tp: *mut Timespec) -> i32;
    }
    const CLOCK_THREAD_CPUTIME_ID: i32 = 3;
    let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid, writable `struct timespec` (two 64-bit fields on 64-bit Linux).
    let rc = unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    if rc != 0 {
        return f64::NAN;
    }
    ts.tv_sec as f64 * 1e6 + ts.tv_nsec as f64 / 1e3
}

#[cfg(not(target_os = "linux"))]
pub fn thread_cpu_us() -> f64 {
    f64::NAN
}

#[derive(Clone, Debug)]
pub struct EvalConfig {
    pub games: usize,
    pub seed: u64,
    pub threads: usize,
    pub settings: Settings,
    /// Probability that a bot's command reaches the engine after the tick it was meant for.
    pub late_prob: f64,
    /// A fixed late probability for the trackers (default: the adaptive estimate starting
    /// from [`crate::DEFAULT_P_LATE`]; the trackers are not told `late_prob`).
    pub tracker_p_late: Option<f64>,
    /// Probability that a perspective does not receive a published state (tick gap).
    pub gap_prob: f64,
    pub horizons: Vec<i32>,
    /// Prediction test start ticks: every `pred_every`-th tick.
    pub pred_every: i32,
    /// Zookeeper fields are also scored excluding this many ticks after a zookeeper spawned or
    /// its true target changed.
    pub warmup: i32,
    pub max_examples: usize,
    /// If > 1: every perspective's tracker receives its first observation at a random tick in
    /// `1..=late_start` (late start: hidden state unknown at first).
    pub late_start: i32,
}

impl EvalConfig {
    pub fn new(settings: Settings) -> EvalConfig {
        EvalConfig {
            games: 10,
            seed: 1,
            threads: 1,
            settings,
            late_prob: 0.0,
            tracker_p_late: None,
            gap_prob: 0.0,
            horizons: vec![1, 5, 10, 20, 40],
            pred_every: 10,
            warmup: 5,
            max_examples: 60,
            late_start: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Rate {
    pub n: u64,
    pub ok: u64,
}

impl Rate {
    pub fn add(&mut self, ok: bool) {
        self.n += 1;
        self.ok += ok as u64;
    }

    fn merge(&mut self, o: &Rate) {
        self.n += o.n;
        self.ok += o.ok;
    }

    pub fn rate(&self) -> f64 {
        if self.n == 0 {
            f64::NAN
        } else {
            self.ok as f64 / self.n as f64
        }
    }

    fn json(&self) -> Value {
        json!({"n": self.n, "ok": self.ok, "rate": if self.n == 0 { Value::Null } else { json!(self.rate()) }})
    }
}

#[derive(Clone, Debug, Default)]
pub struct PredStats {
    /// Zookeepers that already existed when the prediction started.
    pub zk_pos_existing: Rate,
    pub zk_pos: Rate,
    pub zk_all: Rate,
    pub animal_pos: Rate,
    pub score: Rate,
    pub captured: Rate,
    /// The tracker's own animal only (its commands are known exactly; opponents' backlogs of
    /// late commands are not).
    pub own_pos: Rate,
    pub own_score: Rate,
}

impl PredStats {
    fn merge(&mut self, o: &PredStats) {
        self.zk_pos_existing.merge(&o.zk_pos_existing);
        self.zk_pos.merge(&o.zk_pos);
        self.zk_all.merge(&o.zk_all);
        self.animal_pos.merge(&o.animal_pos);
        self.score.merge(&o.score);
        self.captured.merge(&o.captured);
        self.own_pos.merge(&o.own_pos);
        self.own_score.merge(&o.own_score);
    }

    fn json(&self) -> Value {
        json!({
            "zookeeper_pos_existing": self.zk_pos_existing.json(),
            "zookeeper_pos": self.zk_pos.json(),
            "all_zookeepers": self.zk_all.json(),
            "animal_pos": self.animal_pos.json(),
            "score": self.score.json(),
            "captured": self.captured.json(),
            "own_pos": self.own_pos.json(),
            "own_score": self.own_score.json(),
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub games: u64,
    pub ticks: u64,
    pub observations: u64,
    pub observables: Rate,
    pub animal_dir: Rate,
    pub own_dir: Rate,
    pub other_dir: Rate,
    pub streak_mult: Rate,
    pub streak_missed: Rate,
    pub ticks_on_spawn: Rate,
    /// Mismatches of `ticks_on_spawn` / `power_ups_used` while the tracker said it was sure
    /// (see `Tracker::counters_exact`), and all mismatches.
    pub counter_wrong_flagged_exact: [u64; 2],
    pub counter_wrong: [u64; 2],
    /// Streak mismatches while the tracker kept a single hypothesis, and all.
    pub streak_wrong_single: u64,
    pub streak_wrong: u64,
    pub power_ups_used: Rate,
    pub first_cmd: Rate,
    pub own_queue: Rate,
    pub own_last: Rate,
    pub zk_dir: Rate,
    pub zk_target: Rate,
    pub zk_counter: Rate,
    pub zk_dir_warm: Rate,
    pub zk_target_warm: Rate,
    pub zk_counter_warm: Rate,
    pub respawn_true: u64,
    pub respawn_root: u64,
    pub respawn_matched: u64,
    pub respawn_abs_err: f64,
    pub timer_pu: (f64, u64),
    pub timer_ob: (f64, u64),
    pub timer_zk: (f64, u64),
    pub pred_tracker: Vec<PredStats>,
    /// Tracker root with the true respawn schedule and spawn timers (isolates everything else).
    pub pred_fixed: Vec<PredStats>,
    pub pred_ref: Vec<PredStats>,
    /// Wall-clock and thread-CPU microseconds of every `update()` except each tracker's first.
    pub update_us: Vec<f32>,
    pub update_cpu_us: Vec<f32>,
    /// The same for each tracker's first update (builds the static map data).
    pub init_us: Vec<f32>,
    pub init_cpu_us: Vec<f32>,
    pub root_us_sum: f64,
    pub root_n: u64,
    pub diag: [u64; 11],
    /// Each tracker's late-command probability estimate at the end of its game.
    pub p_late_end: Vec<f32>,
    pub events: Vec<u64>,
    pub examples: Vec<Value>,
    pub example_counts: std::collections::HashMap<String, usize>,
    /// The slowest updates: (microseconds, seed, tick, perspective, work counters).
    pub slowest: Vec<(f32, u64, i32, usize, Value)>,
}

const DIAG_KEYS: [&str; 11] = [
    "resyncs",
    "bridged_gaps",
    "zk_widened",
    "multi_scenario_ticks",
    "gaps",
    "restarts",
    "late_starts",
    "panics",
    "streak_widened",
    "own_resyncs",
    "init_errors",
];

impl Metrics {
    /// A summed tracker diagnostic by name (`resyncs`, `bridged_gaps`, `zk_widened`, `gaps`,
    /// `panics`, ...), see `Tracker::diagnostics`.
    pub fn diag_value(&self, key: &str) -> u64 {
        DIAG_KEYS.iter().position(|k| *k == key).map_or(0, |i| self.diag[i])
    }

    fn new(horizons: usize) -> Metrics {
        Metrics {
            pred_tracker: vec![PredStats::default(); horizons],
            pred_fixed: vec![PredStats::default(); horizons],
            pred_ref: vec![PredStats::default(); horizons],
            events: vec![0; events::NAMES.len()],
            ..Metrics::default()
        }
    }

    fn merge(&mut self, o: Metrics, max_examples: usize) {
        self.p_late_end.extend_from_slice(&o.p_late_end);
        for k in 0..2 {
            self.counter_wrong_flagged_exact[k] += o.counter_wrong_flagged_exact[k];
            self.counter_wrong[k] += o.counter_wrong[k];
        }
        self.streak_wrong_single += o.streak_wrong_single;
        self.streak_wrong += o.streak_wrong;
        self.games += o.games;
        self.ticks += o.ticks;
        self.observations += o.observations;
        for (a, b) in [
            (&mut self.observables, &o.observables),
            (&mut self.animal_dir, &o.animal_dir),
            (&mut self.own_dir, &o.own_dir),
            (&mut self.other_dir, &o.other_dir),
            (&mut self.streak_mult, &o.streak_mult),
            (&mut self.streak_missed, &o.streak_missed),
            (&mut self.ticks_on_spawn, &o.ticks_on_spawn),
            (&mut self.power_ups_used, &o.power_ups_used),
            (&mut self.first_cmd, &o.first_cmd),
            (&mut self.own_queue, &o.own_queue),
            (&mut self.own_last, &o.own_last),
            (&mut self.zk_dir, &o.zk_dir),
            (&mut self.zk_target, &o.zk_target),
            (&mut self.zk_counter, &o.zk_counter),
            (&mut self.zk_dir_warm, &o.zk_dir_warm),
            (&mut self.zk_target_warm, &o.zk_target_warm),
            (&mut self.zk_counter_warm, &o.zk_counter_warm),
        ] {
            a.merge(b);
        }
        self.respawn_true += o.respawn_true;
        self.respawn_root += o.respawn_root;
        self.respawn_matched += o.respawn_matched;
        self.respawn_abs_err += o.respawn_abs_err;
        for (a, b) in [
            (&mut self.timer_pu, o.timer_pu),
            (&mut self.timer_ob, o.timer_ob),
            (&mut self.timer_zk, o.timer_zk),
        ] {
            a.0 += b.0;
            a.1 += b.1;
        }
        for (a, b) in self.pred_tracker.iter_mut().zip(&o.pred_tracker) {
            a.merge(b);
        }
        for (a, b) in self.pred_fixed.iter_mut().zip(&o.pred_fixed) {
            a.merge(b);
        }
        for (a, b) in self.pred_ref.iter_mut().zip(&o.pred_ref) {
            a.merge(b);
        }
        self.update_us.extend(o.update_us);
        self.update_cpu_us.extend(o.update_cpu_us);
        self.init_us.extend(o.init_us);
        self.init_cpu_us.extend(o.init_cpu_us);
        self.root_us_sum += o.root_us_sum;
        self.root_n += o.root_n;
        for (a, b) in self.diag.iter_mut().zip(o.diag) {
            *a += b;
        }
        for (a, b) in self.events.iter_mut().zip(o.events) {
            *a += b;
        }
        for e in o.examples {
            let field = e.get("field").cloned();
            let same = self.examples.iter().filter(|x| x.get("field") == field.as_ref()).count();
            if self.examples.len() < max_examples && same < 6 {
                self.examples.push(e);
            }
        }
        for (k, v) in o.example_counts {
            *self.example_counts.entry(k).or_insert(0) += v;
        }
        self.slowest.extend(o.slowest);
        self.slowest.sort_by(|a, b| b.0.total_cmp(&a.0));
        self.slowest.truncate(12);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SimKind {
    /// `tracker.root()` of a perspective.
    Root(usize),
    /// The same with the true respawn schedule and timers.
    Fixed(usize),
    Reference,
}

struct Replay {
    start: i32,
    zookeepers: usize,
    sims: Vec<(SimKind, Game)>,
}

/// Keeps a few examples of every kind of mismatch.
fn example(m: &mut Metrics, cfg: &EvalConfig, value: Value) {
    let field = value.get("field").and_then(Value::as_str).unwrap_or("?").to_string();
    let count = m.example_counts.entry(field).or_insert(0);
    *count += 1;
    if *count <= 8 && m.examples.len() < cfg.max_examples {
        m.examples.push(value);
    }
}

/// Tracks when each true zookeeper spawned and last changed its target.
#[derive(Clone, Copy)]
struct ZkMeta {
    spawned: i32,
    changed: i32,
    target: Option<usize>,
}

#[allow(clippy::too_many_arguments)]
fn compare(
    root: &Game,
    truth: &Game,
    p: usize,
    seed: u64,
    meta: &[ZkMeta],
    cfg: &EvalConfig,
    exact: &[(bool, bool, usize)],
    m: &mut Metrics,
) {
    let t = truth.tick;
    let n = truth.animals.len();
    for i in 0..n {
        let (r, x) = (&root.animals[i], &truth.animals[i]);
        let observables = r.x == x.x
            && r.y == x.y
            && r.score == x.score
            && r.captured == x.captured
            && r.distance == x.distance
            && r.viable == x.viable
            && r.held == x.held
            && r.active == x.active;
        m.observables.add(observables);
        let dir_ok = r.dir == x.dir;
        m.animal_dir.add(dir_ok);
        if i == p {
            m.own_dir.add(dir_ok);
        } else {
            m.other_dir.add(dir_ok);
        }
        let mult_ok = r.streak_mult.to_bits() == x.streak_mult.to_bits();
        let missed_ok = r.streak_missed == x.streak_missed;
        m.streak_mult.add(mult_ok);
        m.streak_missed.add(missed_ok);
        m.ticks_on_spawn.add(r.ticks_on_spawn == x.ticks_on_spawn);
        m.power_ups_used.add(r.power_ups_used == x.power_ups_used);
        m.first_cmd.add(r.first_cmd_seq.is_some() == x.first_cmd_seq.is_some());
        if !mult_ok || !missed_ok {
            example(m, cfg, json!({"seed": seed, "tick": t, "perspective": p, "animal": i, "field": "streak",
                "true": [x.streak_mult, x.streak_missed], "root": [r.streak_mult, r.streak_missed]}));
        }
        if !dir_ok {
            let field = if i == p { "own_dir" } else { "other_dir" };
            example(m, cfg, json!({"seed": seed, "tick": t, "perspective": p, "animal": i, "field": field,
                "true": x.dir, "root": r.dir, "pos": [x.x, x.y], "spawn": [x.spawn_x, x.spawn_y],
                "true_last": x.last_cmd.map(|c| c.action), "root_last": r.last_cmd.map(|c| c.action)}));
        }
        let flags = exact.get(i).copied().unwrap_or((false, false, 0));
        if !mult_ok || !missed_ok {
            m.streak_wrong += 1;
            m.streak_wrong_single += (flags.2 == 1) as u64;
        }
        if r.ticks_on_spawn != x.ticks_on_spawn {
            m.counter_wrong[0] += 1;
            m.counter_wrong_flagged_exact[0] += flags.0 as u64;
        }
        if r.power_ups_used != x.power_ups_used {
            m.counter_wrong[1] += 1;
            m.counter_wrong_flagged_exact[1] += flags.1 as u64;
        }
        if r.ticks_on_spawn != x.ticks_on_spawn {
            example(m, cfg, json!({"seed": seed, "tick": t, "perspective": p, "animal": i, "field": "ticks_on_spawn",
                "true": x.ticks_on_spawn, "root": r.ticks_on_spawn}));
        }
        if r.power_ups_used != x.power_ups_used {
            example(m, cfg, json!({"seed": seed, "tick": t, "perspective": p, "animal": i, "field": "power_ups_used",
                "true": x.power_ups_used, "root": r.power_ups_used}));
        }
    }
    let (r, x) = (&root.animals[p], &truth.animals[p]);
    let queue_ok = r.queue.iter().map(|c| c.action).eq(x.queue.iter().map(|c| c.action));
    let last_ok = r.last_cmd.map(|c| c.action) == x.last_cmd.map(|c| c.action);
    m.own_queue.add(queue_ok);
    m.own_last.add(last_ok);
    if !queue_ok || !last_ok {
        example(m, cfg, json!({"seed": seed, "tick": t, "perspective": p, "field": "own_queue",
            "true": [x.queue.iter().map(|c| c.action).collect::<Vec<_>>(), x.last_cmd.map(|c| c.action)],
            "root": [r.queue.iter().map(|c| c.action).collect::<Vec<_>>(), r.last_cmd.map(|c| c.action)]}));
    }
    for (j, z) in truth.zookeepers.iter().enumerate() {
        let Some(rz) = root.zookeepers.get(j) else {
            m.zk_dir.add(false);
            m.zk_target.add(false);
            m.zk_counter.add(false);
            continue;
        };
        let warm = meta.get(j).map_or(true, |mm| t - mm.spawned >= cfg.warmup && t - mm.changed >= cfg.warmup);
        let (d, tg, c) = (rz.dir == z.dir, rz.target == z.target, rz.ticks_since_target == z.ticks_since_target);
        m.zk_dir.add(d);
        m.zk_target.add(tg);
        m.zk_counter.add(c);
        if warm {
            m.zk_dir_warm.add(d);
            m.zk_target_warm.add(tg);
            m.zk_counter_warm.add(c);
        }
        if !tg || !c {
            example(m, cfg, json!({"seed": seed, "tick": t, "perspective": p, "zookeeper": j, "field": "zookeeper",
                "true": [z.target, z.ticks_since_target], "root": [rz.target, rz.ticks_since_target]}));
        }
    }
    m.respawn_true += truth.respawn.len() as u64;
    m.respawn_root += root.respawn.len() as u64;
    for e in &truth.respawn {
        if let Some(re) = root.respawn.iter().find(|q| q.cell == e.cell) {
            m.respawn_matched += 1;
            m.respawn_abs_err += (re.tick - e.tick).abs() as f64;
        }
    }
    m.timer_pu.0 += (root.ticks_until_powerup - truth.ticks_until_powerup).abs() as f64;
    m.timer_pu.1 += 1;
    m.timer_ob.0 += (root.ticks_until_obstacle - truth.ticks_until_obstacle).abs() as f64;
    m.timer_ob.1 += 1;
    if (truth.zookeepers.len() as i64) < truth.shared.settings.zookeepers.max as i64 {
        m.timer_zk.0 += (root.ticks_until_zookeeper - truth.ticks_until_zookeeper).abs() as f64;
        m.timer_zk.1 += 1;
    }
}

fn compare_pred(sim: &Game, truth: &Game, existing: usize, own: Option<usize>, s: &mut PredStats) {
    let k = sim.zookeepers.len().max(truth.zookeepers.len());
    let mut all = sim.zookeepers.len() == truth.zookeepers.len();
    for j in 0..k {
        let ok = match (sim.zookeepers.get(j), truth.zookeepers.get(j)) {
            (Some(a), Some(b)) => a.x == b.x && a.y == b.y,
            _ => false,
        };
        all &= ok;
        s.zk_pos.add(ok);
        if j < existing {
            s.zk_pos_existing.add(ok);
        }
    }
    s.zk_all.add(all);
    for (i, (a, b)) in sim.animals.iter().zip(&truth.animals).enumerate() {
        s.animal_pos.add(a.x == b.x && a.y == b.y);
        s.score.add(a.score == b.score);
        s.captured.add(a.captured == b.captured);
        if own == Some(i) {
            s.own_pos.add(a.x == b.x && a.y == b.y);
            s.own_score.add(a.score == b.score);
        }
    }
}

/// One evaluation game; returns its metrics.
pub fn play_game(cfg: &EvalConfig, index: usize, seed: u64) -> Metrics {
    let mut m = Metrics::new(cfg.horizons.len());
    let mut game = Game::new(&cfg.settings, (seed as i32) | 1);
    let n = game.animals.len();
    let ids: Vec<String> = (0..n).map(animal_guid).collect();
    let names: Vec<String> = (0..n).map(|i| format!("drv{i}")).collect();
    let mut rng = SplitMix::new(seed ^ 0x6576_616c_7365_6564);
    let mut bots: Vec<Driver> = (0..n)
        .map(|i| Driver::new(DriverKind::ALL[(i + index) % 4], seed.wrapping_mul(0x9e37).wrapping_add(i as u64)))
        .collect();
    let mut trackers: Vec<Tracker> = Vec::with_capacity(n);
    for (i, bot) in bots.iter_mut().enumerate() {
        let ctx = BotContext { me: ids[i].clone(), tick_ms: 200, settings: cfg.settings.clone() };
        bot.init(&ctx);
        let mut tracker = Tracker::new(&ctx);
        if let Some(p) = cfg.tracker_p_late {
            tracker.set_p_late(p, false);
        }
        trackers.push(tracker);
    }
    let budget = Duration::from_millis(150);
    let mut pending: Vec<Option<u8>> = vec![None; n];
    let mut late = vec![false; n];
    let mut last_reply: Vec<Option<u8>> = vec![None; n];
    let mut replays: Vec<Replay> = Vec::new();
    let max_h = cfg.horizons.iter().copied().max().unwrap_or(0);
    let mut meta: Vec<ZkMeta> = Vec::new();
    let trace: Option<(u64, usize, i32, i32)> = std::env::var("ZS_TRACE").ok().and_then(|v| {
        let f: Vec<&str> = v.split(':').collect();
        Some((f.first()?.parse().ok()?, f.get(1)?.parse().ok()?, f.get(2)?.parse().ok()?, f.get(3)?.parse().ok()?))
    });
    let mut late_prev = vec![false; n];
    let first_obs: Vec<i32> = (0..n)
        .map(|_| if cfg.late_start > 1 { 1 + rng.below(cfg.late_start as u64) as i32 } else { 1 })
        .collect();
    loop {
        let t = game.tick + 1;
        let mut order: Vec<usize> = (0..n).collect();
        for k in (1..n).rev() {
            order.swap(k, rng.below(k as u64 + 1) as usize);
        }
        let mut pre = Vec::new();
        let mut post = Vec::new();
        for &i in &order {
            if let Some(a) = pending[i] {
                if late[i] {
                    post.push((i, a));
                } else {
                    pre.push((i, a));
                }
            }
        }
        for &(i, a) in &pre {
            game.enqueue(i, a);
        }
        late_prev.clone_from(&late);
        let over = game.tick();
        for &(i, a) in &post {
            game.enqueue(i, a);
        }
        m.ticks += 1;
        for (k, (bit, _)) in events::NAMES.iter().enumerate() {
            if game.events & bit != 0 {
                m.events[k] += 1;
            }
        }
        // Prediction replays.
        for r in &mut replays {
            for (_, sim) in r.sims.iter_mut() {
                for &(i, a) in &pre {
                    sim.enqueue(i, a);
                }
                sim.tick();
                for &(i, a) in &post {
                    sim.enqueue(i, a);
                }
            }
            let h = t - r.start;
            if let Some(k) = cfg.horizons.iter().position(|&x| x == h) {
                for (kind, sim) in &r.sims {
                    let (stats, own) = match *kind {
                        SimKind::Root(p) => (&mut m.pred_tracker[k], Some(p)),
                        SimKind::Fixed(p) => (&mut m.pred_fixed[k], Some(p)),
                        SimKind::Reference => (&mut m.pred_ref[k], None),
                    };
                    compare_pred(sim, &game, r.zookeepers, own, stats);
                }
            }
        }
        replays.retain(|r| t - r.start < max_h);
        if over {
            break;
        }
        // True zookeeper bookkeeping (for the warm-up exclusions).
        for (j, z) in game.zookeepers.iter().enumerate() {
            if j >= meta.len() {
                meta.push(ZkMeta { spawned: t, changed: t, target: z.target });
            } else if meta[j].target != z.target {
                meta[j].target = z.target;
                meta[j].changed = t;
            }
        }
        let obs = Observation::from_game(&game, &ids, &names);
        let sample = cfg.pred_every > 0 && t % cfg.pred_every == 0;
        let mut sims: Vec<(SimKind, Game)> = Vec::new();
        for p in 0..n {
            let missed = t > 1 && cfg.gap_prob > 0.0 && rng.chance(cfg.gap_prob);
            if missed {
                pending[p] = None;
                continue;
            }
            if t < first_obs[p] {
                // Not tracking yet: the bot plays on.
                let reply = bots[p].act(&obs, budget);
                pending[p] = reply;
                last_reply[p] = reply;
                late[p] = cfg.late_prob > 0.0 && reply.is_some() && rng.chance(cfg.late_prob);
                continue;
            }
            m.observations += 1;
            let first = !trackers[p].is_tracking();
            let cpu0 = thread_cpu_us();
            let start = Instant::now();
            trackers[p].update(&obs, last_reply[p]);
            let us = (start.elapsed().as_secs_f64() * 1e6) as f32;
            let cpu = (thread_cpu_us() - cpu0) as f32;
            if first {
                m.init_us.push(us);
                m.init_cpu_us.push(cpu);
            } else {
                m.update_us.push(us);
                m.update_cpu_us.push(cpu);
            }
            if m.slowest.len() < 12 || us > m.slowest.last().map_or(0.0, |x| x.0) {
                let d = trackers[p].diagnostics();
                let work = json!({"work": d["last_update_work"], "notes": d["notes"],
                    "eaten": d["respawn"]["tracked"], "zookeepers": game.zookeepers.len()});
                m.slowest.push((us, seed, t, p, work));
                m.slowest.sort_by(|a, b| b.0.total_cmp(&a.0));
                m.slowest.truncate(12);
            }
            let start = Instant::now();
            let root = trackers[p].root();
            m.root_us_sum += start.elapsed().as_secs_f64() * 1e6;
            m.root_n += 1;
            let exact: Vec<(bool, bool, usize)> = (0..n)
                .map(|i| {
                    let (tos, puu) = trackers[p].counters_exact(i);
                    (tos, puu, trackers[p].streak_hypotheses(i))
                })
                .collect();
            compare(&root, &game, p, seed, &meta, cfg, &exact, &mut m);
            if let Some((ts, tp, from, to)) = trace {
                if ts == seed && tp == p && (from..=to).contains(&t) {
                    for (i, (x, r)) in game.animals.iter().zip(&root.animals).enumerate() {
                        eprintln!(
                            "TRACE   animal {i}: true pos ({},{}) cap {} viable {} active {:?} tos {} dir {} | root tos {} dir {}",
                            x.x, x.y, x.captured, x.viable, x.active.map(|a| (a.kind, a.ticks_remaining)), x.ticks_on_spawn, x.dir,
                            r.ticks_on_spawn, r.dir
                        );
                    }
                    for (j, z) in game.zookeepers.iter().enumerate() {
                        eprintln!("TRACE   zookeeper {j}: ({},{}) target {:?} counter {}", z.x, z.y, z.target, z.ticks_since_target);
                    }
                    let x = &game.animals[p];
                    let d = trackers[p].diagnostics();
                    eprintln!(
                        "TRACE seed {seed} p {p} t {t}: sent {:?} late {} | true pos ({},{}) queue {:?} last {:?} | tracker own {} | notes {}",
                        last_reply[p], late_prev[p], x.x, x.y,
                        x.queue.iter().map(|c| c.action).collect::<Vec<_>>(),
                        x.last_cmd.map(|c| c.action),
                        d["own_queue"], d["notes"]
                    );
                }
            }
            if sample {
                let mut fixed = root.clone();
                fixed.respawn = game.respawn.clone();
                fixed.ticks_until_powerup = game.ticks_until_powerup;
                fixed.ticks_until_obstacle = game.ticks_until_obstacle;
                fixed.ticks_until_zookeeper = game.ticks_until_zookeeper;
                sims.push((SimKind::Root(p), root));
                sims.push((SimKind::Fixed(p), fixed));
            }
            let reply = bots[p].act(&obs, budget);
            pending[p] = reply;
            last_reply[p] = reply;
            late[p] = cfg.late_prob > 0.0 && reply.is_some() && rng.chance(cfg.late_prob);
        }
        if sample && max_h > 0 {
            let mut reference = game.clone();
            reference.rng = DotNetRandom::new((seed as i32) ^ t.wrapping_mul(7919) ^ 0x2545_f491);
            sims.push((SimKind::Reference, reference));
            replays.push(Replay { start: t, zookeepers: game.zookeepers.len(), sims });
        }
    }
    m.games = 1;
    for tracker in &trackers {
        let d = tracker.diagnostics();
        for (k, key) in DIAG_KEYS.iter().enumerate() {
            m.diag[k] += d.get(*key).and_then(Value::as_u64).unwrap_or(0);
        }
        m.p_late_end.push(tracker.p_late() as f32);
    }
    m
}

/// Runs `cfg.games` games on `cfg.threads` threads and returns the report.
pub fn run(cfg: &EvalConfig) -> Value {
    let started = Instant::now();
    let next = AtomicUsize::new(0);
    let total = Mutex::new(Metrics::new(cfg.horizons.len()));
    std::thread::scope(|scope| {
        for _ in 0..cfg.threads.max(1) {
            scope.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= cfg.games {
                    break;
                }
                let seed = cfg.seed.wrapping_add(k as u64 * 1_000_003);
                let m = play_game(cfg, k, seed);
                total.lock().expect("metrics lock").merge(m, cfg.max_examples);
            });
        }
    });
    let mut m = total.into_inner().expect("metrics lock");
    report(cfg, &mut m, started.elapsed().as_secs_f64())
}

fn distribution(values: &mut [f32]) -> Value {
    values.sort_by(|a, b| a.total_cmp(b));
    if values.is_empty() {
        return json!({"n": 0});
    }
    let pct = |q: f64| values[((values.len() - 1) as f64 * q).round() as usize] as f64;
    let mean = values.iter().map(|&x| x as f64).sum::<f64>() / values.len() as f64;
    json!({"n": values.len(), "mean": mean, "min": pct(0.0), "p10": pct(0.1), "p50": pct(0.5), "p90": pct(0.9),
           "p99": pct(0.99), "p999": pct(0.999), "max": pct(1.0)})
}

fn report(cfg: &EvalConfig, m: &mut Metrics, seconds: f64) -> Value {
    let mae = |x: (f64, u64)| if x.1 == 0 { Value::Null } else { json!(x.0 / x.1 as f64) };
    let horizons: Vec<Value> = cfg
        .horizons
        .iter()
        .enumerate()
        .map(|(k, &h)| json!({"h": h, "tracker": m.pred_tracker[k].json(),
            "tracker_with_true_timers_and_respawns": m.pred_fixed[k].json(),
            "reference": m.pred_ref[k].json()}))
        .collect();
    let events: Value = events::NAMES
        .iter()
        .zip(&m.events)
        .map(|((_, name), &count)| (name.to_string(), json!(count)))
        .collect::<serde_json::Map<String, Value>>()
        .into();
    let diag: Value = DIAG_KEYS
        .iter()
        .zip(m.diag)
        .map(|(k, v)| (k.to_string(), json!(v)))
        .collect::<serde_json::Map<String, Value>>()
        .into();
    json!({
        "config": {
            "games": cfg.games, "seed": cfg.seed, "threads": cfg.threads,
            "late_prob": cfg.late_prob, "tracker_p_late": cfg.tracker_p_late, "gap_prob": cfg.gap_prob,
            "max_ticks": cfg.settings.max_ticks, "world_map": cfg.settings.world_map,
            "pred_every": cfg.pred_every, "warmup": cfg.warmup, "late_start": cfg.late_start,
        },
        "games": m.games,
        "p_late_estimate_at_end": distribution(&mut m.p_late_end.clone()),
        "counter_mismatches": {
            "ticks_on_spawn": {"all": m.counter_wrong[0], "while_flagged_exact": m.counter_wrong_flagged_exact[0]},
            "power_ups_used": {"all": m.counter_wrong[1], "while_flagged_exact": m.counter_wrong_flagged_exact[1]},
            "streak": {"all": m.streak_wrong, "while_single_hypothesis": m.streak_wrong_single},
        },
        "engine_ticks": m.ticks,
        "observations": m.observations,
        "seconds": seconds,
        "exact_match": {
            "observables": m.observables.json(),
            "animal_dir": m.animal_dir.json(),
            "own_dir": m.own_dir.json(),
            "other_dir": m.other_dir.json(),
            "streak_mult": m.streak_mult.json(),
            "streak_missed": m.streak_missed.json(),
            "ticks_on_spawn": m.ticks_on_spawn.json(),
            "power_ups_used": m.power_ups_used.json(),
            "has_first_cmd": m.first_cmd.json(),
            "own_queue": m.own_queue.json(),
            "own_last_cmd": m.own_last.json(),
            "zookeeper_dir": m.zk_dir.json(),
            "zookeeper_target": m.zk_target.json(),
            "zookeeper_ticks_since_target": m.zk_counter.json(),
            "zookeeper_dir_after_warmup": m.zk_dir_warm.json(),
            "zookeeper_target_after_warmup": m.zk_target_warm.json(),
            "zookeeper_ticks_since_target_after_warmup": m.zk_counter_warm.json(),
        },
        "respawn": {
            "true_entries": m.respawn_true,
            "root_entries": m.respawn_root,
            "matched_cells": m.respawn_matched,
            "recall": if m.respawn_true == 0 { Value::Null } else { json!(m.respawn_matched as f64 / m.respawn_true as f64) },
            "precision": if m.respawn_root == 0 { Value::Null } else { json!(m.respawn_matched as f64 / m.respawn_root as f64) },
            "tick_mae": if m.respawn_matched == 0 { Value::Null } else { json!(m.respawn_abs_err / m.respawn_matched as f64) },
        },
        "timer_mae": {
            "powerup": mae(m.timer_pu),
            "obstacle": mae(m.timer_ob),
            "zookeeper_while_below_max": mae(m.timer_zk),
        },
        "prediction": horizons,
        "update_us": distribution(&mut m.update_us),
        "update_cpu_us": distribution(&mut m.update_cpu_us),
        "first_update_us": distribution(&mut m.init_us),
        "first_update_cpu_us": distribution(&mut m.init_cpu_us),
        "root_clone_us_mean": if m.root_n == 0 { 0.0 } else { m.root_us_sum / m.root_n as f64 },
        "tracker_diagnostics_total": diag,
        "engine_event_ticks": events,
        "mismatch_counts": m.example_counts,
        "slowest_updates": m.slowest.iter().map(|(us, seed, t, p, w)| json!({"us": us, "seed": seed, "tick": t, "perspective": p, "detail": w})).collect::<Vec<_>>(),
        "examples": m.examples,
    })
}

/// A short human-readable summary of a report.
pub fn summary(r: &Value) -> String {
    let mut s = String::new();
    let rate = |v: &Value| -> String {
        match v.get("rate").and_then(Value::as_f64) {
            Some(x) => format!("{:.5} ({}/{})", x, v["ok"], v["n"]),
            None => "-".to_string(),
        }
    };
    s.push_str(&format!(
        "games {} | engine ticks {} | observations {} | {:.1}s\n",
        r["games"], r["engine_ticks"], r["observations"], r["seconds"].as_f64().unwrap_or(0.0)
    ));
    if let Some(e) = r["exact_match"].as_object() {
        for (k, v) in e {
            s.push_str(&format!("  {k:<44} {}\n", rate(v)));
        }
    }
    let rs = &r["respawn"];
    s.push_str(&format!(
        "  respawn: recall {} precision {} tick MAE {}\n",
        rs["recall"], rs["precision"], rs["tick_mae"]
    ));
    let tm = &r["timer_mae"];
    s.push_str(&format!(
        "  timer MAE: powerup {} obstacle {} zookeeper {}\n",
        tm["powerup"], tm["obstacle"], tm["zookeeper_while_below_max"]
    ));
    s.push_str("  prediction, agreement with the true game: tracker root / root with true timers+respawns / true state with another RNG seed\n");
    if let Some(hs) = r["prediction"].as_array() {
        for h in hs {
            let f = |key: &str| {
                let g = |who: &str| h[who][key]["rate"].as_f64().map(|x| format!("{x:.4}")).unwrap_or("-".into());
                format!("{} / {} / {}", g("tracker"), g("tracker_with_true_timers_and_respawns"), g("reference"))
            };
            s.push_str(&format!(
                "    h={:<3} zk pos (existing) {} | zk pos (all) {} | animal pos {} | score {} | captured {} | own pos {} | own score {}\n",
                h["h"],
                f("zookeeper_pos_existing"),
                f("zookeeper_pos"),
                f("animal_pos"),
                f("score"),
                f("captured"),
                f("own_pos"),
                f("own_score"),
            ));
        }
    }
    for (label, key) in [
        ("update() wall us", "update_us"),
        ("update() cpu us", "update_cpu_us"),
        ("first update() wall us", "first_update_us"),
        ("first update() cpu us", "first_update_cpu_us"),
    ] {
        let u = &r[key];
        let f = |k: &str| u[k].as_f64().unwrap_or(f64::NAN);
        s.push_str(&format!(
            "  {label:<24} mean {:.1} p50 {:.1} p90 {:.1} p99 {:.1} p99.9 {:.1} max {:.1}\n",
            f("mean"), f("p50"), f("p90"), f("p99"), f("p999"), f("max")
        ));
    }
    s.push_str(&format!("  root() clone us mean {:.2}\n", r["root_clone_us_mean"].as_f64().unwrap_or(0.0)));
    let cm = &r["counter_mismatches"];
    s.push_str(&format!(
        "  mismatches (all / while the tracker claimed certainty): ticks_on_spawn {} / {}, power_ups_used {} / {}, \
         streak {} / {}\n",
        cm["ticks_on_spawn"]["all"], cm["ticks_on_spawn"]["while_flagged_exact"],
        cm["power_ups_used"]["all"], cm["power_ups_used"]["while_flagged_exact"],
        cm["streak"]["all"], cm["streak"]["while_single_hypothesis"]
    ));
    let pl = &r["p_late_estimate_at_end"];
    s.push_str(&format!(
        "  late-command probability estimate at game end: mean {:.4} p10 {:.4} p50 {:.4} p90 {:.4}\n",
        pl["mean"].as_f64().unwrap_or(0.0),
        pl["p10"].as_f64().unwrap_or(0.0),
        pl["p50"].as_f64().unwrap_or(0.0),
        pl["p90"].as_f64().unwrap_or(0.0)
    ));
    s.push_str(&format!("  tracker diagnostics: {}\n", r["tracker_diagnostics_total"]));
    s.push_str(&format!("  mismatch counts: {}\n", r["mismatch_counts"]));
    s
}
