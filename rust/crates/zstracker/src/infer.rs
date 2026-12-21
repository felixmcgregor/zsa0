//! The per-tick inference behind [`crate::Tracker::update`]. See the crate documentation.

use crate::dist::{IntervalDist, Rounding, TimerBelief};
use crate::replica::{apply_events, process_animal, AnimalIn, AnimalOut, Ev, StreakParams};
use crate::respawn::Eaten;
use crate::zkrule::{animal_move, zk_move, zk_move_dir, zk_turn, AnimalView, ZkState};
use crate::{
    command, AnimalBelief, Inner, OwnHyp, Stats, Streak, ZkBelief, P_LOST, SEARCH_DRAWS,
};
use zooscape::engine::game::{
    action, cell, dir, ActivePowerUp, Animal, Game, Respawn, Shared, Zookeeper,
    DEFAULT_SEARCH_CAP,
};
use zooscape::engine::settings::{PowerUpType, Settings};
use zsbots::obs::{ObsActive, ObsAnimal, Observation};

const DIRS: [u8; 4] = [dir::UP, dir::DOWN, dir::LEFT, dir::RIGHT];
/// Scenario combinations evaluated per tick at most.
const MAX_COMBOS: usize = 512;
const MAX_OWN_HYPS: usize = 6;

/// The stamp the tracker gives a command sent after observing tick `tick` by animal `i`:
/// later ticks get larger stamps; within a tick the order is unknown and registration order is
/// used. The root's `next_seq` is `seq(tick, 0)`, so fresh commands come after all of these.
pub(crate) fn seq(tick: i32, i: usize) -> u64 {
    (tick.max(-1) as i64 + 1) as u64 * 8 + i as u64
}

/// Seed of the fresh RNG [`crate::Tracker::root`] gives the root.
pub(crate) fn observation_seed(g: &Game) -> i32 {
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15 ^ (g.tick as u64);
    for a in &g.animals {
        h ^= (a.score as u32 as u64) ^ ((a.x as u64) << 32) ^ ((a.y as u64) << 48);
        h = h.rotate_left(29).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    (h >> 33) as i32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cap {
    No,
    /// Walked onto a zookeeper in the animal phase.
    AnimalPhase,
    /// A zookeeper walked onto it.
    ZkPhase,
}

/// One way an animal's turn in this tick can have gone.
#[derive(Clone, Debug)]
struct Opt {
    /// Cell after `MoveAnimal`.
    m: (i32, i32),
    /// Processed in the command loop (else among the animals without a command).
    has_cmd: bool,
    activate: bool,
    use_item: bool,
    dir_after: u8,
    cap: Cap,
    w: f64,
    /// Our own animal: the queue variants that lead to this option.
    vars: Vec<usize>,
}

/// One hypothesis about what happened to our own queue in this tick.
#[derive(Clone, Debug)]
struct OwnVar {
    exec: Option<u8>,
    queue: Vec<(u8, u64)>,
    last: Option<(u8, u64)>,
    /// A command that arrived after the tick's pop (appended after any capture cleared the
    /// queue).
    append: Option<(u8, u64)>,
    /// Runs the command we just sent, on time, from an empty queue.
    fresh: bool,
    w: f64,
}

/// A scenario (one option per animal) that reproduces the observation.
#[derive(Clone, Debug)]
struct Outcome {
    combo: Vec<usize>,
    /// Posterior weight: prior of the options times `lik`.
    w: f64,
    /// Probability of the observed scores and zookeeper moves under this scenario given the
    /// streak and zookeeper hypotheses (mean over the command orders tried).
    lik: f64,
    zk_exact: bool,
    streaks: Vec<Vec<Streak>>,
    outs: Vec<AnimalOut>,
    zk_hyps: Vec<Vec<(ZkState, f64)>>,
    zk_caught: Vec<bool>,
    spawned_pu: usize,
}

struct Analysis {
    opts: Vec<Vec<Opt>>,
    vars: Vec<OwnVar>,
    outcomes: Vec<Outcome>,
}

// ---- small helpers ----------------------------------------------------------------------------

fn push_streak(list: &mut Vec<Streak>, s: Streak) {
    if let Some(e) = list
        .iter_mut()
        .find(|e| e.mult.to_bits() == s.mult.to_bits() && e.missed == s.missed)
    {
        e.w += s.w;
    } else {
        list.push(s);
    }
}

fn push_hyp(list: &mut Vec<(ZkState, f64)>, h: ZkState, w: f64) {
    if let Some(e) = list.iter_mut().find(|e| e.0 == h) {
        e.1 += w;
    } else {
        list.push((h, w));
    }
}

fn normalize_streaks(list: &mut [Streak]) {
    let total: f64 = list.iter().map(|s| s.w).sum();
    if total > 0.0 && total.is_finite() {
        for s in list.iter_mut() {
            s.w /= total;
        }
    } else {
        let k = list.len().max(1) as f64;
        for s in list.iter_mut() {
            s.w = 1.0 / k;
        }
    }
}

fn normalize_hyps(list: &mut [(ZkState, f64)]) {
    let total: f64 = list.iter().map(|h| h.1).sum();
    if total > 0.0 && total.is_finite() {
        for h in list.iter_mut() {
            h.1 /= total;
        }
    } else {
        let k = list.len().max(1) as f64;
        for h in list.iter_mut() {
            h.1 = 1.0 / k;
        }
    }
}

pub(crate) fn best_streak(list: &[Streak]) -> Streak {
    list.iter()
        .copied()
        .max_by(|a, b| a.w.total_cmp(&b.w))
        .unwrap_or(Streak { mult: 1.0, missed: 0, w: 1.0 })
}

pub(crate) fn best_hyp(list: &[(ZkState, f64)]) -> ZkState {
    list.iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|h| h.0)
        .unwrap_or(ZkState { target: None, counter: 0 })
}

fn full_streak_set(sp: &StreakParams) -> Vec<Streak> {
    let mults = sp.reachable_multipliers();
    let mut list = Vec::new();
    for &mult in &mults {
        for missed in 0..=sp.grace.clamp(0, 64) {
            list.push(Streak { mult, missed, w: 1.0 });
        }
    }
    normalize_streaks(&mut list);
    list
}

fn all_zk_hyps(n: usize, retarget: i32) -> Vec<(ZkState, f64)> {
    let mut hyps = Vec::new();
    for target in std::iter::once(None).chain((0..n).map(Some)) {
        for counter in 0..retarget.clamp(1, 1000) {
            hyps.push((ZkState { target, counter }, 1.0));
        }
    }
    normalize_hyps(&mut hyps);
    hyps
}

fn manhattan(a: (i32, i32), b: (i32, i32)) -> i32 {
    (a.0 - b.0).abs() + (a.1 - b.1).abs()
}

fn active_matches(sim: &Option<ActivePowerUp>, obs: &Option<ObsActive>) -> bool {
    match (sim, obs) {
        (None, None) => true,
        (Some(a), Some(o)) => a.kind as u8 == o.kind && a.ticks_remaining == o.ticks,
        _ => false,
    }
}

/// `UseItem` with something held happened in this tick (seen from the observation).
fn activation(shared: &Shared, prev: &Animal, o: &ObsAnimal) -> bool {
    let Some(h) = prev.held else {
        return false;
    };
    if o.held != Some(h as u8) {
        return true;
    }
    let fresh = shared.power_up_params[h as usize].duration.wrapping_sub(1);
    matches!(o.active, Some(a) if a.kind == h as u8 && a.ticks == fresh)
}

/// Streaks after `span` unobserved ticks from `prev` to `o` for an animal that stayed off its
/// cage without a capture or an active power-up: every eat/cool sequence that reproduces the
/// score, applied to `hyps` (empty if those conditions do not hold or nothing fits).
fn gap_streaks(inner: &Inner, hyps: &[Streak], prev: &Animal, o: &ObsAnimal, span: i32) -> Vec<Streak> {
    let spawn = (prev.spawn_x, prev.spawn_y);
    let simple = o.captured == prev.captured
        && (prev.x, prev.y) != spawn
        && (o.x, o.y) != spawn
        && prev.active.is_none()
        && o.active.is_none()
        && (1..=8).contains(&span);
    let mut next: Vec<Streak> = Vec::new();
    if !simple {
        return next;
    }
    let ppp = inner.base.shared.settings.points_per_pellet;
    for bits in 0u32..(1 << span) {
        let events: Vec<Ev> = (0..span)
            .map(|k| if bits >> k & 1 == 1 { Ev::Grow { points: ppp, bonus: None } } else { Ev::Cool })
            .collect();
        for st in hyps {
            let (score, mult, missed) = apply_events(&events, prev.score, st.mult, st.missed, &inner.sp);
            if score == o.score {
                push_streak(&mut next, Streak { mult, missed, w: st.w });
            }
        }
    }
    normalize_streaks(&mut next);
    next
}

/// Whether `span` unobserved ticks from `prev` to `o` leave the animal's ticks in its cage
/// ambiguous: it was caught, or was in its cage at one end and did not move every tick
/// (unless it stayed caged throughout).
fn gap_tos_uncertain(prev: &Animal, o: &ObsAnimal, span: i32) -> bool {
    let spawn = (prev.spawn_x, prev.spawn_y);
    let (p, q) = ((prev.x, prev.y), (o.x, o.y));
    let captured = o.captured != prev.captured;
    let still = span - o.distance.wrapping_sub(prev.distance).clamp(0, span);
    let caged_throughout = !captured && still == span && p == spawn && q == spawn;
    !caged_throughout && (captured || ((p == spawn || q == spawn) && still > 0))
}

/// Power-ups activated by an animal in a run of `span` unobserved ticks ending with `o`, and
/// whether that count is certain.
fn gap_activations(shared: &Shared, prev: &Animal, o: &ObsAnimal, span: i32) -> (i32, bool) {
    // Activated within the gap: an active power-up whose remaining ticks say so.
    let fresh = |kind: u8| {
        matches!(o.active, Some(a) if a.kind == kind && {
            let age = shared.power_up_params[kind as usize].duration as i64 - 1 - a.ticks as i64;
            (0..span as i64).contains(&age)
        })
    };
    let held = prev.held.map(|h| h as u8);
    let mut uses = 0;
    if let Some(h) = held {
        if o.held != Some(h) || fresh(h) {
            uses += 1;
        }
    }
    if let Some(a) = o.active {
        if fresh(a.kind) && Some(a.kind) != held {
            uses += 1;
        }
    }
    let unchanged = o.held == held
        && match (prev.active, o.active) {
            (None, None) => true,
            (Some(x), Some(y)) => x.kind as u8 == y.kind && x.ticks_remaining.wrapping_sub(span) == y.ticks,
            _ => false,
        };
    (uses, unchanged || uses == 1)
}

/// The cloak was processed for this animal in this tick (so its published `IsViable` is
/// `false` even if a zookeeper caught it afterwards).
fn cloak_processed(prev: &Animal, activate: bool) -> bool {
    if activate {
        prev.held == Some(PowerUpType::ChameleonCloak)
    } else {
        matches!(prev.active, Some(a) if a.kind == PowerUpType::ChameleonCloak)
    }
}

/// The direction an animal that did not move off its cage most likely pushes against.
fn blocked_guess(shared: &Shared, p: (i32, i32), prev_dir: u8) -> u8 {
    if DIRS.contains(&prev_dir) && animal_move(shared, p, prev_dir) == p {
        return prev_dir;
    }
    DIRS.iter()
        .copied()
        .find(|&d| animal_move(shared, p, d) == p)
        .unwrap_or(prev_dir)
}

/// Direction of the last step of a walk `p -> q` of unknown length (wrap-aware guess).
fn guess_dir(shared: &Shared, p: (i32, i32), q: (i32, i32), prev_dir: u8) -> u8 {
    for d in DIRS {
        if animal_move(shared, p, d) == q {
            return d;
        }
    }
    let wrap = |d: i32, size: i32| {
        let d = d.rem_euclid(size);
        if d > size / 2 {
            d - size
        } else {
            d
        }
    };
    let dx = wrap(q.0 - p.0, shared.width);
    let dy = wrap(q.1 - p.1, shared.height);
    if dx == 0 && dy == 0 {
        prev_dir
    } else if dx.abs() >= dy.abs() {
        if dx > 0 {
            dir::RIGHT
        } else {
            dir::LEFT
        }
    } else if dy > 0 {
        dir::DOWN
    } else {
        dir::UP
    }
}

fn permutations(items: &[usize]) -> Vec<Vec<usize>> {
    if items.len() <= 1 {
        return vec![items.to_vec()];
    }
    let mut out = Vec::new();
    for k in 0..items.len() {
        let mut rest = items.to_vec();
        let first = rest.remove(k);
        for mut tail in permutations(&rest) {
            tail.insert(0, first);
            out.push(tail);
        }
    }
    out
}

pub(crate) fn set_own_queue(a: &mut Animal, h: &OwnHyp) {
    a.queue = h.queue.iter().map(|&(x, s)| command(x, s)).collect();
    a.last_cmd = h.last.map(|(x, s)| command(x, s));
}

pub(crate) fn set_respawn(g: &mut Game, mut list: Vec<(i32, u32)>) {
    list.sort_by_key(|&(tick, _)| tick);
    g.respawn = list.into_iter().map(|(tick, cell)| Respawn { tick, cell }).collect();
}

fn obs_animal<'a>(inner: &Inner, obs: &'a Observation, i: usize) -> &'a ObsAnimal {
    &obs.animals[inner.inv[i]]
}

/// The observation belongs to the tracked game.
pub(crate) fn compatible(inner: &Inner, obs: &Observation) -> bool {
    let g = &inner.base;
    if obs.width != g.width()
        || obs.height != g.height()
        || obs.cells.len() != g.cells.len()
        || obs.animals.len() != g.animals.len()
        || obs.zookeepers.len() < g.zookeepers.len()
    {
        return false;
    }
    let spawns_ok = obs.animals.iter().enumerate().all(|(k, o)| {
        let a = &g.animals[inner.reg[k]];
        (o.spawn_x, o.spawn_y) == (a.spawn_x, a.spawn_y)
    });
    spawns_ok
        && obs
            .cells
            .iter()
            .zip(&g.shared.traversable)
            .all(|(&c, &t)| cell::is_traversable(c) == t)
        && obs
            .animals
            .iter()
            .all(|o| o.x >= 0 && o.y >= 0 && o.x < obs.width && o.y < obs.height)
        && obs
            .zookeepers
            .iter()
            .all(|z| z.x >= 0 && z.y >= 0 && z.x < obs.width && z.y < obs.height)
}

// ---- start ------------------------------------------------------------------------------------

pub(crate) fn init(
    settings: &Settings,
    me_id: &str,
    obs: &Observation,
    a: Option<u8>,
    p_late: f64,
    stats: &mut Stats,
) -> Result<Inner, String> {
    let (w, h) = (obs.width, obs.height);
    if w <= 0 || h <= 0 || obs.cells.len() != (w as usize) * (h as usize) {
        return Err("bad map dimensions".into());
    }
    // World._animalSpawnPoints: x outer, y inner.
    let mut spawns = Vec::new();
    for x in 0..w {
        for y in 0..h {
            if obs.cells[(y * w + x) as usize] == cell::ANIMAL_SPAWN {
                spawns.push((x, y));
            }
        }
    }
    let n = obs.animals.len();
    if n == 0 || n > spawns.len() || n > zooscape::engine::game::MAX_ANIMALS {
        return Err(format!("{n} animals for {} cages", spawns.len()));
    }
    let mut reg = Vec::with_capacity(n);
    for o in &obs.animals {
        let i = spawns
            .iter()
            .position(|&s| s == (o.spawn_x, o.spawn_y))
            .ok_or_else(|| format!("animal {} has no cage at its spawn point", o.id))?;
        reg.push(i);
    }
    let mut seen = vec![false; n];
    for &i in &reg {
        if i >= n || std::mem::replace(&mut seen[i], true) {
            return Err("animals do not occupy the first cages".into());
        }
    }
    let mut inv = vec![0usize; n];
    for (k, &i) in reg.iter().enumerate() {
        inv[i] = k;
    }
    let me = match obs.animals.iter().position(|o| o.id == me_id) {
        Some(k) => reg[k],
        None => {
            stats.note(format!("own id {me_id} not in the observation; assuming animal 0"));
            0
        }
    };
    // Power-ups on the first map are part of the initial map only if none can have spawned yet.
    let keep_items = obs.tick < settings.power_ups.spawn_interval.min.max(1);
    let rows: Vec<String> = (0..h)
        .map(|y| {
            (0..w)
                .map(|x| {
                    let c = obs.cells[(y * w + x) as usize];
                    let c = if (cell::POWER_PELLET..=cell::BIG_MOOSE_JUICE).contains(&c) && !keep_items
                    {
                        cell::EMPTY
                    } else {
                        c
                    };
                    (b'0' + c.min(9)) as char
                })
                .collect()
        })
        .collect();
    let mut s = settings.clone();
    s.world_map = format!("string:{}", rows.join("\n"));
    s.number_of_bots = n as i32;
    s.animal_order = reg.clone();
    let mut base = Game::try_new(&s, 1).map_err(|e| e.to_string())?;

    let respawn_prior = IntervalDist::new(&settings.pellet_respawn.spawn_interval, Rounding::Truncate);
    let pu_prior = IntervalDist::new(&settings.power_ups.spawn_interval, Rounding::Bankers);
    let ob_prior = IntervalDist::new(&settings.obstacles.spawn_interval, Rounding::Bankers);
    let zk_prior = IntervalDist::new(&settings.zookeepers.spawn_interval, Rounding::Truncate);
    let sp = StreakParams::from_shared(&base.shared);

    if obs.tick == 1 {
        // The state before tick 1 is known exactly: everybody in a cage, one zookeeper on its
        // spawn without a target. Undo what tick 1 may have changed under the animals.
        let ppp = settings.points_per_pellet;
        let pp_score = ppp.wrapping_mul(base.shared.power_up_params[PowerUpType::PowerPellet as usize].value);
        for o in &obs.animals {
            let spawn = (o.spawn_x, o.spawn_y);
            if (o.x, o.y) != spawn && o.x >= 0 && o.y >= 0 && o.x < w && o.y < h {
                let index = (o.y * w + o.x) as usize;
                if o.score == ppp {
                    base.cells[index] = cell::PELLET;
                } else if o.score == pp_score {
                    base.cells[index] = cell::POWER_PELLET;
                } else if let Some(kind) = o.held.and_then(PowerUpType::from_index) {
                    base.cells[index] = kind.cell();
                }
            }
        }
        base.pellet_count = base.cells.iter().filter(|&&c| c == cell::PELLET).count() as u32;
        let animals = (0..n)
            .map(|_| AnimalBelief {
                streak: vec![Streak { mult: 1.0, missed: 0, w: 1.0 }],
                ticks_on_spawn: 0,
                tos_exact: true,
                power_ups_used: 0,
                puu_exact: true,
                dir: dir::IDLE,
                last_action: None,
                last_seq: 0,
                first_cmd_seq: None,
            })
            .collect();
        let zks = base
            .zookeepers
            .iter()
            .map(|_| ZkBelief {
                hyps: vec![(ZkState { target: None, counter: 0 }, 1.0)],
                dir: dir::IDLE,
                spawned: 0,
            })
            .collect();
        let mut inner = Inner {
            base,
            reg,
            inv,
            me,
            animals,
            own: vec![OwnHyp { queue: Vec::new(), last: None, w: 1.0 }],
            zks,
            eaten: Vec::new(),
            pu: TimerBelief::fresh(&pu_prior),
            ob: TimerBelief::fresh(&ob_prior),
            zt: TimerBelief::fresh(&zk_prior),
            respawn_prior,
            sp,
            exact_start: true,
            respawn_err_sum: 0.0,
            respawn_err_n: 0,
        };
        inner.base.tick = 0;
        step(&mut inner, obs, a, p_late, stats);
        return Ok(inner);
    }

    stats.late_starts += 1;
    let mut inner = Inner {
        base,
        reg,
        inv,
        me,
        animals: Vec::new(),
        own: Vec::new(),
        zks: Vec::new(),
        eaten: Vec::new(),
        pu: TimerBelief::stationary(&pu_prior),
        ob: TimerBelief::stationary(&ob_prior),
        zt: TimerBelief::stationary(&zk_prior),
        respawn_prior,
        sp,
        exact_start: false,
        respawn_err_sum: 0.0,
        respawn_err_n: 0,
    };
    // Generated maps start with a pellet on every open cell except the 3x3 blocks around the
    // cages and the zookeeper spawn: any other empty cell was eaten at some unknown time.
    let shared = inner.base.shared.clone();
    let near_spawn = |x: i32, y: i32| {
        shared
            .animal_spawns
            .iter()
            .chain(std::iter::once(&shared.zookeeper_spawn))
            .any(|&(sx, sy)| (sx - x).abs() <= 1 && (sy - y).abs() <= 1)
    };
    for c in 0..obs.cells.len() {
        let (x, y) = shared.coords(c);
        if obs.cells[c] == cell::EMPTY && shared.traversable[c] && !near_spawn(x, y) {
            let lo = (obs.tick - 149).max(1);
            inner.eaten.push(Eaten::uncertain(c as u32, lo, obs.tick, &inner.respawn_prior));
        }
    }
    wide(&mut inner, obs, a, true);
    Ok(inner)
}

/// Resets every belief to "unknown, consistent with this observation" (late start, or after
/// an observation nothing explains).
fn wide(inner: &mut Inner, obs: &Observation, a: Option<u8>, fresh_start: bool) {
    let n = inner.base.animals.len();
    let t = obs.tick;
    let full = full_streak_set(&inner.sp);
    let retarget = inner.base.shared.settings.ticks_between_zookeeper_retarget;
    let mut animals = Vec::with_capacity(n);
    for i in 0..n {
        let o = obs_animal(inner, obs, i);
        let spawn = (inner.base.animals[i].spawn_x, inner.base.animals[i].spawn_y);
        let never_left = o.distance == 0;
        let old = inner.animals.get(i).cloned();
        animals.push(AnimalBelief {
            streak: if never_left && o.score == 0 {
                vec![Streak { mult: 1.0, missed: 0, w: 1.0 }]
            } else {
                full.clone()
            },
            ticks_on_spawn: match &old {
                Some(b) if !fresh_start => b.ticks_on_spawn,
                _ => {
                    if never_left {
                        t
                    } else {
                        ((o.x, o.y) == spawn) as i32
                    }
                }
            },
            tos_exact: never_left,
            power_ups_used: match &old {
                Some(b) if !fresh_start => b.power_ups_used,
                _ => o.active.is_some() as i32,
            },
            puu_exact: never_left,
            dir: old.as_ref().map(|b| b.dir).unwrap_or(dir::IDLE),
            last_action: if (o.x, o.y) == spawn { None } else { old.as_ref().and_then(|b| b.last_action) },
            last_seq: seq(t - 1, i),
            first_cmd_seq: if never_left { None } else { Some(seq(0, i)) },
        });
    }
    inner.animals = animals;
    let me = inner.me;
    let me_o = obs_animal(inner, obs, me);
    let caged = (me_o.x, me_o.y) == (inner.base.animals[me].spawn_x, inner.base.animals[me].spawn_y);
    let last = a
        .map(|x| (x, seq(t - 1, me)))
        .or_else(|| inner.own.first().and_then(|h| h.last))
        .filter(|_| !caged || a.is_some());
    inner.own = vec![OwnHyp { queue: Vec::new(), last, w: 1.0 }];
    inner.zks = obs
        .zookeepers
        .iter()
        .map(|_| ZkBelief { hyps: all_zk_hyps(n, retarget), dir: dir::IDLE, spawned: -1 })
        .collect();
    if fresh_start {
        inner.pu = TimerBelief::stationary(&inner.pu.prior.clone());
        inner.ob = TimerBelief::stationary(&inner.ob.prior.clone());
        inner.zt = TimerBelief::stationary(&inner.zt.prior.clone());
    }
    rebuild(inner, obs);
    set_timers(inner);
}

// ---- one tick ---------------------------------------------------------------------------------

pub(crate) fn step(inner: &mut Inner, obs: &Observation, a: Option<u8>, p_late: f64, stats: &mut Stats) {
    if let Some(an) = analyze(inner, obs, a, p_late, false, &mut stats.last_work) {
        apply(inner, obs, an, a, stats, false);
        return;
    }
    stats.resyncs += 1;
    stats.note(format!("tick {}: no scenario reproduces the observation; resync", obs.tick));
    if let Some(an) = analyze(inner, obs, a, p_late, true, &mut stats.last_work) {
        apply(inner, obs, an, a, stats, true);
        return;
    }
    stats.note(format!("tick {}: lenient resync failed; resetting beliefs", obs.tick));
    // Keep what is still valid about respawns; everything else starts over.
    let t = obs.tick;
    for e in &mut inner.eaten {
        e.observe_absent(t, true);
    }
    wide(inner, obs, a, false);
}

fn own_variants(inner: &Inner, a: Option<u8>, seq_a: u64, p_late: f64) -> Vec<OwnVar> {
    let capacity = inner.base.shared.settings.command_queue_size as i64;
    let mut vars = Vec::new();
    let pop = |mut q: Vec<(u8, u64)>, last: Option<(u8, u64)>| {
        if q.is_empty() {
            (last.map(|c| c.0), q, last)
        } else {
            let c = q.remove(0);
            (Some(c.0), q, Some(c))
        }
    };
    for h in &inner.own {
        match a {
            None => {
                let (exec, queue, last) = pop(h.queue.clone(), h.last);
                vars.push(OwnVar { exec, queue, last, append: None, fresh: false, w: h.w });
            }
            Some(act) => {
                let (exec_late, queue_late, last_late) = pop(h.queue.clone(), h.last);
                if h.queue.len() as i64 > capacity {
                    // AnimalQueue.Enqueue rejects it.
                    vars.push(OwnVar {
                        exec: exec_late,
                        queue: queue_late,
                        last: last_late,
                        append: None,
                        fresh: false,
                        w: h.w,
                    });
                    continue;
                }
                let mut q = h.queue.clone();
                q.push((act, seq_a));
                let (exec, queue, last) = pop(q, h.last);
                let fresh = h.queue.is_empty();
                vars.push(OwnVar { exec, queue, last, append: None, fresh, w: h.w * (1.0 - p_late - P_LOST) });
                vars.push(OwnVar {
                    exec: exec_late,
                    queue: queue_late.clone(),
                    last: last_late,
                    append: Some((act, seq_a)),
                    fresh: false,
                    w: h.w * p_late,
                });
                vars.push(OwnVar {
                    exec: exec_late,
                    queue: queue_late,
                    last: last_late,
                    append: None,
                    fresh: false,
                    w: h.w * P_LOST,
                });
            }
        }
    }
    vars
}

/// Effect of an executed command: (cell after the move, direction after, was `UseItem`,
/// processed in the command loop).
fn exec_effect(shared: &Shared, prev: &Animal, exec: Option<u8>) -> ((i32, i32), u8, bool, bool) {
    let p = (prev.x, prev.y);
    match exec {
        Some(action::USE_ITEM) => (animal_move(shared, p, prev.dir), prev.dir, true, true),
        Some(d @ 1..=4) => (animal_move(shared, p, d), d, false, true),
        _ => (p, prev.dir, false, false),
    }
}

/// How the animal can have been captured given its cell after the move, or `None` if that
/// cell contradicts the observation.
fn capture_kind(
    prev: &Animal,
    o: &ObsAnimal,
    m: (i32, i32),
    activate: bool,
    zk_prev: &[(i32, i32)],
    zk_obs: &[(i32, i32)],
) -> Option<Cap> {
    let p = (prev.x, prev.y);
    let spawn = (prev.spawn_x, prev.spawn_y);
    let ddist = o.distance.wrapping_sub(prev.distance);
    if ddist != (m != p) as i32 {
        return None;
    }
    match o.captured.wrapping_sub(prev.captured) {
        0 => ((o.x, o.y) == m).then_some(Cap::No),
        1 => {
            if (o.x, o.y) != spawn || m == spawn {
                return None;
            }
            if zk_prev.contains(&m) {
                (!o.viable).then_some(Cap::AnimalPhase)
            } else if zk_obs.contains(&m) {
                (o.viable || cloak_processed(prev, activate)).then_some(Cap::ZkPhase)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn own_options(
    shared: &Shared,
    prev: &Animal,
    o: &ObsAnimal,
    vars: &[OwnVar],
    zk_prev: &[(i32, i32)],
    zk_obs: &[(i32, i32)],
) -> Vec<Opt> {
    let seen_activation = activation(shared, prev, o);
    let mut list: Vec<Opt> = Vec::new();
    for (v, var) in vars.iter().enumerate() {
        let (m, dir_after, use_item, has_cmd) = exec_effect(shared, prev, var.exec);
        let activate = use_item && prev.held.is_some();
        if activate != seen_activation {
            continue;
        }
        let Some(cap) = capture_kind(prev, o, m, activate, zk_prev, zk_obs) else {
            continue;
        };
        if let Some(e) = list.iter_mut().find(|e| {
            e.m == m && e.dir_after == dir_after && e.use_item == use_item && e.has_cmd == has_cmd && e.cap == cap
        }) {
            e.vars.push(v);
            e.w += var.w;
        } else {
            list.push(Opt { m, has_cmd, activate, use_item, dir_after, cap, w: var.w, vars: vec![v] });
        }
    }
    list
}

fn other_options(
    shared: &Shared,
    prev: &Animal,
    o: &ObsAnimal,
    zk_prev: &[(i32, i32)],
    zk_obs: &[(i32, i32)],
) -> Vec<Opt> {
    let p = (prev.x, prev.y);
    let q = (o.x, o.y);
    let spawn = (prev.spawn_x, prev.spawn_y);
    let act = activation(shared, prev, o);
    let dcap = o.captured.wrapping_sub(prev.captured);
    let ddist = o.distance.wrapping_sub(prev.distance);
    let mk = |m: (i32, i32), dir_after: u8, cap: Cap| Opt {
        m,
        has_cmd: m != p || p != spawn || act,
        activate: act,
        use_item: act,
        dir_after,
        cap,
        w: 1.0,
        vars: Vec::new(),
    };
    let mut list = Vec::new();
    if dcap == 0 {
        if q == p {
            if ddist == 0 {
                let d = if p == spawn { prev.dir } else { blocked_guess(shared, p, prev.dir) };
                list.push(mk(p, d, Cap::No));
            }
        } else if ddist == 1 {
            if let Some(d) = DIRS.iter().copied().find(|&d| animal_move(shared, p, d) == q) {
                list.push(mk(q, d, Cap::No));
            }
        }
    } else if dcap == 1 && q == spawn {
        let mut cands: Vec<((i32, i32), u8)> = Vec::new();
        if ddist == 0 {
            let d = if p == spawn { prev.dir } else { blocked_guess(shared, p, prev.dir) };
            cands.push((p, d));
        } else if ddist == 1 {
            for d in DIRS {
                let m = animal_move(shared, p, d);
                if m != p && !cands.iter().any(|c| c.0 == m) {
                    cands.push((m, d));
                }
            }
        }
        for (m, d) in cands {
            if m == spawn {
                continue;
            }
            let cap = if zk_prev.contains(&m) {
                if o.viable {
                    continue;
                }
                Cap::AnimalPhase
            } else if zk_obs.contains(&m) {
                if !(o.viable || cloak_processed(prev, act)) {
                    continue;
                }
                Cap::ZkPhase
            } else {
                continue;
            };
            list.push(mk(m, d, cap));
        }
        let k = list.len().max(1) as f64;
        for opt in &mut list {
            opt.w = 1.0 / k;
        }
    }
    list
}

/// A best-effort option for an animal nothing explains (lenient resync).
fn fallback_option(shared: &Shared, prev: &Animal, o: &ObsAnimal) -> Opt {
    let p = (prev.x, prev.y);
    let q = (o.x, o.y);
    let spawn = (prev.spawn_x, prev.spawn_y);
    let act = activation(shared, prev, o);
    let captured = o.captured != prev.captured;
    let dir_after = if q != p && !captured { guess_dir(shared, p, q, prev.dir) } else { prev.dir };
    Opt {
        m: q,
        has_cmd: q != spawn || q != p || act,
        activate: act,
        use_item: act,
        dir_after,
        cap: Cap::No,
        w: 1.0,
        vars: Vec::new(),
    }
}

/// Whether the order in which the animals with a command were processed can matter: two of
/// them land on the same item, or one scavenges a box in which another eats something.
fn interacting(g: &Game, opts: &[Vec<Opt>], combo: &[usize], with: &[usize]) -> bool {
    if with.len() < 2 {
        return false;
    }
    let shared = &*g.shared;
    let opt = |i: usize| &opts[i][combo[i]];
    let spawn = |i: usize| (g.animals[i].spawn_x, g.animals[i].spawn_y);
    let item = |m: (i32, i32)| {
        matches!(
            g.cells[shared.index(m.0, m.1)],
            cell::PELLET | cell::POWER_PELLET | cell::CHAMELEON_CLOAK | cell::SCAVENGER | cell::BIG_MOOSE_JUICE
        )
    };
    let edible = |m: (i32, i32)| matches!(g.cells[shared.index(m.0, m.1)], cell::PELLET | cell::POWER_PELLET);
    for (k, &i) in with.iter().enumerate() {
        let mi = opt(i).m;
        if mi == spawn(i) {
            continue;
        }
        for &j in &with[k + 1..] {
            if opt(j).m == mi && item(mi) {
                return true;
            }
        }
    }
    for &i in with {
        let a = &g.animals[i];
        let (kind, value) = if opt(i).activate {
            match a.held {
                Some(kind) => (Some(kind), shared.power_up_params[kind as usize].value),
                None => (None, 0),
            }
        } else {
            match a.active {
                Some(act) => (Some(act.kind), zooscape::engine::csharp::double_to_int(act.value)),
                None => (None, 0),
            }
        };
        if kind != Some(PowerUpType::Scavenger) {
            continue;
        }
        let centers = [opt(i).m, spawn(i)];
        for &j in with {
            if j == i {
                continue;
            }
            let mj = opt(j).m;
            if mj == spawn(j) || !edible(mj) {
                continue;
            }
            if centers.iter().any(|c| (c.0 - mj.0).abs() <= value && (c.1 - mj.1).abs() <= value) {
                return true;
            }
        }
    }
    false
}

/// Zookeeper hypotheses that explain a move when none of the tracked ones does.
fn widen_zk(
    shared: &Shared,
    from: (i32, i32),
    to: (i32, i32),
    view: &[AnimalView],
    retarget: i32,
    old: &[(ZkState, f64)],
) -> Vec<(ZkState, f64)> {
    let n = view.len();
    let moved = from != to;
    let r = retarget.max(1);
    let advanced: Vec<i32> = old
        .iter()
        .map(|(h, _)| if moved { (h.counter + 1) % r } else { h.counter })
        .collect();
    let mut hs = Vec::new();
    for (h, _) in all_zk_hyps(n, retarget) {
        let turn = zk_turn(shared, from, h, view, retarget);
        if zk_move(shared, from, turn.dir) == to {
            let bonus = if advanced.contains(&turn.next.counter) { 10.0 } else { 1.0 };
            push_hyp(&mut hs, turn.next, bonus);
        }
    }
    if hs.is_empty() {
        for (k, (h, w)) in old.iter().enumerate() {
            let _ = h;
            push_hyp(&mut hs, ZkState { target: None, counter: advanced[k] }, *w);
        }
    }
    if hs.is_empty() {
        hs.push((ZkState { target: None, counter: 0 }, 1.0));
    }
    normalize_hyps(&mut hs);
    hs
}

fn analyze(
    inner: &Inner,
    obs: &Observation,
    a: Option<u8>,
    p_late: f64,
    lenient: bool,
    work: &mut [u64; 4],
) -> Option<Analysis> {
    let g = &inner.base;
    let shared = &*g.shared;
    let n = g.animals.len();
    let zk_prev: Vec<(i32, i32)> = g.zookeepers.iter().map(|z| (z.x, z.y)).collect();
    if obs.zookeepers.len() < zk_prev.len() {
        return None;
    }
    let zk_obs: Vec<(i32, i32)> = obs.zookeepers[..zk_prev.len()].iter().map(|z| (z.x, z.y)).collect();
    if !lenient && zk_prev.iter().zip(&zk_obs).any(|(&f, &t)| zk_move_dir(f, t).is_none()) {
        return None;
    }
    let vars = own_variants(inner, a, seq(obs.tick - 1, inner.me), p_late);
    let mut opts: Vec<Vec<Opt>> = Vec::with_capacity(n);
    for i in 0..n {
        let o = obs_animal(inner, obs, i);
        let prev = &g.animals[i];
        let mut list = if i == inner.me {
            own_options(shared, prev, o, &vars, &zk_prev, &zk_obs)
        } else {
            other_options(shared, prev, o, &zk_prev, &zk_obs)
        };
        if list.is_empty() {
            if !lenient {
                return None;
            }
            list.push(fallback_option(shared, prev, o));
        }
        opts.push(list);
    }
    let mut outcomes = Vec::new();
    let mut combo = vec![0usize; n];
    let mut evaluated = 0;
    'combos: loop {
        work[0] += 1;
        if let Some(out) = evaluate(inner, obs, &opts, &combo, &zk_prev, &zk_obs, lenient, work) {
            work[2] += 1;
            outcomes.push(out);
            if lenient {
                break;
            }
        }
        evaluated += 1;
        if evaluated >= MAX_COMBOS {
            break;
        }
        let mut k = 0;
        loop {
            if k == n {
                break 'combos;
            }
            combo[k] += 1;
            if combo[k] < opts[k].len() {
                break;
            }
            combo[k] = 0;
            k += 1;
        }
    }
    if outcomes.is_empty() {
        return None;
    }
    if outcomes.iter().any(|o| o.zk_exact) {
        outcomes.retain(|o| o.zk_exact);
    }
    Some(Analysis { opts, vars, outcomes })
}

/// Replays the animal and zookeeper phases of one scenario against the observation.
fn evaluate(
    inner: &Inner,
    obs: &Observation,
    opts: &[Vec<Opt>],
    combo: &[usize],
    zk_prev: &[(i32, i32)],
    zk_obs: &[(i32, i32)],
    lenient: bool,
    work: &mut [u64; 4],
) -> Option<Outcome> {
    let g = &inner.base;
    let shared = &*g.shared;
    let n = g.animals.len();
    let opt = |i: usize| &opts[i][combo[i]];
    let spawn = |i: usize| (g.animals[i].spawn_x, g.animals[i].spawn_y);
    let with: Vec<usize> = (0..n).filter(|&i| opt(i).has_cmd).collect();
    let without: Vec<usize> = shared
        .animal_order
        .iter()
        .copied()
        .filter(|&i| i < n && !opt(i).has_cmd)
        .collect();
    let orders = if interacting(g, opts, combo, &with) { permutations(&with) } else { vec![with.clone()] };
    let occupied: Vec<usize> = obs.animals.iter().map(|o| (o.y * obs.width + o.x) as usize).collect();

    let mut streaks: Option<Vec<Vec<Streak>>> = None;
    let mut first: Option<(Vec<AnimalOut>, usize)> = None;
    let mut streak_mass = 0.0;
    for order in &orders {
        work[1] += 1;
        let mut cells = g.cells.clone();
        let mut outs: Vec<Option<AnimalOut>> = vec![None; n];
        for &i in order.iter().chain(without.iter()) {
            let a = &g.animals[i];
            let inp = AnimalIn { m: opt(i).m, spawn: spawn(i), activate: opt(i).activate, held: a.held, active: a.active };
            outs[i] = Some(process_animal(shared, &mut cells, zk_prev, &inp));
        }
        let outs: Vec<AnimalOut> = outs.into_iter().map(|o| o.expect("every animal processed")).collect();
        let mut ok = true;
        let mut new_streaks: Vec<Vec<Streak>> = vec![Vec::new(); n];
        for i in 0..n {
            let o = obs_animal(inner, obs, i);
            let out = &outs[i];
            let op = opt(i);
            if !lenient {
                let pos_ok = match op.cap {
                    Cap::No => !out.captured && out.pos == (o.x, o.y),
                    Cap::AnimalPhase => out.captured,
                    Cap::ZkPhase => !out.captured && out.pos == op.m,
                };
                if !pos_ok || out.held.map(|k| k as u8) != o.held || !active_matches(&out.active, &o.active) {
                    ok = false;
                    break;
                }
            }
            let mut evs = out.events.clone();
            if op.cap == Cap::ZkPhase {
                evs.push(Ev::Capture);
            }
            let prev_score = g.animals[i].score;
            for s in &inner.animals[i].streak {
                let (score, mult, missed) = apply_events(&evs, prev_score, s.mult, s.missed, &inner.sp);
                if score == o.score {
                    push_streak(&mut new_streaks[i], Streak { mult, missed, w: s.w });
                }
            }
            if new_streaks[i].is_empty() {
                if !lenient {
                    ok = false;
                    break;
                }
                // Lenient: retry from "streak unknown", else give up on the streak.
                let full = full_streak_set(&inner.sp);
                for s in &full {
                    let (score, mult, missed) = apply_events(&evs, prev_score, s.mult, s.missed, &inner.sp);
                    if score == o.score {
                        push_streak(&mut new_streaks[i], Streak { mult, missed, w: s.w });
                    }
                }
                if new_streaks[i].is_empty() {
                    new_streaks[i] = full;
                }
            }
        }
        if !ok {
            continue;
        }
        // Cells: what the animal phase left, plus what spawning can add.
        let mut spawned_pu = 0usize;
        for (c, (&after, &seen)) in cells.iter().zip(&obs.cells).enumerate() {
            if after == seen {
                continue;
            }
            if after == cell::EMPTY && seen == cell::PELLET {
                let removed_now = outs.iter().any(|o| o.removed == Some(c as u32));
                if removed_now || occupied.contains(&c) {
                    ok = false;
                }
            } else if (after == cell::EMPTY || after == cell::PELLET)
                && (cell::POWER_PELLET..=cell::BIG_MOOSE_JUICE).contains(&seen)
            {
                spawned_pu += 1;
            } else {
                ok = false;
            }
            if !ok && !lenient {
                break;
            }
        }
        if spawned_pu > 1 {
            ok = false;
        }
        if !ok && !lenient {
            continue;
        }
        streak_mass += new_streaks.iter().map(|l| l.iter().map(|s| s.w).sum::<f64>()).product::<f64>();
        match &mut streaks {
            None => streaks = Some(new_streaks),
            Some(acc) => {
                for (list, add) in acc.iter_mut().zip(new_streaks) {
                    for s in add {
                        push_streak(list, s);
                    }
                }
            }
        }
        if first.is_none() {
            first = Some((outs, spawned_pu));
        }
    }
    let streaks = streaks?;
    let (outs, spawned_pu) = first?;

    // Zookeeper phase.
    let mut positions: Vec<(i32, i32)> = outs.iter().map(|o| o.pos).collect();
    let viable: Vec<bool> = (0..n).map(|i| obs_animal(inner, obs, i).viable).collect();
    let mut zk_caught = vec![false; n];
    let mut zk_hyps = Vec::with_capacity(zk_prev.len());
    let mut zk_exact = true;
    let mut zk_mass = 1.0f64;
    let retarget = shared.settings.ticks_between_zookeeper_retarget;
    for j in 0..zk_prev.len() {
        let view: Vec<AnimalView> = (0..n)
            .map(|i| AnimalView { x: positions[i].0, y: positions[i].1, viable: viable[i] })
            .collect();
        let to = zk_obs[j];
        let mut hs: Vec<(ZkState, f64)> = Vec::new();
        for &(h, w) in &inner.zks[j].hyps {
            work[3] += 1;
            let turn = zk_turn(shared, zk_prev[j], h, &view, retarget);
            if zk_move(shared, zk_prev[j], turn.dir) == to {
                push_hyp(&mut hs, turn.next, w);
            }
        }
        let mass: f64 = hs.iter().map(|h| h.1).sum();
        zk_mass *= if mass > 0.0 && mass.is_finite() { mass } else { 1e-9 };
        if hs.is_empty() {
            zk_exact = false;
            hs = widen_zk(shared, zk_prev[j], to, &view, retarget, &inner.zks[j].hyps);
        }
        normalize_hyps(&mut hs);
        zk_hyps.push(hs);
        for i in 0..n {
            if positions[i] == to {
                zk_caught[i] = true;
                positions[i] = spawn(i);
            }
        }
    }
    if !lenient && (0..n).any(|i| zk_caught[i] != (opt(i).cap == Cap::ZkPhase)) {
        return None;
    }
    let prior: f64 = combo.iter().enumerate().map(|(i, &c)| opts[i][c].w).product();
    let lik = (streak_mass / orders.len() as f64 * zk_mass).max(1e-300);
    let w = prior * lik;
    Some(Outcome { combo: combo.to_vec(), w, lik, zk_exact, streaks, outs, zk_hyps, zk_caught, spawned_pu })
}

fn apply(inner: &mut Inner, obs: &Observation, an: Analysis, a: Option<u8>, stats: &mut Stats, lenient: bool) {
    let t = obs.tick;
    let n = inner.base.animals.len();
    let me = inner.me;
    let prev_zk = inner.base.zookeepers.len();
    if an.outcomes.len() > 1 {
        stats.multi_scenario += 1;
    }
    if !an.outcomes[0].zk_exact {
        stats.zk_widened += 1;
        stats.note(format!("tick {t}: zookeeper hypotheses widened"));
    }
    let best = an
        .outcomes
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.w.total_cmp(&y.1.w))
        .map(|(k, _)| k)
        .unwrap_or(0);
    let chosen = an.outcomes[best].clone();

    // Evidence about our command's timing: prior and posterior probability that the command
    // we just sent ran on time.
    stats.own_fresh = None;
    if a.is_some() && !lenient {
        let prior_all: f64 = an.vars.iter().map(|v| v.w).sum();
        let prior_fresh: f64 = an.vars.iter().filter(|v| v.fresh).map(|v| v.w).sum();
        let (mut post_all, mut post_fresh) = (0.0, 0.0);
        for out in &an.outcomes {
            let opt = &an.opts[me][out.combo[me]];
            let others: f64 = (0..n).filter(|&i| i != me).map(|i| an.opts[i][out.combo[i]].w).product();
            for &v in &opt.vars {
                let w = an.vars[v].w * others * out.lik;
                post_all += w;
                if an.vars[v].fresh {
                    post_fresh += w;
                }
            }
        }
        if prior_all > 0.0 && post_all > 0.0 {
            stats.own_fresh = Some((prior_fresh / prior_all, post_fresh / post_all));
        }
    }

    // Our queue.
    let mut own: Vec<OwnHyp> = Vec::new();
    for out in &an.outcomes {
        let opt = &an.opts[me][out.combo[me]];
        let others: f64 = (0..n).filter(|&i| i != me).map(|i| an.opts[i][out.combo[i]].w).product();
        let captured = opt.cap != Cap::No;
        for &v in &opt.vars {
            let var = &an.vars[v];
            let mut h = OwnHyp {
                queue: if captured { Vec::new() } else { var.queue.clone() },
                last: if captured { None } else { var.last },
                w: var.w * others * out.lik,
            };
            if let Some(c) = var.append {
                h.queue.push(c);
            }
            if let Some(e) = own.iter_mut().find(|e| {
                e.queue.iter().map(|c| c.0).eq(h.queue.iter().map(|c| c.0)) && e.last.map(|c| c.0) == h.last.map(|c| c.0)
            }) {
                e.w += h.w;
            } else {
                own.push(h);
            }
        }
    }
    if own.is_empty() {
        // Lenient path with a synthesized option: restart the queue model from what we saw.
        stats.own_resyncs += 1;
        let o = obs_animal(inner, obs, me);
        let prev = &inner.base.animals[me];
        let captured = o.captured != prev.captured;
        let moved_dir = chosen_dir(&an, &chosen, me);
        let last = if captured {
            None
        } else if let Some(x) = a {
            Some((x, seq(t - 1, me)))
        } else if (o.x, o.y) != (prev.x, prev.y) {
            Some((moved_dir, seq(t - 1, me)))
        } else {
            inner.own.first().and_then(|h| h.last)
        };
        own.push(OwnHyp { queue: Vec::new(), last, w: 1.0 });
    }
    let total: f64 = own.iter().map(|h| h.w).sum();
    for h in &mut own {
        h.w = if total > 0.0 { h.w / total } else { 1.0 };
    }
    own.sort_by(|x, y| y.w.total_cmp(&x.w));
    own.retain(|h| h.w >= 1e-7);
    own.truncate(MAX_OWN_HYPS);
    if own.is_empty() {
        own.push(OwnHyp { queue: Vec::new(), last: None, w: 1.0 });
    }
    inner.own = own;

    // Animals.
    for i in 0..n {
        let opt = &an.opts[i][chosen.combo[i]];
        let out = &chosen.outs[i];
        let mut merged: Vec<Streak> = Vec::new();
        for o in &an.outcomes {
            let total: f64 = o.streaks[i].iter().map(|s| s.w).sum();
            if !(total > 0.0 && total.is_finite()) {
                continue;
            }
            for s in &o.streaks[i] {
                push_streak(&mut merged, Streak { w: s.w / total * o.w, ..*s });
            }
        }
        normalize_streaks(&mut merged);
        merged.retain(|s| s.w >= 1e-9);
        let b = &mut inner.animals[i];
        if !merged.is_empty() {
            if lenient && merged.len() > b.streak.len().max(1) {
                stats.streak_widened += 1;
            }
            b.streak = merged;
        }
        let inc = out.on_spawn as i32 + chosen.zk_caught[i] as i32;
        if an.outcomes.iter().any(|o| o.outs[i].on_spawn as i32 + o.zk_caught[i] as i32 != inc) {
            // E.g. a cloaked animal caught either by walking onto a zookeeper or by one
            // walking onto it: indistinguishable, but only the latter counts a tick in the cage.
            b.tos_exact = false;
        }
        b.ticks_on_spawn = b.ticks_on_spawn.wrapping_add(inc);
        if opt.activate {
            b.power_ups_used = b.power_ups_used.wrapping_add(1);
        }
        if an.outcomes.iter().any(|o| an.opts[i][o.combo[i]].activate != opt.activate) {
            b.puu_exact = false;
        }
        b.dir = opt.dir_after;
        let captured = opt.cap != Cap::No;
        if i == me {
            if a.is_some() && b.first_cmd_seq.is_none() {
                b.first_cmd_seq = Some(seq(t - 1, me));
            }
        } else {
            if captured {
                b.last_action = None;
            } else if opt.has_cmd {
                b.last_action = Some(if opt.use_item { action::USE_ITEM } else { opt.dir_after });
                b.last_seq = seq(t - 1, i);
            }
            if opt.has_cmd && b.first_cmd_seq.is_none() {
                b.first_cmd_seq = Some(seq(t - 1, i));
            }
        }
    }

    // Zookeepers.
    for j in 0..prev_zk {
        let mut merged: Vec<(ZkState, f64)> = Vec::new();
        for o in &an.outcomes {
            for &(h, w) in &o.zk_hyps[j] {
                push_hyp(&mut merged, h, w * o.w);
            }
        }
        normalize_hyps(&mut merged);
        let from = (inner.base.zookeepers[j].x, inner.base.zookeepers[j].y);
        let to = (obs.zookeepers[j].x, obs.zookeepers[j].y);
        let z = &mut inner.zks[j];
        if !merged.is_empty() {
            z.hyps = merged;
        }
        z.dir = zk_move_dir(from, to).unwrap_or(dir::IDLE);
    }
    inner.zks.truncate(prev_zk);
    for _ in prev_zk..obs.zookeepers.len() {
        inner.zks.push(ZkBelief {
            hyps: vec![(ZkState { target: None, counter: 0 }, 1.0)],
            dir: dir::IDLE,
            spawned: t,
        });
    }

    // Respawns.
    let eaten_now: Vec<u32> = chosen.outs.iter().filter_map(|o| o.ate_pellet).collect();
    update_respawns(inner, obs, &eaten_now, true);

    rebuild(inner, obs);

    // Timers.
    let pu_spawned = chosen.spawned_pu > 0;
    let fail = if !pu_spawned && inner.pu.attempt_prob() > 1e-9 { fail_prob(&inner.base) } else { 0.0 };
    if !inner.pu.step(Some(pu_spawned), fail) {
        stats.note(format!("tick {t}: power-up timer belief reset"));
    }
    inner.ob.step(None, 0.0);
    if (prev_zk as i64) < inner.base.shared.settings.zookeepers.max as i64
        && !inner.zt.step(Some(obs.zookeepers.len() > prev_zk), 0.0)
    {
        stats.note(format!("tick {t}: zookeeper timer belief reset"));
    }
    set_timers(inner);
}

fn chosen_dir(an: &Analysis, chosen: &Outcome, i: usize) -> u8 {
    an.opts[i][chosen.combo[i]].dir_after
}

/// Tracks eaten pellets: new ones, resolved ones (the pellet is back), and "not back in this
/// tick" evidence for the rest.
fn update_respawns(inner: &mut Inner, obs: &Observation, eaten_now: &[u32], exact: bool) {
    let t = obs.tick;
    let occupied: Vec<usize> = obs.animals.iter().map(|o| (o.y * obs.width + o.x) as usize).collect();
    let mut k = 0;
    while k < inner.eaten.len() {
        let c = inner.eaten[k].cell as usize;
        if obs.cells[c] == cell::PELLET {
            let e = inner.eaten.swap_remove(k);
            if e.exact {
                if let Some(m) = e.median_future(t - 1) {
                    inner.respawn_err_sum += (m - t).abs() as f64;
                    inner.respawn_err_n += 1;
                }
            }
            continue;
        }
        let blocked = obs.cells[c] != cell::EMPTY || occupied.contains(&c);
        inner.eaten[k].observe_absent(t, blocked);
        k += 1;
    }
    inner.eaten.retain(|e| !e.expired(t));
    for &c in eaten_now {
        inner.eaten.retain(|e| e.cell != c);
        let e = if exact {
            Eaten::exact(c, t, &inner.respawn_prior)
        } else {
            Eaten::uncertain(c, (t - 1).max(1), t, &inner.respawn_prior)
        };
        inner.eaten.push(e);
    }
}

/// Probability that a power-up spawn search right now gives up without finding a cell.
fn fail_prob(g: &Game) -> f64 {
    let s = g.shared.spawn_cells.len();
    if s == 0 {
        return 1.0;
    }
    let v = g.valid_spawn_cells(false).len();
    (1.0 - v as f64 / s as f64).powf(SEARCH_DRAWS)
}

fn set_timers(inner: &mut Inner) {
    inner.base.ticks_until_powerup = inner.pu.median();
    inner.base.ticks_until_obstacle = inner.ob.median();
    inner.base.ticks_until_zookeeper = inner.zt.median();
}

/// Writes the observation and the point estimate of every belief into `inner.base`.
pub(crate) fn rebuild(inner: &mut Inner, obs: &Observation) {
    let n = inner.base.animals.len();
    let now = obs.tick;
    let g = &mut inner.base;
    g.tick = now;
    g.cells.copy_from_slice(&obs.cells);
    g.pellet_count = g.cells.iter().filter(|&&c| c == cell::PELLET).count() as u32;
    for i in 0..n {
        let o = &obs.animals[inner.inv[i]];
        let b = &inner.animals[i];
        let a = &mut g.animals[i];
        a.x = o.x;
        a.y = o.y;
        a.score = o.score;
        a.captured = o.captured;
        a.distance = o.distance;
        a.viable = o.viable;
        a.held = o.held.and_then(PowerUpType::from_index);
        a.active = o.active.and_then(|p| {
            PowerUpType::from_index(p.kind).map(|kind| ActivePowerUp { kind, ticks_remaining: p.ticks, value: p.value })
        });
        a.dir = b.dir;
        a.ticks_on_spawn = b.ticks_on_spawn;
        a.power_ups_used = b.power_ups_used;
        let s = best_streak(&b.streak);
        a.streak_mult = s.mult;
        a.streak_missed = s.missed;
        a.first_cmd_seq = b.first_cmd_seq;
        if i == inner.me {
            if let Some(h) = inner.own.first() {
                set_own_queue(a, h);
            }
        } else {
            a.queue.clear();
            a.last_cmd = b.last_action.map(|x| command(x, b.last_seq));
        }
    }
    g.zookeepers = obs
        .zookeepers
        .iter()
        .enumerate()
        .map(|(j, z)| {
            let (h, d) = match inner.zks.get(j) {
                Some(b) => (best_hyp(&b.hyps), b.dir),
                None => (ZkState { target: None, counter: 0 }, dir::IDLE),
            };
            Zookeeper { x: z.x, y: z.y, dir: d, target: h.target.filter(|&t| t < n), ticks_since_target: h.counter }
        })
        .collect();
    let mut respawn = Vec::with_capacity(inner.eaten.len());
    for e in &inner.eaten {
        // A power-up lying on the cell does not remove the entry: the engine drops it only
        // if the cell is still occupied at its tick.
        if obs.cells[e.cell as usize] == cell::PELLET || e.alive(now) < 0.5 {
            continue;
        }
        if let Some(tick) = e.median_future(now) {
            respawn.push((tick, e.cell));
        }
    }
    set_respawn(g, respawn);
    g.next_seq = seq(now, 0);
    g.game_over = false;
    g.events = 0;
    g.search_cap = DEFAULT_SEARCH_CAP;
}

// ---- gaps -------------------------------------------------------------------------------------

/// Most action combinations (paths of all animals) a bridge enumerates.
const MAX_BRIDGE_COMBOS: usize = 400;
/// Most two-tick engine simulations a bridge runs.
const MAX_BRIDGE_SIMS: usize = 2000;
/// Most simulated intermediate states a bridge replays the inference through.
const MAX_BRIDGE_TRIALS: usize = 6;

/// Two-tick action candidates of an opponent (`None` = no new command: the engine repeats the
/// last one): those whose movement reproduces the observed end cell and distance, with the
/// observed number of captures placed in either tick (a capture teleports to the cage and
/// clears the queue; nobody is caught in their cage), one per distinct combination of visited
/// cells, `UseItem` tick and capture ticks.
fn bridge_paths(
    shared: &Shared,
    prev: &Animal,
    o: &ObsAnimal,
    zk_before: &[(i32, i32)],
    zk_after: &[(i32, i32)],
) -> Vec<[Option<u8>; 2]> {
    // A capture in the first tick happens where a zookeeper stood before it or after its move
    // (within one step of its earlier cell), one in the second tick within one step of a
    // zookeeper's observed cell; a zookeeper that appears in between starts on its spawn.
    let near = |zks: &[(i32, i32)], m: (i32, i32)| zks.iter().any(|&z| manhattan(z, m) <= 1);
    let actions: [Option<u8>; 6] = [
        None,
        Some(dir::UP),
        Some(dir::DOWN),
        Some(dir::LEFT),
        Some(dir::RIGHT),
        Some(action::USE_ITEM),
    ];
    let spawn = (prev.spawn_x, prev.spawn_y);
    let ddist = o.distance.wrapping_sub(prev.distance);
    let patterns: &[[bool; 2]] = match o.captured.wrapping_sub(prev.captured) {
        0 => &[[false, false]],
        1 => &[[true, false], [false, true]],
        2 => &[[true, true]],
        _ => &[],
    };
    let mut seen: Vec<((i32, i32), (i32, i32), u8, [bool; 2])> = Vec::new();
    let mut out = Vec::new();
    for &a1 in &actions {
        for &a2 in &actions {
            let mut keep = false;
            for &pattern in patterns {
                let mut pos = (prev.x, prev.y);
                let mut d = prev.dir;
                let mut last = prev.last_cmd.map(|c| c.action);
                let mut use_at = 0u8;
                let mut moves = 0;
                let mut cells = [(0, 0); 2];
                let mut valid = true;
                for (k, a) in [a1, a2].into_iter().enumerate() {
                    let exec = a.or(last);
                    if a.is_some() {
                        last = a;
                    }
                    match exec {
                        Some(action::USE_ITEM) => {
                            if use_at == 0 {
                                use_at = k as u8 + 1;
                            }
                        }
                        Some(x @ 1..=4) => d = x,
                        _ => {}
                    }
                    if exec.is_some() {
                        let next = animal_move(shared, pos, d);
                        if next != pos {
                            moves += 1;
                        }
                        pos = next;
                    }
                    cells[k] = pos;
                    if pattern[k] {
                        let zks = if k == 0 { zk_before } else { zk_after };
                        if pos == spawn || !(near(zks, pos) || (k == 0 && manhattan(shared.zookeeper_spawn, pos) <= 1)) {
                            valid = false;
                        }
                        pos = spawn;
                        last = None;
                    }
                }
                if !valid || pos != (o.x, o.y) || moves != ddist {
                    continue;
                }
                let key = (cells[0], cells[1], use_at, pattern);
                if !seen.contains(&key) {
                    seen.push(key);
                    keep = true;
                }
            }
            if keep {
                out.push([a1, a2]);
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fit {
    Exact,
    /// Everything but some scores and pellet cells agrees: a pellet that respawned in the
    /// missing tick, or the order of the commands, can fix it.
    Scores,
    No,
}

/// How well the simulated end state `g` reproduces the observation (cells: up to pellet
/// respawns and power-up spawns in the last tick, which the simulation leaves out). Also
/// returns the animals whose score differs.
fn bridge_fit(inner: &Inner, g: &Game, obs: &Observation) -> (Fit, Vec<usize>) {
    if g.zookeepers.len() != obs.zookeepers.len()
        || g.zookeepers.iter().zip(&obs.zookeepers).any(|(z, o)| z.x != o.x || z.y != o.y)
    {
        return (Fit::No, Vec::new());
    }
    let mut scores = Vec::new();
    for (k, o) in obs.animals.iter().enumerate() {
        let i = inner.reg[k];
        let a = &g.animals[i];
        let same = a.x == o.x
            && a.y == o.y
            && a.captured == o.captured
            && a.distance == o.distance
            && a.viable == o.viable
            && a.held.map(|h| h as u8) == o.held
            && active_matches(&a.active, &o.active);
        if !same {
            return (Fit::No, Vec::new());
        }
        if a.score != o.score {
            scores.push(i);
        }
    }
    let mut pellets_differ = false;
    for (&s, &t) in g.cells.iter().zip(&obs.cells) {
        let ok = s == t
            || (s == cell::EMPTY && t == cell::PELLET)
            || ((s == cell::EMPTY || s == cell::PELLET) && (cell::POWER_PELLET..=cell::BIG_MOOSE_JUICE).contains(&t));
        if !ok {
            if s == cell::PELLET && t == cell::EMPTY {
                pellets_differ = true;
            } else {
                return (Fit::No, Vec::new());
            }
        }
    }
    if scores.is_empty() && !pellets_differ {
        (Fit::Exact, scores)
    } else {
        (Fit::Scores, scores)
    }
}

/// Debug description of what differs between a simulated end state and the observation.
fn bridge_mismatch(inner: &Inner, g: &Game, obs: &Observation) -> String {
    let mut why = Vec::new();
    for (k, o) in obs.animals.iter().enumerate() {
        let i = inner.reg[k];
        let a = &g.animals[i];
        if (a.x, a.y, a.score, a.captured, a.distance, a.viable) != (o.x, o.y, o.score, o.captured, o.distance, o.viable)
            || a.held.map(|h| h as u8) != o.held
            || !active_matches(&a.active, &o.active)
        {
            why.push(format!(
                "animal {i}: sim ({},{}) s{} c{} d{} v{} h{:?} a{:?} | obs ({},{}) s{} c{} d{} v{} h{:?} a{:?}",
                a.x, a.y, a.score, a.captured, a.distance, a.viable, a.held, a.active.map(|x| (x.kind, x.ticks_remaining)),
                o.x, o.y, o.score, o.captured, o.distance, o.viable, o.held, o.active.map(|x| (x.kind, x.ticks))
            ));
        }
    }
    for (j, z) in g.zookeepers.iter().enumerate() {
        match obs.zookeepers.get(j) {
            Some(o) if (o.x, o.y) == (z.x, z.y) => {}
            Some(o) => why.push(format!("zookeeper {j}: sim ({},{}) obs ({},{})", z.x, z.y, o.x, o.y)),
            None => why.push(format!("zookeeper {j}: only in the simulation")),
        }
    }
    for (c, (&sc, &tc)) in g.cells.iter().zip(&obs.cells).enumerate() {
        let ok = sc == tc || (sc == cell::EMPTY && tc == cell::PELLET) || ((sc == cell::EMPTY || sc == cell::PELLET) && (5..=8).contains(&tc));
        if !ok {
            why.push(format!("cell {:?}: sim {sc} obs {tc}", g.shared.coords(c)));
        }
    }
    why.join("; ")
}

/// The observation the bot would have received after the simulated tick `g`.
fn virtual_observation(inner: &Inner, g: &Game, template: &Observation) -> Observation {
    let mut v = template.clone();
    v.tick = g.tick;
    v.cells.clone_from(&g.cells);
    for (k, o) in v.animals.iter_mut().enumerate() {
        let a = &g.animals[inner.reg[k]];
        o.x = a.x;
        o.y = a.y;
        o.score = a.score;
        o.captured = a.captured;
        o.distance = a.distance;
        o.viable = a.viable;
        o.held = a.held.map(|h| h as u8);
        o.active = a.active.map(|p| ObsActive { kind: p.kind as u8, ticks: p.ticks_remaining, value: p.value });
    }
    v.zookeepers.truncate(g.zookeepers.len());
    for (z, o) in g.zookeepers.iter().zip(v.zookeepers.iter_mut()) {
        o.x = z.x;
        o.y = z.y;
    }
    v
}

/// One simulated way through the missing tick.
struct BridgeCase<'a> {
    late: bool,
    spawn_at: i32,
    acts: &'a [[Option<u8>; 2]],
    orders: [&'a [usize]; 2],
    /// Cells where a pellet respawned in the missing tick.
    respawned: &'a [usize],
}

/// Runs the two ticks from `template` (spawning of power-ups, obstacles and pellets disabled):
/// returns the states after the missing tick and after the observed one.
fn bridge_sim(template: &Game, me: usize, a: Option<u8>, case: &BridgeCase) -> (Game, Game) {
    let mut g = template.clone();
    g.ticks_until_zookeeper = if case.spawn_at == 0 { i32::MAX / 2 } else { case.spawn_at };
    for &i in case.orders[0] {
        if i == me {
            if let (Some(x), false) = (a, case.late) {
                g.enqueue(me, x);
            }
        } else if let Some(x) = case.acts[i][0] {
            g.enqueue(i, x);
        }
    }
    g.tick();
    if let (Some(x), true) = (a, case.late) {
        g.enqueue(me, x);
    }
    for &c in case.respawned {
        if g.cells[c] == cell::EMPTY {
            g.cells[c] = cell::PELLET;
            g.pellet_count += 1;
        }
    }
    let mid = g.clone();
    for &i in case.orders[1] {
        if i != me {
            if let Some(x) = case.acts[i][1] {
                g.enqueue(i, x);
            }
        }
    }
    g.tick();
    (mid, g)
}

/// Orders of `base` in which the elements of `movers` take each other's places (all
/// permutations among themselves), `base` itself first.
fn order_variants(base: &[usize], movers: &[usize]) -> Vec<Vec<usize>> {
    let slots: Vec<usize> = base.iter().enumerate().filter(|(_, x)| movers.contains(x)).map(|(k, _)| k).collect();
    let members: Vec<usize> = slots.iter().map(|&k| base[k]).collect();
    let mut out = vec![base.to_vec()];
    if members.len() < 2 || members.len() > 3 {
        return out;
    }
    for perm in permutations(&members) {
        if perm == members {
            continue;
        }
        let mut o = base.to_vec();
        for (&k, &x) in slots.iter().zip(&perm) {
            o[k] = x;
        }
        out.push(o);
    }
    out
}

/// One missing state (`obs.tick == previous + 2`): simulates the two ticks with the engine from
/// the point estimate for every combination of the animals' possible actions (ours: the reply
/// applied on time or late), including pellets that respawned in the missing tick and other
/// command orders where scores demand it, and replays the regular per-tick inference through
/// the first simulated intermediate state that explains the observation without any doubt.
/// Returns false (and changes nothing) if no simulation fits.
pub(crate) fn bridge(inner: &mut Inner, obs: &Observation, a: Option<u8>, p_late: f64, stats: &mut Stats) -> bool {
    let debug = std::env::var_os("ZS_DEBUG_BRIDGE").is_some();
    let g0 = inner.base.clone();
    let shared = g0.shared.clone();
    let n = g0.animals.len();
    let me = inner.me;
    let t1 = g0.tick + 1;
    let new_zk = obs.zookeepers.len() as i64 - g0.zookeepers.len() as i64;
    if !(0..=1).contains(&new_zk) {
        return false;
    }
    let mut cands: Vec<Vec<[Option<u8>; 2]>> = Vec::with_capacity(n);
    for i in 0..n {
        if i == me {
            cands.push(vec![[None, None]]);
            continue;
        }
        let zk_before: Vec<(i32, i32)> = g0.zookeepers.iter().map(|z| (z.x, z.y)).collect();
        let zk_after: Vec<(i32, i32)> = obs.zookeepers.iter().map(|z| (z.x, z.y)).collect();
        let list = bridge_paths(&shared, &g0.animals[i], obs_animal(inner, obs, i), &zk_before, &zk_after);
        if list.is_empty() {
            if debug {
                eprintln!("BRIDGE tick {}: no path for animal {i}", obs.tick);
            }
            return false;
        }
        cands.push(list);
    }
    let own_late: Vec<bool> = if a.is_some() { vec![false, true] } else { vec![false] };
    let zk_spawn: Vec<i32> = if new_zk == 1 { vec![1, 2] } else { vec![0] };
    let combos = cands.iter().map(|c| c.len()).product::<usize>() * own_late.len() * zk_spawn.len();
    if combos > MAX_BRIDGE_COMBOS {
        stats.note(format!("tick {}: gap bridge skipped ({combos} combinations)", obs.tick));
        if debug {
            let sizes: Vec<usize> = cands.iter().map(|c| c.len()).collect();
            eprintln!("BRIDGE tick {}: too many combinations ({combos}, per animal {sizes:?})", obs.tick);
        }
        return false;
    }
    let mut template = g0.clone();
    template.respawn.clear();
    let mut may_respawn = vec![false; g0.cells.len()];
    for e in &inner.eaten {
        if t1 >= e.lo && t1 <= e.hi() && e.w[(t1 - e.lo) as usize] > 0.0 {
            may_respawn[e.cell as usize] = true;
        }
    }
    template.ticks_until_powerup = i32::MAX / 2;
    template.ticks_until_obstacle = i32::MAX / 2;
    template.rng = zooscape::engine::dotnet_random::DotNetRandom::new(observation_seed(&g0));
    let base_order: Vec<usize> = std::iter::once(me).chain((0..n).filter(|&i| i != me)).collect();
    let mut sims = 0usize;
    let mut trials = 0usize;
    let mut pick = vec![0usize; n];
    let try_trial = |mid: &Game, inner: &mut Inner, stats: &mut Stats, trials: &mut usize| -> Option<bool> {
        *trials += 1;
        let v = virtual_observation(inner, mid, obs);
        let mut trial = inner.clone();
        let mut st = Stats::default();
        step(&mut trial, &v, a, p_late, &mut st);
        if st.resyncs == 0 && st.zk_widened == 0 {
            step(&mut trial, obs, None, p_late, &mut st);
            if st.resyncs == 0 && st.zk_widened == 0 {
                stats.multi_scenario += st.multi_scenario;
                // The first scenario that fits is taken: when and how an animal was caught,
                // or when it left its cage, inside the gap may differ from the truth.
                for i in 0..n {
                    let pa = &inner.base.animals[i];
                    let o = obs_animal(inner, obs, i);
                    if gap_tos_uncertain(pa, o, 2) {
                        trial.animals[i].tos_exact = false;
                    }
                    // Other paths may have eaten at other ticks: keep the streaks any
                    // eat/cool sequence explains (weighted below the simulated one).
                    for st in gap_streaks(inner, &inner.animals[i].streak, pa, o, 2) {
                        let list = &mut trial.animals[i].streak;
                        if !list.iter().any(|x| x.mult.to_bits() == st.mult.to_bits() && x.missed == st.missed) {
                            list.push(Streak { w: 0.25 * st.w, ..st });
                        }
                    }
                    normalize_streaks(&mut trial.animals[i].streak);
                }
                *inner = trial;
                return Some(true);
            }
        }
        if debug {
            eprintln!("BRIDGE tick {}: replay failed: {:?}", obs.tick, st.notes);
        }
        (*trials >= MAX_BRIDGE_TRIALS).then_some(false)
    };
    for &late in &own_late {
        for &spawn_at in &zk_spawn {
            loop {
                let acts: Vec<[Option<u8>; 2]> = (0..n).map(|i| cands[i][pick[i]]).collect();
                let case = BridgeCase { late, spawn_at, acts: &acts, orders: [&base_order, &base_order], respawned: &[] };
                let (mid, end) = bridge_sim(&template, me, a, &case);
                sims += 1;
                let (fit, movers) = bridge_fit(inner, &end, obs);
                if debug && sims <= 3 && fit != Fit::Exact {
                    eprintln!("BRIDGE tick {} sim {sims} {:?}: {}", obs.tick, fit, bridge_mismatch(inner, &end, obs));
                }
                if fit == Fit::Exact {
                    if let Some(done) = try_trial(&mid, inner, stats, &mut trials) {
                        return done;
                    }
                } else if fit == Fit::Scores {
                    // Respawned pellets an animal ate or scavenged in the observed tick.
                    let mut spots: Vec<usize> = Vec::new();
                    for c in 0..mid.cells.len() {
                        if mid.cells[c] != cell::EMPTY
                            || !(obs.cells[c] == cell::EMPTY || obs.cells[c] == cell::PELLET)
                            || mid.animals.iter().any(|x| shared.index(x.x, x.y) == c)
                        {
                            continue;
                        }
                        let (x, y) = shared.coords(c);
                        // An animal's cell, or its scavenger box (active during the observed
                        // tick: at its start or after an activation in it).
                        let near = end.animals.iter().zip(&mid.animals).any(|(q, before)| {
                            let reach = [q.active, before.active]
                                .iter()
                                .flatten()
                                .filter(|act| act.kind == PowerUpType::Scavenger)
                                .map(|act| act.value as i32)
                                .max();
                            (q.x, q.y) == (x, y)
                                || matches!(reach, Some(r) if (q.x - x).abs() <= r && (q.y - y).abs() <= r)
                        });
                        if near && may_respawn[c] {
                            spots.push(c);
                        }
                    }
                    // Pellets seen again in the observed tick certainly respawned in one of
                    // the two ticks: try those first.
                    spots.sort_by_key(|&c| obs.cells[c] != cell::PELLET);
                    spots.truncate(8);
                    if debug && sims <= 3 {
                        let ends: Vec<String> = movers
                            .iter()
                            .map(|&i| {
                                let q = &end.animals[i];
                                let c = shared.index(q.x, q.y);
                                let m = &mid.animals[i];
                                let z = &g0.animals[i];
                                let cm = shared.index(m.x, m.y);
                                format!("animal {i} T ({},{}) s{} mid ({},{}) s{} [g0 cell {} mid cell {}] end ({},{}) s{} [g0 cell {} mid cell {} end cell {}] acts {:?} | obs cell {} may_respawn {} entries {}",
                                    z.x, z.y, z.score, m.x, m.y, m.score, g0.cells[cm], mid.cells[cm], q.x, q.y, q.score, g0.cells[c], mid.cells[c], end.cells[c], acts[i], obs.cells[c], may_respawn[c],
                                    inner.eaten.iter().filter(|e| e.cell as usize == c).map(|e| format!("[{}..{}]", e.lo, e.hi())).collect::<String>())
                            })
                            .collect();
                        eprintln!("BRIDGE tick {} spots {:?} movers {:?}: {}", obs.tick, spots.iter().map(|&c| shared.coords(c)).collect::<Vec<_>>(), movers, ends.join("; "));
                    }
                    let mut respawn_sets: Vec<Vec<usize>> = vec![Vec::new()];
                    for (k, &c) in spots.iter().enumerate() {
                        respawn_sets.push(vec![c]);
                        for &d in &spots[k + 1..] {
                            respawn_sets.push(vec![c, d]);
                        }
                    }
                    let mut movers = movers;
                    for &i in movers.clone().iter() {
                        let q = &end.animals[i];
                        let reach = [q.active, mid.animals[i].active]
                            .iter()
                            .flatten()
                            .filter(|act| act.kind == PowerUpType::Scavenger)
                            .map(|act| act.value as i32)
                            .max()
                            .unwrap_or(0);
                        for (j, r) in end.animals.iter().enumerate() {
                            if j != i && !movers.contains(&j) && (r.x - q.x).abs() <= reach.max(1) && (r.y - q.y).abs() <= reach.max(1) {
                                movers.push(j);
                            }
                        }
                    }
                    movers.truncate(3);
                    let orders = order_variants(&base_order, &movers);
                    'variants: for set in &respawn_sets {
                        for o1 in &orders {
                            for o2 in &orders {
                                if set.is_empty() && o1 == &base_order && o2 == &base_order {
                                    continue;
                                }
                                if sims >= MAX_BRIDGE_SIMS {
                                    break 'variants;
                                }
                                let case = BridgeCase { late, spawn_at, acts: &acts, orders: [o1, o2], respawned: set };
                                let (mid, end) = bridge_sim(&template, me, a, &case);
                                sims += 1;
                                if bridge_fit(inner, &end, obs).0 == Fit::Exact {
                                    if let Some(done) = try_trial(&mid, inner, stats, &mut trials) {
                                        return done;
                                    }
                                    break 'variants;
                                }
                            }
                        }
                    }
                }
                if sims >= MAX_BRIDGE_SIMS {
                    if debug {
                        eprintln!("BRIDGE tick {}: simulation budget exhausted", obs.tick);
                    }
                    return false;
                }
                let mut k = 0;
                while k < n {
                    pick[k] += 1;
                    if pick[k] < cands[k].len() {
                        break;
                    }
                    pick[k] = 0;
                    k += 1;
                }
                if k == n {
                    break;
                }
            }
        }
    }
    if debug {
        eprintln!("BRIDGE tick {} no simulation matched ({combos} combinations, {sims} sims, {trials} trials)", obs.tick);
        for i in 0..n {
            let o = obs_animal(inner, obs, i);
            let p = &g0.animals[i];
            eprintln!(
                "   animal {i}{}: ({},{}) -> ({},{}) score {} -> {} cap {} -> {} dist {} -> {} held {:?} -> {:?} active {:?} -> {:?} cands {}",
                if i == me { " (me)" } else { "" },
                p.x, p.y, o.x, o.y, p.score, o.score, p.captured, o.captured, p.distance, o.distance,
                p.held, o.held, p.active.map(|a| (a.kind, a.ticks_remaining)), o.active.map(|a| (a.kind, a.ticks)), cands[i].len()
            );
        }
    }
    false
}

/// One or more published states were not received: the observable part is copied, hidden
/// parts that may have changed in between are widened (they re-converge on later ticks).
pub(crate) fn gap_step(inner: &mut Inner, obs: &Observation, a: Option<u8>, stats: &mut Stats) {
    let prev = inner.base.clone();
    let shared = prev.shared.clone();
    let t = obs.tick;
    let span = t - prev.tick;
    let n = prev.animals.len();
    let me = inner.me;
    let retarget = shared.settings.ticks_between_zookeeper_retarget.max(1);
    stats.note(format!("ticks {}..{} not observed", prev.tick + 1, t - 1));
    let full = full_streak_set(&inner.sp);
    for i in 0..n {
        let o = obs_animal(inner, obs, i).clone();
        let pa = &prev.animals[i];
        let spawn = (pa.spawn_x, pa.spawn_y);
        let p = (pa.x, pa.y);
        let q = (o.x, o.y);
        let captured = o.captured != pa.captured;
        let moved = o.distance != pa.distance;
        let caged_throughout = !moved && !captured && p == spawn && q == spawn && o.score == pa.score;
        let gap_next = gap_streaks(inner, &inner.animals[i].streak, pa, &o, span);
        let b = &mut inner.animals[i];
        if !caged_throughout && (pa.active.is_some() || p != spawn || q != spawn || o.score != pa.score) {
            // Off the cage at both ends without a capture: off the cage throughout, so every
            // tick either ate a pellet or cooled down; try all such sequences on the known
            // hypotheses (no power-ups involved, short gaps only).
            let mut next = gap_next;
            if next.is_empty() {
                b.streak = full.clone();
                stats.streak_widened += 1;
            } else {
                normalize_streaks(&mut next);
                b.streak = next;
            }
        }
        // Ticks on the cage: the ticks without a move, if the animal was caged at some point
        // (exact when it stayed or left at once; a zookeeper-phase capture adds one more).
        let still = span - o.distance.wrapping_sub(pa.distance).clamp(0, span);
        if caged_throughout {
            b.ticks_on_spawn += span;
        } else if p == spawn || q == spawn || captured {
            b.ticks_on_spawn += still;
            if captured || q == spawn || still > 0 {
                b.tos_exact = false;
            }
        }
        let (uses, sure) = gap_activations(&shared, pa, &o, span);
        b.power_ups_used += uses;
        if !sure {
            b.puu_exact = false;
        }
        if i == me {
            // Our last command was repeated through the gap: it set the direction.
            let last = a.or_else(|| inner.own.first().and_then(|h| h.last).map(|c| c.0));
            if let Some(d @ 1..=4) = last {
                b.dir = d;
            } else if moved && !captured && q != p {
                b.dir = guess_dir(&shared, p, q, b.dir);
            }
        } else if moved && !captured && q != p {
            b.dir = guess_dir(&shared, p, q, b.dir);
        }
        if i != me {
            if captured && q == spawn {
                b.last_action = None;
            } else if moved || q != spawn {
                b.last_action = Some(b.dir);
                b.last_seq = seq(t - 1, i);
                if b.first_cmd_seq.is_none() {
                    b.first_cmd_seq = Some(seq(prev.tick, i));
                }
            }
        }
    }
    let me_o = obs_animal(inner, obs, me);
    let captured = me_o.captured != prev.animals[me].captured;
    let last = if captured {
        None
    } else {
        a.map(|x| (x, seq(prev.tick, me))).or_else(|| inner.own.first().and_then(|h| h.last))
    };
    inner.own = vec![OwnHyp { queue: Vec::new(), last, w: 1.0 }];
    if a.is_some() && inner.animals[me].first_cmd_seq.is_none() {
        inner.animals[me].first_cmd_seq = Some(seq(prev.tick, me));
    }

    let targets: Vec<Option<usize>> = std::iter::once(None).chain((0..n).map(Some)).collect();
    let prev_count = prev.zookeepers.len().min(inner.zks.len());
    for j in 0..prev_count {
        let from = (prev.zookeepers[j].x, prev.zookeepers[j].y);
        let to = (obs.zookeepers[j].x, obs.zookeepers[j].y);
        let delta = manhattan(from, to);
        let moves: Vec<i32> = (delta..=span).step_by(2).collect();
        let mut hs = Vec::new();
        let old = inner.zks[j].hyps.clone();
        let k = (moves.len().max(1) * targets.len()) as f64;
        for (h, w) in old {
            for &m in &moves {
                for &target in &targets {
                    // Keeping the target is far more likely than any particular switch.
                    let keep = if target == h.target { 20.0 } else { 1.0 };
                    push_hyp(&mut hs, ZkState { target, counter: (h.counter + m).rem_euclid(retarget) }, keep * w / k);
                }
            }
        }
        if hs.is_empty() {
            hs = all_zk_hyps(n, retarget);
        }
        normalize_hyps(&mut hs);
        inner.zks[j].hyps = hs;
        inner.zks[j].dir = zk_move_dir(from, to).unwrap_or_else(|| {
            // Direction of the last step towards `to` (a guess).
            let (dx, dy) = (to.0 - from.0, to.1 - from.1);
            if dx.abs() >= dy.abs() {
                if dx > 0 { dir::RIGHT } else { dir::LEFT }
            } else if dy > 0 {
                dir::DOWN
            } else {
                dir::UP
            }
        });
    }
    inner.zks.truncate(prev_count);
    for j in prev_count..obs.zookeepers.len() {
        let to = (obs.zookeepers[j].x, obs.zookeepers[j].y);
        let delta = manhattan(shared.zookeeper_spawn, to);
        let mut hs = Vec::new();
        for m in (delta..span.max(delta + 1)).step_by(2) {
            for &target in &targets {
                push_hyp(&mut hs, ZkState { target, counter: m.rem_euclid(retarget) }, 1.0);
            }
        }
        normalize_hyps(&mut hs);
        inner.zks.push(ZkBelief {
            hyps: hs,
            dir: if delta == 0 { dir::IDLE } else { zk_move_dir(shared.zookeeper_spawn, to).unwrap_or(dir::IDLE) },
            spawned: t - span / 2,
        });
    }
    stats.zk_widened += 1;

    // Pellets eaten somewhere in the gap.
    let eaten_now: Vec<u32> = (0..obs.cells.len())
        .filter(|&c| prev.cells[c] == cell::PELLET && obs.cells[c] == cell::EMPTY)
        .map(|c| c as u32)
        .collect();
    let t0 = prev.tick + 1;
    {
        let occupied: Vec<usize> = obs.animals.iter().map(|o| (o.y * obs.width + o.x) as usize).collect();
        let mut k = 0;
        while k < inner.eaten.len() {
            let c = inner.eaten[k].cell as usize;
            if obs.cells[c] == cell::PELLET {
                inner.eaten.swap_remove(k);
                continue;
            }
            let blocked = obs.cells[c] != cell::EMPTY || occupied.contains(&c);
            inner.eaten[k].observe_absent(t, blocked);
            k += 1;
        }
        inner.eaten.retain(|e| !e.expired(t));
        for &c in &eaten_now {
            inner.eaten.retain(|e| e.cell != c);
            inner.eaten.push(Eaten::uncertain(c, t0, t, &inner.respawn_prior));
        }
    }

    rebuild(inner, obs);

    let new_items = (0..obs.cells.len()).any(|c| {
        (cell::POWER_PELLET..=cell::BIG_MOOSE_JUICE).contains(&obs.cells[c])
            && !(cell::POWER_PELLET..=cell::BIG_MOOSE_JUICE).contains(&prev.cells[c])
    });
    let fail = fail_prob(&inner.base);
    for _ in 1..span {
        inner.pu.step(Some(false), fail);
        inner.ob.step(None, 0.0);
    }
    inner.pu.step(Some(new_items), fail);
    inner.ob.step(None, 0.0);
    if (prev_count as i64) < shared.settings.zookeepers.max as i64 {
        let spawned = obs.zookeepers.len() > prev_count;
        for _ in 1..span {
            inner.zt.step(Some(false), 0.0);
        }
        inner.zt.step(Some(spawned), 0.0);
    }
    set_timers(inner);
}
