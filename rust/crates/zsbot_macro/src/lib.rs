//! MCTS over macro-actions on the exact simulator (`macro` bot).
//!
//! Every tick: the tracker ([`zstracker::Tracker`]) turns the observation stream into a full
//! engine state; a tree search over *macro-actions* ([`search`]) plans on the exact engine
//! from there (opponents follow a target-seeking model, zookeepers/scoring/streaks are the
//! engine's own), and the first step of the best macro is sent after a short exact safety
//! check ([`safety`]). See `search.rs` for the macros and the tree, `sim.rs` for the policies
//! and the leaf value.
//!
//! - Macros: eat along a trail starting with a given move; fetch a power-up (Scavengers at any
//!   reachable distance, power pellets <= 30, Juice <= 20, Cloaks <= 10 steps); walk to a dense
//!   region (eating on the way when `gobeta` > 0); activate the held power-up now or at a cell
//!   (best Scavenger boxes, the cell before a power pellet for Juice); flee.
//! - Tree: a node is the state after a macro sequence (depth `depth`, deepened up to `deepen`
//!   when the tree is exhausted and budget remains); each new node is valued by one default
//!   policy rollout to the absolute horizon (`h` ticks); values are backed up as maxima
//!   (transitions are deterministic under the opponent model) and UCB on max-normalised values
//!   picks where to search.
//! - Default policy (ours): use items by rule (Scavenger in a top-15% box, Juice next to a
//!   power pellet, Cloak next to a zookeeper), steer an active Scavenger to dense boxes, race
//!   for worthwhile power-ups we are not farther from, else a `look`-step pellet lookahead.
//!   Opponents: sisterbottina-like power-up chasing (nearest power-up unless another animal is
//!   more than 2 steps closer), else the nearest-pellet trail (one-step accuracy ~83% against
//!   sisterbottina).
//! - Leaf value: score gained + held item values + an active Scavenger's remaining value +
//!   streak bonus - a fraction of the score when ending next to a zookeeper.
//! - Power-ups do not spawn in simulations (the spawn cell is unknowable); `spawnw` > 0 adds
//!   credit for being the nearest animal around the expected spawn ticks (tested, off).
//!   `race` > 0 instead computes, once per decision, the probability of winning the race for
//!   the next power-up from every cell ([`race`]) and credits it at the expected spawn tick;
//!   `racelook` also lets the trail lookahead see it and `racepos` adds macros that drift to
//!   the best cells. `path` > 0 adds macros that follow the best pellet paths of a small static
//!   beam search which also sees the race ([`paths`]).
//! - Item slot ([`sim::SlotPolicy`]): how far to detour for Cloaks and Juice, when not to fill
//!   the slot and how early to clear it for a wanted item.
//!
//! Spec: `macro[:key=value,...]`, e.g. `builtin:macro:iters=200` (fixed work: expansions per
//! decision, deterministic) or `builtin:macro` (wall clock: the budget the driver passes, 150
//! ms by default; the search stops 18 ms before it, rollouts and the safety check are cut off
//! 12 / 4 ms before it).
//! Parameters: `iters` (expansions per decision, 0 = wall clock), `ms` (budget override),
//! `h` (horizon, ticks), `depth` (macro sequence length), `deepen` (deepen an exhausted tree up
//! to this length), `c` (UCB constant), `trail` (trail macro length), `regions`, `spots`,
//! `safety` (safety-check depth, 0 = off), `keep` (hysteresis bonus), `scav` / `bmj` (value of
//! holding the item at the horizon), `cloak` (value of holding a cloak as a fraction of the
//! score), `danger` (score fraction charged for ending next to a zookeeper), `look` (lookahead
//! of our trail policy, 0 = nearest pellet), `gobeta` (region macros eat on the way),
//! `race` (weight of the race for the next spawn, 1 = its expected value), `racelook`,
//! `racedecay`, `racemax` (only within this many ticks of the expected spawn), `racepos`, `racebeta`, `racerows`, `path`, `pathwidth`, `pathdepth`, `cloakfetch` / `cloakworth` / `bmjfetch` /
//! `bmjworth` (detour limits: tree / default policy), `free` (clear the slot this many steps
//! before a wanted item), `slotwin` (no Cloak or Juice detours this many ticks before the
//! expected spawn), `slotcost` (points charged for holding one at the spawn),
//! `spawnw` / `spawnstep` / `spawnwin` / `spawnn` / `spawnmax` (spawn coverage term), `truth=1`
//! (plan from the true engine state, arena-only diagnostic), `verbose=1` (summary on stderr).

pub mod map;
pub mod paths;
pub mod race;
pub mod safety;
pub mod search;
pub mod sim;

use map::{MapInfo, NONE};
use search::{dir_char, Decision, Macro, Search, SearchParams};
use sim::{RootInfo, Scratch, SlotPolicy};
use std::time::{Duration, Instant};
use zooscape::engine::dotnet_random::DotNetRandom;
use zooscape::engine::game::{cell, Game};
use zsbots::bot::{Bot, BotContext};
use zsbots::bots::{BotArgs, Registry};
use zsbots::obs::Observation;
use zstracker::Tracker;

#[derive(Clone, Debug)]
pub struct Params {
    pub iters: u32,
    pub ms: Option<u64>,
    pub horizon: i32,
    pub depth: u8,
    /// Depth limit when an exhausted tree is deepened (= depth: never deepen).
    pub deepen: u8,
    pub c: f64,
    pub trail_len: u8,
    pub regions: usize,
    pub scav_spots: usize,
    pub safety_depth: u32,
    pub keep_bonus: f64,
    pub scav_held: f64,
    pub bmj_held: f64,
    pub cloak_held: f64,
    pub end_danger: f64,
    /// Value of being the nearest animal when a power-up spawns (0 = ignore spawns).
    pub spawn_w: f64,
    /// Spawn cells sampled for the coverage term (every k-th).
    pub spawn_step: usize,
    /// Coverage is credited on ticks within +-window of an expected spawn.
    pub spawn_window: i32,
    /// Number of expected spawns considered (the next one, then every 50 ticks).
    pub spawn_n: usize,
    /// Only when the next spawn is expected within this many ticks.
    pub spawn_max: i32,
    /// Lookahead of our trail policy in steps (0 = nearest pellet).
    pub look: u32,
    /// Region macros eat on the way: progress weight (0 = plain shortest path).
    pub go_beta: f64,
    /// Weight of the race for the next power-up (1 = its expected value, 0 = off).
    pub race: f64,
    /// Weight of the race in the trail lookahead (1 = the same value, in pellets).
    pub race_look: f64,
    /// Decay per tick before the spawn of the lookahead's race weight.
    pub race_decay: f64,
    /// The race counts only when the next spawn is expected within this many ticks.
    pub race_max: i32,
    /// Position macros per tree node.
    pub race_pos: usize,
    /// Progress weight of position macros (pellets per step).
    pub race_beta: f64,
    /// Distance rows built per decision until the race map can be computed.
    pub race_rows: usize,
    /// Path macros: steps (0 = none), beam width, tree depths that propose them.
    pub path_len: usize,
    pub path_width: usize,
    pub path_depth: u8,
    /// Item-slot policy (`spawn_tick` is filled in per decision).
    pub slot: SlotPolicy,
    pub truth: bool,
    pub verbose: bool,
    pub seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            iters: 0,
            ms: None,
            horizon: 80,
            depth: 3,
            deepen: 3,
            c: 0.5,
            trail_len: 10,
            regions: 2,
            scav_spots: 3,
            safety_depth: 6,
            keep_bonus: 300.0,
            scav_held: 45_000.0,
            bmj_held: 1_500.0,
            cloak_held: 0.01,
            end_danger: 0.05,
            spawn_w: 0.0,
            spawn_step: 4,
            spawn_window: 4,
            spawn_n: 9,
            spawn_max: 1000,
            look: 7,
            go_beta: 0.0,
            race: 0.0,
            race_look: 0.0,
            race_decay: 0.97,
            race_max: 1000,
            race_pos: 0,
            race_beta: 0.7,
            race_rows: 100,
            path_len: 0,
            path_width: 24,
            path_depth: 2,
            slot: SlotPolicy::default(),
            truth: false,
            verbose: false,
            seed: 1,
        }
    }
}

pub const PARAM_KEYS: &[&str] = &[
    "iters", "ms", "h", "depth", "deepen", "c", "trail", "regions", "spots", "safety", "keep", "scav", "bmj", "cloak",
    "danger", "spawnw", "spawnstep", "spawnwin", "spawnn", "spawnmax", "look", "gobeta", "race", "racelook", "racedecay", "racemax",
    "racepos", "racebeta", "racerows", "path", "pathwidth", "pathdepth", "cloakfetch", "cloakworth", "bmjfetch", "bmjworth", "free", "slotwin", "slotcost",
    "truth", "verbose",
];

impl Params {
    pub fn from_args(a: &BotArgs) -> Result<Params, String> {
        a.only(PARAM_KEYS)?;
        let d = Params::default();
        Ok(Params {
            iters: a.get_u64("iters", d.iters as u64)? as u32,
            ms: match a.get_str("ms") {
                Some(_) => Some(a.get_u64("ms", 150)?),
                None => None,
            },
            horizon: a.get_i64("h", d.horizon as i64)?.max(1) as i32,
            depth: a.get_u64("depth", d.depth as u64)?.clamp(1, 8) as u8,
            deepen: a.get_u64("deepen", d.deepen as u64)?.clamp(0, 8) as u8,
            c: a.get_f64("c", d.c)?,
            trail_len: a.get_u64("trail", d.trail_len as u64)?.clamp(1, 200) as u8,
            regions: a.get_u64("regions", d.regions as u64)? as usize,
            scav_spots: a.get_u64("spots", d.scav_spots as u64)? as usize,
            safety_depth: a.get_u64("safety", d.safety_depth as u64)? as u32,
            keep_bonus: a.get_f64("keep", d.keep_bonus)?,
            scav_held: a.get_f64("scav", d.scav_held)?,
            bmj_held: a.get_f64("bmj", d.bmj_held)?,
            cloak_held: a.get_f64("cloak", d.cloak_held)?,
            end_danger: a.get_f64("danger", d.end_danger)?,
            spawn_w: a.get_f64("spawnw", d.spawn_w)?,
            spawn_step: a.get_u64("spawnstep", d.spawn_step as u64)?.max(1) as usize,
            spawn_window: a.get_u64("spawnwin", d.spawn_window as u64)? as i32,
            spawn_n: a.get_u64("spawnn", d.spawn_n as u64)? as usize,
            spawn_max: a.get_u64("spawnmax", d.spawn_max as u64)? as i32,
            look: a.get_u64("look", d.look as u64)? as u32,
            go_beta: a.get_f64("gobeta", d.go_beta)?,
            race: a.get_f64("race", d.race)?,
            race_look: a.get_f64("racelook", d.race_look)?,
            race_decay: a.get_f64("racedecay", d.race_decay)?,
            race_max: a.get_u64("racemax", d.race_max as u64)?.min(1 << 20) as i32,
            race_pos: a.get_u64("racepos", d.race_pos as u64)? as usize,
            race_beta: a.get_f64("racebeta", d.race_beta)?,
            race_rows: a.get_u64("racerows", d.race_rows as u64)? as usize,
            path_len: a.get_u64("path", d.path_len as u64)?.min(80) as usize,
            path_width: a.get_u64("pathwidth", d.path_width as u64)?.clamp(1, 500) as usize,
            path_depth: a.get_u64("pathdepth", d.path_depth as u64)?.min(8) as u8,
            slot: SlotPolicy {
                cloak_fetch: a.get_u64("cloakfetch", d.slot.cloak_fetch as u64)?.min(400) as u16,
                cloak_worth: a.get_u64("cloakworth", d.slot.cloak_worth as u64)?.min(400) as u16,
                bmj_fetch: a.get_u64("bmjfetch", d.slot.bmj_fetch as u64)?.min(400) as u16,
                bmj_worth: a.get_u64("bmjworth", d.slot.bmj_worth as u64)?.min(400) as u16,
                free_dist: a.get_u64("free", d.slot.free_dist as u64)?.min(400) as u16,
                window: a.get_u64("slotwin", d.slot.window as u64)?.min(400) as i32,
                cost: a.get_f64("slotcost", d.slot.cost)?,
                spawn_tick: i32::MAX,
            },
            truth: a.get_bool("truth", d.truth)?,
            verbose: a.get_bool("verbose", d.verbose)?,
            seed: a.seed()?,
        })
    }
}

/// Per-game statistics (printed by `finish` with `verbose=1`).
#[derive(Default)]
struct Stats {
    think_ms: Vec<f64>,
    iters: Vec<u32>,
    sim_ticks: Vec<u64>,
    safety_overrides: u32,
    tracker_us_max: f64,
    /// Opponent model one-step predictions: (tick, animal, predicted position).
    pred: Vec<(i32, usize, (i32, i32))>,
    pred_hits: u64,
    pred_total: u64,
    race_ms_max: f64,
    /// Race probability where we stand, and the best on the map, in the last 3 ticks before an
    /// expected spawn (sums), and their count.
    race_here: f64,
    race_best: f64,
    race_n: u32,
}

pub struct MacroBot {
    p: Params,
    ctx: Option<BotContext>,
    tracker: Option<Tracker>,
    map: Option<MapInfo>,
    /// Distance rows built so far (scan position of [`MapInfo::advance_rows`]).
    rows_from: usize,
    last_sent: Option<u8>,
    prev_macro: Option<Macro>,
    /// The rest of the path chosen last tick (path macros).
    prev_path: Vec<u32>,
    note: Option<String>,
    stats: Stats,
}

impl MacroBot {
    pub fn new(p: Params) -> MacroBot {
        MacroBot {
            p,
            ctx: None,
            tracker: None,
            map: None,
            rows_from: 0,
            last_sent: None,
            prev_macro: None,
            prev_path: Vec::new(),
            note: None,
            stats: Stats::default(),
        }
    }

    fn search_params(&self) -> SearchParams {
        SearchParams {
            horizon: self.p.horizon,
            max_depth: self.p.depth,
            c: self.p.c,
            trail_len: self.p.trail_len,
            regions: self.p.regions,
            scav_spots: self.p.scav_spots,
            keep_bonus: self.p.keep_bonus,
            positions: self.p.race_pos,
            path_len: self.p.path_len,
            path_width: self.p.path_width,
            path_depth: self.p.path_depth,
        }
    }

    /// Plans from `root` (the state right after `obs.tick`) and returns what to send.
    fn decide(&mut self, mut root: Game, me: usize, t0: Instant, budget: Duration) -> Option<u8> {
        if self.map.is_none() || self.map.as_ref().is_some_and(|m| m.w != root.width()) {
            self.map = Some(MapInfo::new(root.width(), root.height(), &root.cells));
            self.rows_from = 0;
        }
        let map = self.map.as_ref().unwrap();
        let w = root.width();
        let h = root.height();
        let max_ticks = root.settings().max_ticks;
        // Score last tick's one-step opponent predictions against what happened.
        for &(t, i, p) in &self.stats.pred {
            if t + 1 == root.tick && i < root.animals.len() {
                let a = &root.animals[i];
                if !(a.x == a.spawn_x && a.y == a.spawn_y) {
                    self.stats.pred_total += 1;
                    self.stats.pred_hits += ((a.x, a.y) == p) as u64;
                }
            }
        }
        self.stats.pred.clear();
        // No power-ups spawn in simulations: where they would appear is unknowable. Instead the
        // spawn model credits being the nearest animal around the expected spawn ticks.
        let next_spawn = root.ticks_until_powerup;
        root.ticks_until_powerup = 1 << 29;
        let spawn_tick = root.tick + next_spawn.max(1);
        let horizon_tick = (root.tick + self.p.horizon).min(max_ticks);
        let spawn = if self.p.spawn_w > 0.0 && next_spawn <= self.p.spawn_max {
            let mut ticks = Vec::new();
            let mut t = root.tick + next_spawn.max(1);
            while t <= horizon_tick + self.p.spawn_window && ticks.len() < self.p.spawn_n {
                ticks.push(t);
                t += 50;
            }
            let cells: Vec<(u32, i16, i16)> = root
                .shared
                .spawn_cells
                .iter()
                .step_by(self.p.spawn_step)
                .filter_map(|&c| {
                    let node = map.node_of[c as usize];
                    (node != NONE).then(|| {
                        let (x, y) = map.xy(node);
                        (node, x as i16, y as i16)
                    })
                })
                .collect();
            Some(sim::SpawnModel { cells, ticks, window: self.p.spawn_window, w: self.p.spawn_w })
        } else {
            None
        };
        let (boxv, dens) = sim::box_tables(w, h, &root.cells);
        let mut items = Vec::new();
        for (ci, &c) in root.cells.iter().enumerate() {
            if (cell::POWER_PELLET..=cell::BIG_MOOSE_JUICE).contains(&c) {
                let node = map.node_of[ci];
                if node != NONE {
                    items.push((node, c));
                }
            }
        }
        let mut vals: Vec<u16> = map.cell_of.iter().map(|&c| boxv[c as usize]).collect();
        vals.sort_unstable();
        let scav_threshold = vals.get(vals.len() * 85 / 100).copied().unwrap_or(0).max(1);
        let mut rinfo = RootInfo {
            me,
            items,
            boxv,
            dens,
            scav_threshold,
            max_ticks,
            horizon_tick,
            root_score: root.animals[me].score,
            scav_held_value: self.p.scav_held,
            bmj_held_value: self.p.bmj_held,
            cloak_held_value: self.p.cloak_held,
            end_danger: self.p.end_danger,
            spawn,
            look: self.p.look,
            go_beta: self.p.go_beta as f32,
            pos_beta: self.p.race_beta as f32,
            race: None,
            slot: SlotPolicy { spawn_tick, ..self.p.slot },
        };
        if self.p.race > 0.0 && map.advance_rows(&mut self.rows_from, self.p.race_rows) && spawn_tick <= horizon_tick && next_spawn <= self.p.race_max {
            let t = Instant::now();
            rinfo.race = race::race_term(&root, map, &rinfo, spawn_tick, self.p.race, self.p.race_look, self.p.race_decay);
            self.stats.race_ms_max = self.stats.race_ms_max.max(t.elapsed().as_secs_f64() * 1000.0);
            let a = &root.animals[me];
            let node = map.node(a.x, a.y);
            if let (Some(rt), true) = (&rinfo.race, next_spawn <= 3 && node != NONE) {
                self.stats.race_here += rt.map[node as usize] as f64;
                self.stats.race_best += rt.map.iter().copied().fold(0.0f32, f32::max) as f64;
                self.stats.race_n += 1;
            }
        }
        {
            let zk = sim::Zk::of(&root);
            let mut sc = Scratch::new(map.n);
            for i in 0..root.animals.len() {
                if i == me {
                    continue;
                }
                let a = sim::opp_action(&root, map, &rinfo, &mut sc, i, &zk);
                let (x, y) = (root.animals[i].x, root.animals[i].y);
                let nb = map.step_from(x, y, a);
                let p = if nb == NONE { (x, y) } else { map.xy(nb) };
                self.stats.pred.push((root.tick, i, p));
            }
        }
        let sp = self.search_params();
        let total = self.p.ms.map(Duration::from_millis).unwrap_or(budget);
        let reserve = Duration::from_millis(18).min(total / 4);
        let deadline = if self.p.iters > 0 { None } else { Some(t0 + total.saturating_sub(reserve)) };
        let mut search = Search::new(map, &rinfo, &sp, root.clone(), self.prev_macro);
        if matches!(self.prev_macro, Some(Macro::Path { .. })) {
            search.set_prev_path(std::mem::take(&mut self.prev_path));
        }
        // Rollouts in flight may run past `deadline` up to here; the root's first expansion
        // is never cut off (a decision needs one).
        search.sc.abort_at = None;
        let first_needed = deadline.is_some();
        if first_needed {
            search.run(1, None, self.p.depth);
            search.sc.abort_at = Some(t0 + total.saturating_sub(Duration::from_millis(12)));
        }
        let iters = search.run(self.p.iters, deadline, self.p.deepen.max(self.p.depth)) + first_needed as u32;
        let decision = search.decide(iters);
        let sim_ticks = search.sc.ticks;
        let mut sc = std::mem::replace(&mut search.sc, Scratch::new(0));
        drop(search);

        let Some(dec) = decision else {
            self.note = Some(format!("t{} no decision", root.tick));
            return None;
        };
        let hard = deadline.map(|_| t0 + total.saturating_sub(Duration::from_millis(4)));
        sc.abort_at = hard;
        sc.aborted = false;
        let (action, safety_note, overridden) = safe_action(self.p.safety_depth, &root, map, &rinfo, &mut sc, &dec, hard);
        if overridden {
            self.stats.safety_overrides += 1;
        }
        let send = sim::send_filter(&root, me, action);
        self.prev_macro = Some(dec.mac);
        self.prev_path = match dec.mac {
            Macro::Path { id, .. } => sc.paths[id as usize][1..].to_vec(),
            _ => Vec::new(),
        };
        self.stats.iters.push(iters);
        self.stats.sim_ticks.push(sim_ticks);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.stats.think_ms.push(ms);
        let plan: Vec<String> = dec.plan.iter().map(|m| m.describe(map)).collect();
        let mut alts: Vec<&(Macro, Option<u8>, f64, u32)> = dec.root.iter().collect();
        alts.sort_by(|a, b| b.2.total_cmp(&a.2));
        let alt_text: Vec<String> = alts
            .iter()
            .skip(1)
            .take(3)
            .map(|(m, _, v, n)| format!("{} {:.1}k/{n}", m.describe(map), v / 1000.0))
            .collect();
        self.note = Some(format!(
            "t{} {} {} v={:.1}k | plan {} | it={} n={} d={} sim={} {:.0}ms{} | alt: {}",
            root.tick,
            dir_char(action),
            if send.is_none() { "(rep)" } else { "" },
            dec.value / 1000.0,
            plan.join(" > "),
            iters,
            dec.nodes,
            dec.max_depth,
            sim_ticks,
            ms,
            safety_note,
            alt_text.join(", ")
        ));
        send
    }

}

/// The best root action that passes the safety check (or the one that survives longest).
/// `hard`: in wall-clock mode, stop checking alternatives after this instant (the first
/// candidate is always checked).
fn safe_action(depth: u32, root: &Game, map: &MapInfo, rinfo: &RootInfo, sc: &mut Scratch, dec: &Decision, hard: Option<Instant>) -> (u8, String, bool) {
    if depth == 0 {
        return (dec.action, String::new(), false);
    }
    // Distinct first actions, best value first.
    let mut order: Vec<(f64, u8)> = Vec::new();
    order.push((dec.value, dec.action));
    let mut rows: Vec<(f64, u8)> = dec.root.iter().filter_map(|r| r.1.map(|a| (r.2, a))).collect();
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (v, a) in rows {
        if !order.iter().any(|o| o.1 == a) {
            order.push((v, a));
        }
    }
    for d in 1..=5u8 {
        if !order.iter().any(|o| o.1 == d) {
            order.push((f64::NEG_INFINITY, d));
        }
    }
    let mut best: Option<(u32, u8)> = None;
    for (k, &(_, a)) in order.iter().enumerate() {
        if k > 0 && hard.is_some_and(|h| Instant::now() >= h) {
            break;
        }
        let mut budget = 1500u32;
        let s = safety::survival(root, map, rinfo, sc, a, depth, &mut budget);
        if s >= depth {
            if k > 0 {
                return (a, format!(" SAFE->{}", dir_char(a)), true);
            }
            return (a, String::new(), false);
        }
        if best.is_none_or(|b| s > b.0) {
            best = Some((s, a));
        }
    }
    let (s, a) = best.unwrap_or((0, dec.action));
    (a, format!(" TRAPPED({s})->{}", dir_char(a)), a != dec.action)
}

impl MacroBot {
    /// Plans from a given engine state (benchmarks, tests): what [`Bot::act`] does after the
    /// tracker update. Returns what would be sent.
    pub fn decide_from(&mut self, root: Game, me: usize, budget: Duration) -> Option<u8> {
        self.decide(root, me, Instant::now(), budget)
    }

    /// (expansions, simulated ticks, think ms) of the latest decision.
    pub fn last_work(&self) -> (u32, u64, f64) {
        (
            self.stats.iters.last().copied().unwrap_or(0),
            self.stats.sim_ticks.last().copied().unwrap_or(0),
            self.stats.think_ms.last().copied().unwrap_or(0.0),
        )
    }
}

impl Bot for MacroBot {
    fn name(&self) -> String {
        if self.p.truth {
            "macro-truth".to_string()
        } else {
            "macro".to_string()
        }
    }

    fn init(&mut self, ctx: &BotContext) {
        self.ctx = Some(ctx.clone());
        self.tracker = Some(Tracker::new(ctx));
        self.last_sent = None;
        self.prev_macro = None;
        self.prev_path.clear();
        // A new game may have another maze.
        self.map = None;
    }

    fn act(&mut self, obs: &Observation, budget: Duration) -> Option<u8> {
        let t0 = Instant::now();
        let tracker = self.tracker.as_mut()?;
        tracker.update(obs, self.last_sent);
        if !tracker.is_tracking() {
            self.note = Some(format!("t{} not tracking", obs.tick));
            self.last_sent = None;
            return None;
        }
        let tus = t0.elapsed().as_secs_f64() * 1e6;
        self.stats.tracker_us_max = self.stats.tracker_us_max.max(tus);
        let root = tracker.root();
        let me = tracker.me();
        let send = self.decide(root, me, t0, budget);
        self.last_sent = send;
        send
    }

    fn act_with_truth(&mut self, obs: &Observation, truth: &Game, budget: Duration) -> Option<u8> {
        if !self.p.truth {
            return self.act(obs, budget);
        }
        let t0 = Instant::now();
        let ctx = self.ctx.as_ref()?;
        let mine = obs.animal(&ctx.me)?;
        let me = truth
            .animals
            .iter()
            .position(|a| a.spawn_x == mine.spawn_x && a.spawn_y == mine.spawn_y)?;
        let mut root = truth.clone();
        // The engine RNG is unknowable for any bot: do not plan with the true one.
        root.rng = DotNetRandom::new(truth.tick.wrapping_mul(7919) ^ 0x2545_f491);
        let send = self.decide(root, me, t0, budget);
        self.last_sent = send;
        send
    }

    fn note(&self) -> Option<String> {
        self.note.clone()
    }

    fn finish(&mut self) {
        if !self.p.verbose || self.stats.think_ms.is_empty() {
            return;
        }
        let mut t = self.stats.think_ms.clone();
        t.sort_by(|a, b| a.total_cmp(b));
        let n = t.len();
        let mean = t.iter().sum::<f64>() / n as f64;
        let it = self.stats.iters.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
        let st = self.stats.sim_ticks.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
        eprintln!(
            "[macro] decisions {n} think ms mean {mean:.1} p50 {:.1} p95 {:.1} p99 {:.1} max {:.1} | iters/decision {it:.0} sim ticks/decision {st:.0} | safety overrides {} | tracker max {:.0} us | opponent 1-step model {:.1}% of {} | race map max {:.1} ms, race before spawns {:.2} of best {:.2}",
            t[n / 2],
            t[(n * 95 / 100).min(n - 1)],
            t[(n * 99 / 100).min(n - 1)],
            t[n - 1],
            self.stats.safety_overrides,
            self.stats.tracker_us_max,
            100.0 * self.stats.pred_hits as f64 / self.stats.pred_total.max(1) as f64,
            self.stats.pred_total,
            self.stats.race_ms_max,
            self.stats.race_here / self.stats.race_n.max(1) as f64,
            self.stats.race_best / self.stats.race_n.max(1) as f64
        );
    }
}

/// Adds `macro` to a registry.
pub fn register(r: &mut Registry) {
    r.register(
        "macro",
        "MCTS over macro-actions on the exact simulator with the tracker [iters=N (0: wall clock) ms= h=80 depth=3 deepen=3 c=0.5 trail=10 look=7 safety=6 truth=0 verbose=0 ...]",
        |a| Ok(Box::new(MacroBot::new(Params::from_args(a)?))),
    );
}

/// The builtin registry plus this crate's bots.
pub fn registry() -> Registry {
    let mut r = Registry::with_builtins();
    register(&mut r);
    r
}
