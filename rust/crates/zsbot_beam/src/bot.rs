//! The `beam` bot: tracker -> determinized roots -> opponent rollouts -> beam search on the main
//! root -> candidate plans re-scored on the other roots -> first move of the best plan.

use crate::grid::{AllPairs, BoxSums, Grid};
use crate::opp::{self, OppModel};
use crate::search::{Beam, EvalCtx, PuTarget, SearchCfg};
use std::time::{Duration, Instant};
use zooscape::engine::dotnet_random::DotNetRandom;
use zooscape::engine::game::{action, cell, Game};
use zooscape::engine::settings::PowerUpType;
use zsbots::bot::{Bot, BotContext};
use zsbots::bots::BotArgs;
use zsbots::obs::Observation;
use zstracker::Tracker;

/// Bot parameters (spec keys in brackets).
#[derive(Clone, Debug)]
pub struct Params {
    /// Fixed work: child states simulated per decision [iters]; 0 = wall-clock mode.
    pub iters: u64,
    /// Fixed beam width [width]; 0 = derived from `iters` or the clock.
    pub width: usize,
    /// Largest beam width in wall-clock mode [maxwidth].
    pub max_width: usize,
    /// Horizon in ticks [depth].
    pub depth: usize,
    /// Wall-clock budget per decision in ms, including the tracker update [ms]; 0 = the
    /// budget the driver passes, capped at 150.
    pub ms: f64,
    /// Extra determinizations the candidate plans are re-scored on [dets].
    pub dets: usize,
    /// Candidate plans re-scored (besides the best per first action) [cands].
    pub cands: usize,
    /// Search from the true game state (arena diagnostic only) [truth].
    pub truth: bool,
    /// Discount per tick [gamma].
    pub gamma: f64,
    /// Capture penalty beyond the simulated loss: base points + fraction of our score
    /// [cap, capfrac].
    pub cap_base: f64,
    pub cap_frac: f64,
    /// Per-tick zookeeper-proximity penalties at distance 1 / 2, as fractions of the cost of a
    /// capture [d1, d2].
    pub danger1: f64,
    pub danger2: f64,
    /// Potential: BFS radius, per-step decay, weight in pellets at x4 [prad, pdecay, pw].
    pub pot_radius: usize,
    pub pot_decay: f64,
    pub pot_weight: f64,
    /// Held-Scavenger value as a fraction of the best box nearby [scav].
    pub scav_frac: f64,
    /// Radius for the "best box nearby" [scavr].
    pub scav_reach: u16,
    /// Per-step decay of a box's value with its distance in the "best box nearby" [scavd].
    pub scav_decay: f64,
    /// Discount per tick of a held power-up's value by the depth it was picked up at [pickd].
    pub pick_decay: f64,
    /// Held BMJ / cloak values [bmj, cloak].
    pub bmj_hold: f64,
    pub cloak_hold: f64,
    /// Power-up attraction decay per step [pudecay].
    pub pu_decay: f64,
    /// Opponent model: zookeeper avoidance radius [oppav].
    pub opp_avoid: i32,
    /// Weight of opponents' capture losses [hurt].
    pub hurt: f64,
    /// Offer "stay" when a zookeeper is within this distance (0 = never) [stay].
    pub stay_radius: i32,
    /// Weight of the next-power-up territory term (0 = off) [terr].
    pub terr: f64,
    /// All-pairs rows computed per decision while the table is incomplete [aprows].
    pub ap_rows: usize,
    /// Wall-clock mode: size each layer from the time left, up to `max_width`, so the search
    /// uses its whole budget (default off: the width is fixed from the estimate at the start of
    /// the search and usually saturates well under the budget) [fill].
    pub fill: bool,
    pub seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            iters: 0,
            width: 0,
            max_width: 2000,
            depth: 40,
            ms: 0.0,
            dets: 3,
            cands: 6,
            truth: false,
            gamma: 0.99,
            cap_base: 4000.0,
            cap_frac: 0.05,
            danger1: 0.15,
            danger2: 0.03,
            pot_radius: 6,
            pot_decay: 0.75,
            pot_weight: 0.3,
            scav_frac: 0.85,
            scav_reach: 30,
            scav_decay: 0.97,
            pick_decay: 0.99,
            bmj_hold: 1000.0,
            cloak_hold: 300.0,
            pu_decay: 0.95,
            opp_avoid: 2,
            hurt: 0.0,
            stay_radius: 6,
            terr: 1.0,
            ap_rows: 100,
            fill: false,
            seed: 1,
        }
    }
}

pub const KEYS: &[&str] = &[
    "iters", "width", "maxwidth", "depth", "ms", "dets", "cands", "truth", "gamma", "cap",
    "capfrac", "d1", "d2", "prad", "pdecay", "pw", "scav", "scavr", "scavd", "pickd", "bmj", "cloak", "pudecay",
    "oppav", "hurt", "stay", "terr", "aprows", "fill",
];

impl Params {
    pub fn from_args(a: &BotArgs) -> Result<Params, String> {
        a.only(KEYS)?;
        let d = Params::default();
        Ok(Params {
            iters: a.get_u64("iters", d.iters)?,
            width: a.get_u64("width", d.width as u64)? as usize,
            max_width: a.get_u64("maxwidth", d.max_width as u64)? as usize,
            depth: a.get_u64("depth", d.depth as u64)?.clamp(1, 400) as usize,
            ms: a.get_f64("ms", d.ms)?,
            dets: a.get_u64("dets", d.dets as u64)? as usize,
            cands: a.get_u64("cands", d.cands as u64)? as usize,
            truth: a.get_bool("truth", d.truth)?,
            gamma: a.get_f64("gamma", d.gamma)?,
            cap_base: a.get_f64("cap", d.cap_base)?,
            cap_frac: a.get_f64("capfrac", d.cap_frac)?,
            danger1: a.get_f64("d1", d.danger1)?,
            danger2: a.get_f64("d2", d.danger2)?,
            pot_radius: a.get_u64("prad", d.pot_radius as u64)? as usize,
            pot_decay: a.get_f64("pdecay", d.pot_decay)?,
            pot_weight: a.get_f64("pw", d.pot_weight)?,
            scav_frac: a.get_f64("scav", d.scav_frac)?,
            scav_reach: a.get_u64("scavr", d.scav_reach as u64)?.min(400) as u16,
            scav_decay: a.get_f64("scavd", d.scav_decay)?,
            pick_decay: a.get_f64("pickd", d.pick_decay)?,
            bmj_hold: a.get_f64("bmj", d.bmj_hold)?,
            cloak_hold: a.get_f64("cloak", d.cloak_hold)?,
            pu_decay: a.get_f64("pudecay", d.pu_decay)?,
            opp_avoid: a.get_i64("oppav", d.opp_avoid as i64)? as i32,
            hurt: a.get_f64("hurt", d.hurt)?,
            stay_radius: a.get_i64("stay", d.stay_radius as i64)? as i32,
            terr: a.get_f64("terr", d.terr)?,
            ap_rows: a.get_u64("aprows", d.ap_rows as u64)? as usize,
            fill: a.get_bool("fill", d.fill)?,
            seed: a.seed()?,
        })
    }

    pub fn fixed_work(&self) -> bool {
        self.iters > 0 || self.width > 0
    }
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Per-game statistics (printed by `finish` when `ZS_BEAM_STATS` is set).
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub decisions: u64,
    pub think_ms: Vec<f64>,
    pub tracker_ms_max: f64,
    pub sims: u64,
    pub width_sum: u64,
    pub depth_sum: u64,
    pub disagree_root: u64,
    /// Decisions whose re-scoring was skipped or cut short by the clock.
    pub rescore_skipped: u64,
    /// Decisions without a plan (greedy fallback).
    pub fallback: u64,
    /// Decisions whose extra roots were dropped by the clock.
    pub roots_dropped: u64,
    /// Ticks on which a command of ours was still queued (nothing sent, no search).
    pub queue_waits: u64,
    /// Phase times (ms) of the slowest decision: tracker, roots, setup (grid, all-pairs,
    /// context), opponent rollouts + territory, search, re-scoring; and its tick.
    pub slowest: (f64, [f64; 6], i32),
    /// Opponent prediction checks at 1 / 5 / 10 ticks ahead: (checked, exact position).
    pub pred: [(u64, u64); 3],
}

pub struct BeamBot {
    p: Params,
    me_id: String,
    settings: Option<zooscape::engine::settings::Settings>,
    tracker: Option<Tracker>,
    grid: Option<Grid>,
    ap: Option<AllPairs>,
    terr_buf: Vec<f32>,
    /// Spawn depth (ticks until the next power-up) per root, before spawning is switched off.
    spawn_t: Vec<i32>,
    beam: Beam,
    roots: Vec<Game>,
    ops: Vec<Vec<[Option<u8>; 4]>>,
    scratch: Option<Game>,
    prev_plan: Vec<u8>,
    last_sent: Option<u8>,
    traj: Vec<[(i32, i32); 4]>,
    /// Pending prediction checks: (tick, horizon slot, predicted positions).
    pending: Vec<(i32, usize, [(i32, i32); 4])>,
    ns_per_sim: f64,
    /// Smoothed time of the re-scoring step (ms), reserved out of the search deadline.
    rescore_ms: f64,
    note: Option<String>,
    rng: u64,
    pub stats: Stats,
}

impl BeamBot {
    pub fn new(p: Params) -> BeamBot {
        let rng = p.seed ^ 0x6265_616d_6265_616d;
        BeamBot {
            p,
            me_id: String::new(),
            settings: None,
            tracker: None,
            grid: None,
            ap: None,
            terr_buf: Vec::new(),
            spawn_t: Vec::new(),
            beam: Beam::new(),
            roots: Vec::new(),
            ops: Vec::new(),
            scratch: None,
            prev_plan: Vec::new(),
            last_sent: None,
            traj: Vec::new(),
            pending: Vec::new(),
            ns_per_sim: 1500.0,
            rescore_ms: 2.0,
            note: None,
            rng,
            stats: Stats::default(),
        }
    }

    /// The latest decision's plan after its first action (engine actions, one per tick).
    pub fn plan_rest(&self) -> &[u8] {
        &self.prev_plan
    }

    fn opp_model(&self, k: usize) -> OppModel {
        let base = OppModel {
            avoid: self.p.opp_avoid,
            ..OppModel::default()
        };
        match k % 4 {
            0 => base,
            1 => OppModel {
                avoid: (self.p.opp_avoid - 1).max(0),
                ..base
            },
            2 => OppModel {
                avoid: self.p.opp_avoid + 1,
                momentum: false,
                ..base
            },
            _ => OppModel {
                momentum: false,
                ..base
            },
        }
    }

    /// The decision for one observation. `truth`: the true state (diagnostic mode).
    fn decide(&mut self, obs: &Observation, truth: Option<&Game>, budget: Duration) -> Option<u8> {
        let t0 = Instant::now();
        let tracker = self.tracker.as_mut()?;
        tracker.update(obs, self.last_sent);
        let tracker_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.stats.tracker_ms_max = self.stats.tracker_ms_max.max(tracker_ms);
        if !tracker.is_tracking() && truth.is_none() {
            self.note = Some("tracker not tracking".into());
            return None;
        }
        let me = tracker.me();
        let tick_seed = splitmix(&mut self.rng);
        let budget_ms = if self.p.ms > 0.0 {
            self.p.ms
        } else {
            (budget.as_secs_f64() * 1000.0).min(150.0)
        };
        let fixed = self.p.fixed_work();
        let elapsed_ms = |t0: Instant| t0.elapsed().as_secs_f64() * 1000.0;

        // Roots: [0] = point estimate (or truth), [1..] = samples.
        let n_roots = 1 + self.p.dets;
        while self.roots.len() < n_roots {
            self.roots.push(tracker.root());
        }
        match truth {
            Some(t) => {
                for r in 0..n_roots {
                    self.roots[r].clone_from(t);
                    self.roots[r].rng = DotNetRandom::new((tick_seed as i32) ^ (r as i32 * 7919));
                }
            }
            None => {
                self.roots[0] = tracker.root();
                for r in 1..n_roots {
                    self.roots[r] = tracker.sample_root(tick_seed.wrapping_add(r as u64 * 0x9e37));
                }
            }
        }
        let t_roots = Instant::now();
        let horizon_end = self.roots[0].tick + self.p.depth as i32 + 1;
        self.spawn_t.clear();
        for r in 0..n_roots {
            self.spawn_t.push(self.roots[r].ticks_until_powerup);
            // The search exploits only the power-ups that exist: no spawns inside the horizon.
            self.roots[r].ticks_until_powerup = i32::MAX / 4;
            // Pellets due after the horizon cannot matter inside it (and make clones dearer).
            self.roots[r].respawn.retain(|e| e.tick <= horizon_end);
        }
        let root_tick = self.roots[0].tick;
        let max_ticks = self.roots[0].settings().max_ticks;
        if self.roots[0].game_over || me >= self.roots[0].animals.len() {
            return None;
        }
        let waiting = self.roots[0].animals[me].queue.len();
        if waiting > 0 {
            // A late command of ours is still queued (a decision overran the tick): anything sent
            // now would run behind it, i.e. no earlier than the same command sent next tick, and
            // sending every tick would keep the backlog (and the one-tick delay) forever. Let the
            // queue drain. The queued command is the previous plan's first step, so the plan
            // stays aligned.
            self.stats.queue_waits += 1;
            self.note = Some(format!("t{root_tick} {waiting} command(s) still queued: send nothing"));
            return None;
        }
        let models: Vec<OppModel> = (0..n_roots).map(|k| self.opp_model(k)).collect();
        let shared = self.roots[0].shared.clone();
        if !self.grid.as_ref().is_some_and(|g| g.matches(&shared)) {
            self.grid = Some(Grid::new(&shared));
        }
        let grid = self.grid.as_mut().expect("grid");
        let depth = self.p.depth.min((max_ticks - root_tick).max(1) as usize);
        // All-pairs distances, a slice per decision until complete.
        if self.p.terr > 0.0 {
            if self.ap.as_ref().is_none_or(|ap| ap.compact.len() != grid.n) {
                self.ap = Some(AllPairs::new(grid));
            }
            let ap = self.ap.as_mut().expect("ap");
            if !ap.ready() {
                if fixed {
                    ap.advance(grid, self.p.ap_rows);
                } else {
                    // In slices, while less than a fifth of the budget is used.
                    let mut done = 0;
                    while done < self.p.ap_rows && !ap.ready() && elapsed_ms(t0) < 0.2 * budget_ms {
                        done += ap.advance(grid, 10);
                    }
                }
            }
        }

        // Opponent rollouts, one per root (each with its own variant of the model).
        while self.ops.len() < n_roots {
            self.ops.push(Vec::new());
        }
        let mut ctx = build_ctx(&self.p, &self.roots[0], me, grid, depth);
        let t_pred = Instant::now();
        let mut scratch = self.scratch.take().unwrap_or_else(|| self.roots[0].clone());
        let prev: Vec<u8> = self.prev_plan.clone();
        // Under the clock, the extra roots are dropped once 30% of the budget is gone (the
        // rollouts are slow while the zookeepers' paths are not cached yet).
        let mut n_eff = n_roots;
        for r in 0..n_roots {
            if r > 0 && !fixed && elapsed_ms(t0) > 0.3 * budget_ms {
                n_eff = r;
                self.stats.roots_dropped += 1;
                break;
            }
            let m = models[r];
            let traj = if r == 0 { Some(&mut self.traj) } else { None };
            let stop = (!fixed).then(|| t0 + Duration::from_secs_f64(0.45 * budget_ms / 1000.0));
            opp::predict(&self.roots[r], &mut scratch, grid, me, &prev, depth, &m, &ctx.targets, &mut self.ops[r], traj, stop);
        }
        self.scratch = Some(scratch);
        // Territory for the next power-up spawn.
        let s0 = self.spawn_t[0].max(1) as usize;
        let terr_on = self.p.terr > 0.0
            && self.ap.as_ref().is_some_and(|ap| ap.ready())
            && s0 <= depth + 30;
        if terr_on {
            let at = s0.min(self.traj.len()).max(1);
            let opp: Vec<(i32, i32)> = (0..self.roots[0].animals.len())
                .filter(|&j| j != me)
                .map(|j| self.traj.get(at - 1).map_or((self.roots[0].animals[j].x, self.roots[0].animals[j].y), |p| p[j]))
                .collect();
            let ap = self.ap.as_ref().expect("ap");
            crate::territory::race_map(ap, grid, &self.roots[0], &opp, &mut self.terr_buf);
            ctx.terr = std::mem::take(&mut self.terr_buf);
            ctx.terr_value = self.p.terr * next_powerup_value(&ctx, &self.roots[0], me);
        }
        let set_spawn = |ctx: &mut EvalCtx, s: i32| {
            let s = s.max(1) as usize;
            if s <= depth {
                ctx.terr_t = s;
                ctx.terr_leaf_w = 1.0;
            } else {
                ctx.terr_t = depth + 1;
                ctx.terr_leaf_w = 0.97f64.powi((s - depth) as i32);
            }
        };
        if terr_on {
            set_spawn(&mut ctx, self.spawn_t[0]);
        }
        // Opponent prediction accuracy (diagnostic).
        {
            let now = &self.roots[0];
            let mut keep = Vec::with_capacity(self.pending.len());
            for &(tick, slot, pos) in &self.pending {
                if tick == root_tick {
                    for (j, a) in now.animals.iter().enumerate().take(4) {
                        if j != me {
                            self.stats.pred[slot].0 += 1;
                            if (a.x, a.y) == pos[j] {
                                self.stats.pred[slot].1 += 1;
                            }
                        }
                    }
                } else if tick > root_tick {
                    keep.push((tick, slot, pos));
                }
            }
            self.pending = keep;
            for (slot, &k) in [1usize, 5, 10].iter().enumerate() {
                if let Some(p) = self.traj.get(k - 1) {
                    self.pending.push((root_tick + k as i32, slot, *p));
                }
            }
        }

        // Budget.
        // The search gets what is left of the budget after the work above, minus a reserve for
        // the re-scoring (bounded, so that a slow spell cannot starve the search).
        let deadline = if fixed {
            None
        } else {
            let reserve_ms = (2.0 + 1.3 * self.rescore_ms).min(0.25 * budget_ms);
            let total = Duration::from_secs_f64((budget_ms - reserve_ms).max(1.0) / 1000.0);
            Some(t0 + total)
        };
        let hard = t0 + Duration::from_secs_f64((budget_ms - 1.5).max(1.0) / 1000.0);
        let width = if self.p.width > 0 {
            self.p.width
        } else if self.p.iters > 0 {
            ((self.p.iters as f64) / (depth as f64 * 3.0)).max(2.0) as usize
        } else if self.p.fill {
            self.p.max_width
        } else {
            let left = deadline.map_or(0.0, |d| d.saturating_duration_since(Instant::now()).as_nanos() as f64);
            ((left / (depth as f64 * 3.2 * self.ns_per_sim)) as usize).clamp(4, self.p.max_width)
        };
        let cfg = SearchCfg {
            width,
            depth,
            deadline,
            ns_per_sim: self.ns_per_sim,
            top: self.p.cands,
            fill: self.p.fill && !fixed,
        };
        let s0 = Instant::now();
        let t_search = s0;
        let out = self.beam.search(&self.roots[0], &ctx, grid, &self.ops[0], &cfg, &prev);
        let search_ns = s0.elapsed().as_nanos() as f64;
        if !fixed && out.sims >= 50 {
            let ns = (search_ns / out.sims as f64).clamp(300.0, 30_000.0);
            self.ns_per_sim = 0.7 * self.ns_per_sim + 0.3 * ns;
        }
        self.stats.sims += out.sims;
        self.stats.width_sum += out.width as u64;
        self.stats.depth_sum += out.depth as u64;

        // Candidate plans: the best per first action and the best overall, re-scored on the
        // other roots.
        let mut cands: Vec<(f64, Vec<u8>)> = Vec::new();
        for (f, plan) in out.per_first.iter().chain(out.top.iter()) {
            if !cands.iter().any(|(_, p)| p == plan) {
                cands.push((*f, plan.clone()));
            }
        }
        if cands.is_empty() {
            // Cannot happen with a non-empty horizon (the first layer is always expanded); keep
            // a safe greedy move rather than sending nothing.
            if terr_on {
                self.terr_buf = std::mem::take(&mut ctx.terr);
            }
            self.stats.fallback += 1;
            let a = opp::choose(&self.roots[0], grid, me, &models[0]);
            self.prev_plan.clear();
            self.note = Some(format!("t{root_tick} no plan: greedy {}", letter(a)));
            return opp::sends(&self.roots[0], me, a).then_some(a);
        }
        // Re-scoring on the other roots, if the clock allows it (all or nothing, so that every
        // candidate is judged on the same roots).
        let t_rescore = Instant::now();
        let mut means: Vec<f64> = cands.iter().map(|c| c.0).collect();
        if n_eff > 1 {
            let r0 = Instant::now();
            let room = fixed || r0 + Duration::from_secs_f64(self.rescore_ms / 1000.0) < hard;
            let mut ok = room;
            if room {
                let mut sums = means.clone();
                'outer: for (ci, (_, plan)) in cands.iter().enumerate() {
                    for r in 1..n_eff {
                        if !fixed && Instant::now() >= hard {
                            ok = false;
                            break 'outer;
                        }
                        if terr_on {
                            set_spawn(&mut ctx, self.spawn_t[r]);
                        }
                        let (f, _) = self.beam.eval_plan(&self.roots[r], &ctx, grid, &self.ops[r], plan);
                        sums[ci] += f;
                    }
                }
                if ok {
                    means = sums.iter().map(|s| s / n_eff as f64).collect();
                }
                let ms = r0.elapsed().as_secs_f64() * 1000.0;
                if ok || ms > self.rescore_ms {
                    self.rescore_ms = 0.8 * self.rescore_ms + 0.2 * ms;
                }
            } else {
                // Skipped: let the estimate decay so the step is tried again.
                self.rescore_ms *= 0.9;
            }
            if !ok {
                self.stats.rescore_skipped += 1;
            }
        }
        let mut best = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        let mut scored: Vec<(u8, f64)> = Vec::new();
        for (ci, (_, plan)) in cands.iter().enumerate() {
            let v = means[ci];
            scored.push((plan[0], v));
            if v > best_v {
                best_v = v;
                best = ci;
            }
        }
        if terr_on {
            self.terr_buf = std::mem::take(&mut ctx.terr);
        }
        let plan = cands[best].1.clone();
        if best != 0 {
            self.stats.disagree_root += 1;
        }
        let a = plan[0];
        let send = opp::sends(&self.roots[0], me, a);
        self.prev_plan = plan[1..].to_vec();

        let think = t0.elapsed().as_secs_f64() * 1000.0;
        if think > self.stats.slowest.0 {
            let ms = |a: Instant, b: Instant| b.saturating_duration_since(a).as_secs_f64() * 1000.0;
            let t_end = Instant::now();
            self.stats.slowest = (
                think,
                [
                    tracker_ms,
                    ms(t0, t_roots) - tracker_ms,
                    ms(t_roots, t_pred),
                    ms(t_pred, t_search),
                    ms(t_search, t_rescore),
                    ms(t_rescore, t_end),
                ],
                root_tick,
            );
        }
        self.stats.decisions += 1;
        self.stats.think_ms.push(think);
        let mut alts = String::new();
        let mut seen: Vec<u8> = Vec::new();
        for &(first, v) in &scored {
            if !seen.contains(&first) {
                seen.push(first);
                alts.push_str(&format!(" {}:{:.0}", letter(first), v));
            }
        }
        let path: String = plan.iter().take(12).map(|&x| letter(x)).collect();
        self.note = Some(format!(
            "{} {} v={:.0} W={} D={} n={} {:.0}ms |{}",
            if send { "send" } else { "keep" },
            path,
            best_v,
            out.width,
            out.depth,
            out.sims,
            think,
            alts
        ));
        if send {
            Some(a)
        } else {
            None
        }
    }
}

fn letter(a: u8) -> char {
    match a {
        action::UP => 'U',
        action::DOWN => 'D',
        action::LEFT => 'L',
        action::RIGHT => 'R',
        action::USE_ITEM => '*',
        _ => '?',
    }
}

/// Expected value of the next power-up for us: the type probabilities times what each is worth
/// to us now (a held Scavenger blocks picking up anything but power pellets).
pub fn next_powerup_value(ctx: &EvalCtx, root: &Game, me: usize) -> f64 {
    let s = root.settings();
    let total: i32 = s.power_ups.types.iter().map(|(_, p)| p.rarity_weight.max(0)).sum();
    if total <= 0 {
        return 0.0;
    }
    let holding_scav = root.animals[me].held == Some(PowerUpType::Scavenger);
    let mut v = 0.0;
    for (kind, p) in &s.power_ups.types {
        let w = p.rarity_weight.max(0) as f64 / total as f64;
        let val = match kind {
            PowerUpType::PowerPellet => s.points_per_pellet as f64 * p.value as f64 * s.score_streak.max,
            _ if holding_scav => 0.0,
            k => ctx.hold[*k as usize],
        };
        v += w * val;
    }
    v
}

/// The evaluation context for one decision on `root`.
pub fn build_ctx(p: &Params, root: &Game, me: usize, grid: &mut Grid, depth: usize) -> EvalCtx {
    let a = &root.animals[me];
    let score = a.score.max(0) as f64;
    let capture_cost = 0.1 * score + p.cap_base;
    let mut disc = Vec::with_capacity(depth + 1);
    let mut x = 1.0;
    for _ in 0..=depth {
        disc.push(x);
        x *= p.gamma;
    }
    let mut pot = Vec::with_capacity(p.pot_radius + 1);
    let mut w = p.pot_weight * 256.0;
    for _ in 0..=p.pot_radius {
        pot.push(w);
        w *= p.pot_decay;
    }
    if p.pot_weight <= 0.0 {
        pot.clear();
    }
    let settings = root.settings();
    let scav_params = settings.power_ups.get(PowerUpType::Scavenger).copied().unwrap_or_default();
    let scav_radius = scav_params.value;
    let scav_ticks = scav_params.duration.max(1) as f64;
    let unit = settings.points_per_pellet as f64 * settings.score_streak.max;

    // Best Scavenger box within reach of our position.
    let mut dist = Vec::new();
    let start = grid.idx(a.x, a.y);
    grid.distances(start, &mut dist);
    let sums = BoxSums::new(&root.cells, root.width(), root.height());
    let mut best_box = 0.0f64;
    for c in 0..grid.n {
        if dist[c] <= p.scav_reach && grid.trav[c] {
            let (x, y) = grid.xy(c);
            let wgt = sums.weight(x, y, scav_radius) as f64 * p.scav_decay.powi(dist[c] as i32);
            best_box = best_box.max(wgt);
        }
    }
    let scav_hold = p.scav_frac * scav_ticks * unit * best_box;
    let mut hold = [0.0; 4];
    hold[PowerUpType::ChameleonCloak as usize] = p.cloak_hold;
    hold[PowerUpType::Scavenger as usize] = scav_hold;
    hold[PowerUpType::BigMooseJuice as usize] = p.bmj_hold;

    // Power-ups on the map, with a race factor against the other animals.
    let mut targets = Vec::new();
    for c in 0..grid.n {
        let kind = root.cells[c];
        if !(cell::POWER_PELLET..=cell::BIG_MOOSE_JUICE).contains(&kind) {
            continue;
        }
        let mut d = Vec::new();
        grid.distances(c, &mut d);
        let mine = d[start];
        let mut theirs = u16::MAX;
        for (j, o) in root.animals.iter().enumerate() {
            if j == me || (kind != cell::POWER_PELLET && o.held.is_some()) {
                continue;
            }
            theirs = theirs.min(d[grid.idx(o.x, o.y)]);
        }
        let race = if mine <= theirs { 1.0 } else { 0.35 };
        let value = match kind {
            cell::POWER_PELLET => {
                settings.points_per_pellet as f64
                    * settings.power_ups.get(PowerUpType::PowerPellet).map_or(10, |q| q.value) as f64
                    * a.streak_mult.max(2.0)
            }
            cell::SCAVENGER => scav_hold,
            cell::BIG_MOOSE_JUICE => p.bmj_hold,
            _ => p.cloak_hold,
        };
        targets.push(PuTarget {
            cell: c as u32,
            kind,
            value: value * race,
            dist: d,
        });
    }
    let mut pick_disc = Vec::with_capacity(depth + 1);
    let mut x = 1.0;
    for _ in 0..=depth {
        pick_disc.push(x);
        x *= p.pick_decay;
    }
    EvalCtx {
        me,
        max_ticks: settings.max_ticks,
        pick_disc,
        disc,
        pot,
        cap_cost: p.cap_base + p.cap_frac * score,
        danger1: p.danger1 * capture_cost,
        danger2: p.danger2 * capture_cost,
        hold,
        scav_unit: unit,
        scav_radius,
        streak_value: 365.0,
        targets,
        pu_decay: p.pu_decay,
        hurt: p.hurt,
        stay_cost: 30.0,
        stay_radius: p.stay_radius,
        terr: Vec::new(),
        terr_t: 0,
        terr_value: 0.0,
        terr_leaf_w: 0.0,
    }
}

impl Bot for BeamBot {
    fn name(&self) -> String {
        "beam".to_string()
    }

    fn init(&mut self, ctx: &BotContext) {
        self.me_id = ctx.me.clone();
        self.settings = Some(ctx.settings.clone());
        self.tracker = Some(Tracker::new(ctx));
        self.prev_plan.clear();
        self.last_sent = None;
        self.stats = Stats::default();
    }

    fn act(&mut self, obs: &Observation, budget: Duration) -> Option<u8> {
        let a = self.decide(obs, None, budget);
        self.last_sent = a;
        a
    }

    fn act_with_truth(&mut self, obs: &Observation, truth: &Game, budget: Duration) -> Option<u8> {
        let a = if self.p.truth {
            self.decide(obs, Some(truth), budget)
        } else {
            self.decide(obs, None, budget)
        };
        self.last_sent = a;
        a
    }

    fn note(&self) -> Option<String> {
        self.note.clone()
    }

    fn finish(&mut self) {
        if std::env::var_os("ZS_BEAM_STATS").is_some() {
            let s = &self.stats;
            let mut t = s.think_ms.clone();
            t.sort_by(f64::total_cmp);
            let pct = |q: f64| t.get(((t.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(0.0);
            let n = s.decisions.max(1) as f64;
            eprintln!(
                "[beam] slowest decision t{} {:.1} ms = tracker {:.1} + roots {:.1} + setup {:.1} + rollouts {:.1} + search {:.1} + re-scoring {:.1}\n[beam] decisions {} think mean {:.1} p50 {:.1} p95 {:.1} p99 {:.1} max {:.1} ms (>150: {}, >180: {}); tracker max {:.1} ms; sims/decision {:.0}; width {:.0}; depth {:.1}; plan changed by re-scoring {:.1}%; re-scoring skipped {}; roots dropped {}; queue waits {}; fallbacks {}; opp pred exact @1/5/10: {:.1}/{:.1}/{:.1}%",
                s.slowest.2,
                s.slowest.0,
                s.slowest.1[0],
                s.slowest.1[1],
                s.slowest.1[2],
                s.slowest.1[3],
                s.slowest.1[4],
                s.slowest.1[5],
                s.decisions,
                t.iter().sum::<f64>() / n,
                pct(0.5),
                pct(0.95),
                pct(0.99),
                t.last().copied().unwrap_or(0.0),
                t.iter().filter(|&&x| x > 150.0).count(),
                t.iter().filter(|&&x| x > 180.0).count(),
                s.tracker_ms_max,
                s.sims as f64 / n,
                s.width_sum as f64 / n,
                s.depth_sum as f64 / n,
                100.0 * s.disagree_root as f64 / n,
                s.rescore_skipped,
                s.roots_dropped,
                s.queue_waits,
                s.fallback,
                100.0 * s.pred[0].1 as f64 / s.pred[0].0.max(1) as f64,
                100.0 * s.pred[1].1 as f64 / s.pred[1].0.max(1) as f64,
                100.0 * s.pred[2].1 as f64 / s.pred[2].0.max(1) as f64
            );
        }
    }
}
