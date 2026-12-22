//! Beam search over our own action sequences on the exact simulator.
//!
//! One search runs from one determinized root: every node is a full [`Game`] after `t` ticks in
//! which we played the node's action sequence, the other animals played their predicted actions
//! (`ops[t]`, see [`crate::opp`]) and the zookeepers, pellets and timers followed the engine
//! exactly. Each depth expands every node by our legal actions (moves, a "stay" into a wall when
//! zookeepers are near, `UseItem` when holding a power-up), ranks the children by
//! [`f`](Meta::f) = discounted score gain - penalties + leaf value, keeps the best child per
//! dedup key (position, held and active power-up) and then the best `width` of those. The
//! previous decision's plan (shifted by one tick) is always kept in the beam.
//!
//! [`Beam::eval_plan`] replays a fixed plan on another determinization with the same
//! accounting, which is how the bot averages candidate plans over several roots.

use crate::grid::{box_weight, Grid, MOVES, NONE};
use crate::opp;
use std::time::Instant;
use zooscape::engine::game::{action, cell, Game};
use zooscape::engine::settings::PowerUpType;

/// A power-up on the map at the root, with its BFS distance map (animal moves).
#[derive(Clone, Debug)]
pub struct PuTarget {
    pub cell: u32,
    /// Cell contents (`cell::POWER_PELLET` ..= `cell::BIG_MOOSE_JUICE`).
    pub kind: u8,
    /// Value of reaching it first (points), already multiplied by the race factor.
    pub value: f64,
    pub dist: Vec<u16>,
}

/// Everything the evaluation needs that is fixed for one decision.
#[derive(Clone, Debug, Default)]
pub struct EvalCtx {
    pub me: usize,
    pub max_ticks: i32,
    /// `gamma^t` for t = 0..=depth.
    pub disc: Vec<f64>,
    /// Potential weight per BFS distance (already scaled to points).
    pub pot: Vec<f64>,
    /// Extra penalty per capture of ours (beyond the simulated score loss).
    pub cap_cost: f64,
    /// Per-tick penalty for ending a tick at Manhattan distance 1 / 2 of a zookeeper.
    pub danger1: f64,
    pub danger2: f64,
    /// Value of holding each power-up type at a leaf (`PowerUpType` index).
    pub hold: [f64; 4],
    /// Points per Scavenger tick per unit of box weight (pellet = 1, power pellet = 10).
    pub scav_unit: f64,
    pub scav_radius: i32,
    /// Value of a streak multiplier of 4 (vs 1) at a leaf.
    pub streak_value: f64,
    pub targets: Vec<PuTarget>,
    /// Per-step decay of a power-up's attraction.
    pub pu_decay: f64,
    /// Weight of opponents' simulated capture losses (0 = ignore them).
    pub hurt: f64,
    /// Penalty for a "stay" action (keeps the search from dithering).
    pub stay_cost: f64,
    /// Zookeeper distance (Manhattan) within which "stay" is offered.
    pub stay_radius: i32,
    /// `pick_disc^t`: discount of a held power-up's value by the depth it was picked up at.
    pub pick_disc: Vec<f64>,
    /// Race-win probability per cell for the next power-up spawn ([`crate::territory`]), the
    /// depth the spawn is expected at (0 = no territory term) and the spawn's value.
    pub terr: Vec<f32>,
    pub terr_t: usize,
    pub terr_value: f64,
    /// Weight of the territory term at a leaf before the spawn depth (`< 1` when the spawn is
    /// beyond the horizon).
    pub terr_leaf_w: f64,
}

/// Per-node accounting.
#[derive(Clone, Copy, Debug, Default)]
pub struct Meta {
    /// Discounted score gain so far.
    pub acc: f64,
    /// Discounted penalties so far (captures, zookeeper proximity, stays).
    pub pen: f64,
    pub prev_score: i32,
    pub prev_captured: i32,
    pub opp_score: [i32; 4],
    pub opp_captured: [i32; 4],
    /// `acc - pen + leaf value`: the ranking key.
    pub f: f64,
    pub first: u8,
    pub on_prev: bool,
    pub captures: u8,
    /// Depth at which the held power-up was picked up (0: held at the root).
    pub pick_t: u8,
    pub held: u8,
}

impl Meta {
    pub fn root(g: &Game, me: usize) -> Meta {
        let mut m = Meta {
            prev_score: g.animals[me].score,
            prev_captured: g.animals[me].captured,
            held: g.animals[me].held.map_or(0, |h| h as u8 + 1),
            ..Meta::default()
        };
        for (j, a) in g.animals.iter().enumerate().take(4) {
            m.opp_score[j] = a.score;
            m.opp_captured[j] = a.captured;
        }
        m
    }
}

/// Updates `m` after the tick at depth `t` (1-based) that produced `g`; `stayed`: our action was
/// a deliberate stay.
#[inline]
pub fn advance(m: &mut Meta, g: &Game, ctx: &EvalCtx, t: usize, stayed: bool) {
    let me = ctx.me;
    let a = &g.animals[me];
    let d = ctx.disc[t - 1];
    m.acc += d * (a.score - m.prev_score) as f64;
    m.prev_score = a.score;
    if a.captured != m.prev_captured {
        m.pen += d * ctx.cap_cost * (a.captured - m.prev_captured) as f64;
        m.prev_captured = a.captured;
        m.captures = m.captures.saturating_add(1);
    }
    if stayed {
        m.pen += d * ctx.stay_cost;
    }
    let held = a.held.map_or(0, |h| h as u8 + 1);
    if held != m.held {
        m.held = held;
        m.pick_t = t.min(255) as u8;
    }
    if t == ctx.terr_t && !ctx.terr.is_empty() {
        let pos = (a.y * g.width() + a.x) as usize;
        m.acc += d * ctx.terr_value * ctx.terr[pos] as f64;
    }
    if !a.on_spawn() && (ctx.danger1 > 0.0 || ctx.danger2 > 0.0) {
        let cloaked = matches!(a.active, Some(p) if p.kind == PowerUpType::ChameleonCloak);
        let mut danger = 0.0;
        for z in &g.zookeepers {
            let md = (z.x - a.x).abs() + (z.y - a.y).abs();
            if md <= 1 {
                danger += ctx.danger1;
            } else if md == 2 {
                danger += ctx.danger2;
            }
        }
        if cloaked {
            danger *= 0.3;
        }
        m.pen += d * danger;
    }
    if ctx.hurt > 0.0 {
        for (j, o) in g.animals.iter().enumerate().take(4) {
            if j == me {
                continue;
            }
            if o.captured != m.opp_captured[j] {
                // What the capture cost them, at their score before it.
                m.acc += d * ctx.hurt * (m.opp_score[j] - o.score).max(0) as f64;
                m.opp_captured[j] = o.captured;
            }
            m.opp_score[j] = o.score;
        }
    }
}

/// Value of the state `g` at depth `t` beyond what was already scored.
pub fn leaf_value(g: &Game, ctx: &EvalCtx, grid: &mut Grid, t: usize, pick_t: u8) -> f64 {
    let a = &g.animals[ctx.me];
    let remaining = (ctx.max_ticks - g.tick).max(0) as f64;
    if remaining <= 0.0 {
        return 0.0;
    }
    let late = (remaining / 10.0).min(1.0);
    let pos = grid.idx(a.x, a.y);
    let mut v = 0.0;
    if ctx.terr_t > t && !ctx.terr.is_empty() {
        v += ctx.disc[t] * ctx.terr_leaf_w * ctx.terr_value * ctx.terr[pos] as f64;
    }
    if !ctx.pot.is_empty() {
        v += ctx.disc[t] * late * grid.potential(&g.cells, pos, &ctx.pot);
    }
    // Streak: rebuilding x4 from x1 costs ~5.7 pellets' worth of multiplier.
    let keep = match a.streak_missed {
        0 => 1.0,
        1 => 0.9,
        2 => 0.7,
        _ => 0.4,
    };
    v += late * ctx.streak_value * ((a.streak_mult - 1.0) / 3.0).clamp(0.0, 1.0) * keep;
    // Held power-up: only worth something while there is time to use it.
    let use_time = ((remaining - 4.0) / 30.0).clamp(0.0, 1.0);
    let mut held_value = 0.0;
    if let Some(h) = a.held {
        let pd = ctx.pick_disc.get(pick_t as usize).copied().unwrap_or(1.0);
        held_value = use_time * ctx.hold[h as usize] * pd;
        v += held_value;
    }
    if let Some(p) = a.active {
        let left = p.ticks_remaining.max(0) as f64;
        match p.kind {
            PowerUpType::Scavenger => {
                let wgt = box_weight(g, a.x, a.y, ctx.scav_radius) as f64;
                v += left.min(remaining) * ctx.scav_unit * wgt;
            }
            PowerUpType::BigMooseJuice => v += left.min(remaining) * 150.0,
            PowerUpType::ChameleonCloak => v += left.min(remaining) * 20.0,
            PowerUpType::PowerPellet => {}
        }
    }
    // Power-ups still on the map: attraction decays with the distance from the leaf. A held
    // cloak or juice does not block (it can be used on the way), but it is used up.
    let mut best = 0.0f64;
    let holding_scav = a.held == Some(PowerUpType::Scavenger);
    for p in &ctx.targets {
        if g.cells[p.cell as usize] != p.kind {
            continue;
        }
        let pickup = p.kind != cell::POWER_PELLET;
        if pickup && holding_scav {
            continue;
        }
        let d = p.dist[pos];
        if d == u16::MAX {
            continue;
        }
        let mut val = use_time * p.value * ctx.pu_decay.powi(d as i32);
        if pickup {
            val -= held_value;
        }
        best = best.max(val);
    }
    v += best;
    v
}

/// Our legal actions in `g`: distinct moves, a stay (command into a wall) when a zookeeper is
/// within `stay_radius`, and `UseItem` when holding a power-up. Returns the count; `stay_at`
/// is the index of the stay action, if any.
#[inline]
pub fn actions(g: &Game, me: usize, grid: &Grid, ctx: &EvalCtx, out: &mut [u8; 6]) -> (usize, Option<usize>) {
    let a = &g.animals[me];
    let pos = grid.idx(a.x, a.y);
    let mut n = 0;
    let mut blocked = 0u8;
    for k in 0..4 {
        if grid.nbr[pos][k] != NONE {
            out[n] = MOVES[k];
            n += 1;
        } else if blocked == 0 {
            blocked = MOVES[k];
        }
    }
    let mut stay_at = None;
    if blocked != 0 && ctx.stay_radius > 0 {
        let near = g
            .zookeepers
            .iter()
            .any(|z| (z.x - a.x).abs() + (z.y - a.y).abs() <= ctx.stay_radius);
        if near {
            stay_at = Some(n);
            out[n] = blocked;
            n += 1;
        }
    }
    if a.held.is_some() {
        out[n] = action::USE_ITEM;
        n += 1;
    }
    (n, stay_at)
}

#[derive(Clone, Copy, Debug)]
struct Cand {
    parent: u32,
    action: u8,
    key: u64,
    meta: Meta,
}

/// Result of one beam search.
#[derive(Clone, Debug, Default)]
pub struct SearchOut {
    /// Best plan per distinct first action: `(f, plan)`, best first.
    pub per_first: Vec<(f64, Vec<u8>)>,
    /// The best leaves overall (distinct plans), best first.
    pub top: Vec<(f64, Vec<u8>)>,
    /// Child states simulated.
    pub sims: u64,
    /// Depth of the leaves (ticks).
    pub depth: usize,
    /// Largest layer kept.
    pub width: usize,
    /// Root's number of legal actions.
    pub root_actions: usize,
    /// Time spent expanding / selecting / re-simulating survivors (ns).
    pub t_expand: f64,
    pub t_select: f64,
    pub t_resim: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct SearchCfg {
    pub width: usize,
    pub depth: usize,
    /// Wall-clock deadline (adaptive width), or `None` for fixed work.
    pub deadline: Option<Instant>,
    /// Estimated nanoseconds per child (used to size the beam under a deadline).
    pub ns_per_sim: f64,
    pub top: usize,
    /// Under a deadline: size every layer afresh from the time left (`width` is then only a
    /// cap), instead of only ever narrowing the beam.
    pub fill: bool,
}

/// Reusable buffers of the beam search.
#[derive(Default)]
pub struct Beam {
    cur: Vec<Game>,
    cur_meta: Vec<Meta>,
    next: Vec<Game>,
    child: Option<Game>,
    cands: Vec<Cand>,
    order: Vec<u32>,
    layers: Vec<Vec<(u32, u8)>>,
    table: Vec<(u64, u32, u32)>,
    gen: u32,
    scratch: Option<Game>,
}

fn ensure(pool: &mut Vec<Game>, n: usize, like: &Game) {
    while pool.len() < n {
        pool.push(like.clone());
    }
}

#[inline]
fn dedup_key(g: &Game, me: usize) -> u64 {
    let a = &g.animals[me];
    let pos = (a.y as u64) * 4096 + a.x as u64;
    let held = a.held.map_or(0, |h| h as u64 + 1);
    let (ak, at) = a
        .active
        .map_or((0, 0), |p| (p.kind as u64 + 1, p.ticks_remaining.clamp(0, 63) as u64));
    pos | (held << 24) | (ak << 28) | (at << 32)
}

#[inline]
fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^ (x >> 33)
}

impl Beam {
    pub fn new() -> Beam {
        Beam::default()
    }

    /// Runs the beam search from `root`. `ops[t]` holds the other animals' actions for the tick
    /// at depth `t + 1`; `prev` is the previous plan shifted to start at this decision.
    pub fn search(
        &mut self,
        root: &Game,
        ctx: &EvalCtx,
        grid: &mut Grid,
        ops: &[[Option<u8>; 4]],
        cfg: &SearchCfg,
        prev: &[u8],
    ) -> SearchOut {
        let me = ctx.me;
        let start = Instant::now();
        let depth = cfg.depth.min(ops.len()).min((ctx.max_ticks - root.tick).max(0) as usize);
        let mut out = SearchOut::default();
        let mut width = cfg.width.max(1);
        ensure(&mut self.cur, 1, root);
        self.cur[0].clone_from(root);
        self.cur_meta.clear();
        let mut m0 = Meta::root(root, me);
        m0.on_prev = !prev.is_empty();
        self.cur_meta.push(m0);
        while self.layers.len() < depth {
            self.layers.push(Vec::new());
        }
        let mut acts = [0u8; 6];
        let mut reached = 0;
        let mut ns = cfg.ns_per_sim.max(50.0);
        for t in 0..depth {
            // Under a deadline, size the remaining layers to what is left of the time.
            // The first layer is always expanded, so that every root action has a plan.
            if let Some(deadline) = cfg.deadline {
                let now = Instant::now();
                if now >= deadline {
                    if t > 0 {
                        break;
                    }
                    width = width.min(2);
                } else {
                    let left_ns = (deadline - now).as_nanos() as f64;
                    let per_layer = left_ns / (depth - t) as f64;
                    let fit = (per_layer / (ns * 3.2)) as usize;
                    if fit < 2 && t > 0 {
                        break;
                    }
                    width = if cfg.fill {
                        cfg.width.max(1).min(fit.max(2))
                    } else {
                        width.min(fit.max(2))
                    };
                }
            }
            let layer_start = Instant::now();
            self.cands.clear();
            let n_cur = self.cur_meta.len();
            let mut child = self.child.take().unwrap_or_else(|| root.clone());
            // A layer can cost far more than estimated (zookeeper paths not cached yet): past
            // the deadline it is dropped whole, and the search ends at the previous depth.
            let mut late = false;
            for i in 0..n_cur {
                if t > 0 && i % 4 == 3 && cfg.deadline.is_some_and(|d| Instant::now() >= d) {
                    late = true;
                    break;
                }
                let (na, stay_at) = actions(&self.cur[i], me, grid, ctx, &mut acts);
                if t == 0 {
                    out.root_actions = na;
                }
                for (k, &a) in acts[..na].iter().enumerate() {
                    child.clone_from(&self.cur[i]);
                    let child = &mut child;
                    opp::step(child, me, a, &ops[t]);
                    let mut m = self.cur_meta[i];
                    advance(&mut m, child, ctx, t + 1, stay_at == Some(k));
                    m.f = m.acc - m.pen + leaf_value(child, ctx, grid, t + 1, m.pick_t);
                    if t == 0 {
                        m.first = a;
                    }
                    m.on_prev = m.on_prev && prev.get(t) == Some(&a);
                    let key = dedup_key(child, me);
                    self.cands.push(Cand {
                        parent: i as u32,
                        action: a,
                        key,
                        meta: m,
                    });
                }
            }
            self.child = Some(child);
            if late {
                out.sims += self.cands.len() as u64;
                out.t_expand += layer_start.elapsed().as_nanos() as f64;
                break;
            }
            let t_sel0 = Instant::now();
            out.t_expand += (t_sel0 - layer_start).as_nanos() as f64;
            out.sims += self.cands.len() as u64;
            if self.cands.is_empty() {
                break;
            }
            // Dedup: best candidate per key (the previous plan's node always survives).
            self.gen = self.gen.wrapping_add(1);
            if self.gen == 0 {
                self.table.iter_mut().for_each(|e| e.2 = 0);
                self.gen = 1;
            }
            let cap = (self.cands.len() * 2).next_power_of_two().max(64);
            if self.table.len() < cap {
                self.table.resize(cap, (0, 0, 0));
            }
            let mask = self.table.len() - 1;
            self.order.clear();
            let mut prev_idx: Option<u32> = None;
            for (ci, c) in self.cands.iter().enumerate() {
                if c.meta.on_prev {
                    prev_idx = Some(ci as u32);
                    continue;
                }
                let mut h = (mix(c.key) as usize) & mask;
                loop {
                    let e = &mut self.table[h];
                    if e.2 != self.gen {
                        *e = (c.key, self.order.len() as u32, self.gen);
                        self.order.push(ci as u32);
                        break;
                    }
                    if e.0 == c.key {
                        let slot = e.1 as usize;
                        let old = self.order[slot] as usize;
                        if c.meta.f > self.cands[old].meta.f {
                            self.order[slot] = ci as u32;
                        }
                        break;
                    }
                    h = (h + 1) & mask;
                }
            }
            let keep = width.min(self.order.len());
            if keep < self.order.len() {
                let cands = &self.cands;
                self.order.select_nth_unstable_by(keep - 1, |&x, &y| {
                    cands[y as usize]
                        .meta
                        .f
                        .total_cmp(&cands[x as usize].meta.f)
                        .then(x.cmp(&y))
                });
                self.order.truncate(keep);
            }
            if let Some(p) = prev_idx {
                self.order.push(p);
            }
            // Next layer: re-simulate the survivors (the engine is deterministic), so that only
            // one scratch child is touched per expansion.
            let t_res0 = Instant::now();
            out.t_select += (t_res0 - t_sel0).as_nanos() as f64;
            let n_next = self.order.len();
            ensure(&mut self.next, n_next, root);
            let layer = &mut self.layers[t];
            layer.clear();
            self.cur_meta.clear();
            for (s, &ci) in self.order.iter().enumerate() {
                let c = &self.cands[ci as usize];
                let slot = &mut self.next[s];
                slot.clone_from(&self.cur[c.parent as usize]);
                opp::step(slot, me, c.action, &ops[t]);
                self.cur_meta.push(c.meta);
                layer.push((c.parent, c.action));
            }
            std::mem::swap(&mut self.cur, &mut self.next);
            out.t_resim += t_res0.elapsed().as_nanos() as f64;
            out.width = out.width.max(n_next);
            reached = t + 1;
            let el = layer_start.elapsed().as_nanos() as f64;
            ns = 0.5 * ns + 0.5 * (el / (self.cands.len().max(1) as f64));
        }
        out.depth = reached;
        if reached == 0 {
            return out;
        }
        // Leaves: best per first action, and the best overall.
        let mut idx: Vec<usize> = (0..self.cur_meta.len()).collect();
        let metas = &self.cur_meta;
        idx.sort_by(|&x, &y| metas[y].f.total_cmp(&metas[x].f).then(x.cmp(&y)));
        let mut firsts: Vec<u8> = Vec::new();
        for &i in &idx {
            let f = self.cur_meta[i].f;
            let first = self.cur_meta[i].first;
            let take_top = out.top.len() < cfg.top;
            let take_first = !firsts.contains(&first);
            if !take_top && !take_first {
                continue;
            }
            let plan = self.plan_of(i, reached);
            if take_first {
                firsts.push(first);
                out.per_first.push((f, plan.clone()));
            }
            if take_top {
                out.top.push((f, plan));
            }
        }
        let _ = start;
        out
    }

    fn plan_of(&self, leaf: usize, reached: usize) -> Vec<u8> {
        let mut plan = vec![0u8; reached];
        let mut i = leaf;
        for t in (0..reached).rev() {
            let (parent, a) = self.layers[t][i];
            plan[t] = a;
            i = parent as usize;
        }
        plan
    }

    /// Replays `plan` from `root` with `ops` and returns its `f` (same accounting as the beam).
    pub fn eval_plan(
        &mut self,
        root: &Game,
        ctx: &EvalCtx,
        grid: &mut Grid,
        ops: &[[Option<u8>; 4]],
        plan: &[u8],
    ) -> (f64, Meta) {
        let me = ctx.me;
        let mut g = self.scratch.take().unwrap_or_else(|| root.clone());
        g.clone_from(root);
        let mut m = Meta::root(root, me);
        let depth = plan.len().min(ops.len()).min((ctx.max_ticks - root.tick).max(0) as usize);
        for t in 0..depth {
            let a = plan[t];
            let pos = grid.idx(g.animals[me].x, g.animals[me].y);
            let stayed = (1..=4).contains(&a) && grid.nbr[pos][(a - 1) as usize] == NONE;
            opp::step(&mut g, me, a, &ops[t]);
            advance(&mut m, &g, ctx, t + 1, stayed);
        }
        m.f = m.acc - m.pen + leaf_value(&g, ctx, grid, depth, m.pick_t);
        self.scratch = Some(g);
        (m.f, m)
    }
}
