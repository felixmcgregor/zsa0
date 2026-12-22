//! Open-loop UCT over our own primitive actions on the exact simulator.
//!
//! The tree's nodes are sequences of our own actions (open loop: the same node is reached
//! through different determinized roots and opponent behaviours, and its statistics average
//! over them). One iteration:
//!
//! 1. copy one of the determinized roots (`Tracker::sample_root`) into a scratch game;
//! 2. descend the tree with UCB1 (unvisited actions first), stepping the engine one tick per
//!    action: opponents act from the opponent model ([`crate::opp`]), zookeepers, spawns and
//!    scoring are the exact engine;
//! 3. add one node, then roll out with the cheap greedy policy ([`greedy_dir`]) until
//!    `horizon` ticks have been simulated;
//! 4. value = our score change over the simulated ticks (a capture costs its real 10% plus
//!    `cap_pen`) + the leaf potential ([`potential`]), backed up along the path as "value from
//!    this node on".
//!
//! Actions are `Up, Down, Left, Right` deduplicated by outcome (all blocked directions are one
//! "stay" action, offered only with a zookeeper within `stay_zk`) plus `UseItem` while holding
//! a power-up. A direction equal to the command
//! the engine would repeat anyway is sent as "nothing" (it keeps its old timestamp, so we win
//! ties for a cell against animals that sent a fresh command), exactly as the bot does for
//! real.

use crate::grid::{box_pellets, dir_of, is_food, reverse, Grid, FAR};
use crate::opp::OppPath;
use crate::params::Params;
use zooscape::engine::game::{action, cell, Game};
use zooscape::engine::settings::PowerUpType;
use zsbots::rng::Rng64;

/// Actions: 0..4 = directions `Up, Down, Left, Right`, 4 = `UseItem`.
pub const NA: usize = 5;
pub const USE: usize = 4;

#[derive(Clone, Copy, Debug, Default)]
pub struct Node {
    pub n: u32,
    pub w: f64,
    /// Child node per action (0 = none; the root is never a child).
    pub child: [u32; NA],
}

impl Node {
    #[inline]
    pub fn q(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.w / self.n as f64
        }
    }
}

/// A power-up on the root map with the distance field towards it.
pub struct PowerUpInfo {
    pub cell: usize,
    pub contents: u8,
    pub dist: Vec<u16>,
    /// Smallest distance of an opponent to it at the root.
    pub opp_dist: u16,
}

/// Per-move data shared by all iterations.
pub struct MoveCtx {
    pub me: usize,
    /// Predicted path per animal index (`None` for us).
    pub opp_paths: Vec<Option<OppPath>>,
    /// Distance to the nearest food on the root map (fallback guide of the greedy policy).
    pub food_dist: Vec<u16>,
    pub powerups: Vec<PowerUpInfo>,
    /// Best Scavenger box (pellets, power pellets x10) within `scav_radius` of our position.
    pub scav_best: f64,
    pub max_ticks: i32,
    /// Index into `powerups` of the race our rollouts run for (see [`rollout_dir`]).
    pub race: Option<usize>,
    /// `slot`: our rollouts do not count cloaks as food.
    pub shun_cloak: bool,
    /// Discounted best Scavenger box from each cell (empty = `scav_decay` off).
    pub scav_field: Vec<f32>,
    /// Chance per cell to be nearest to the next spawn (empty = off), and that spawn's value.
    pub terr: Vec<f32>,
    pub terr_value: f64,
}

#[inline]
pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Probability that we win the race for a power-up when we are `lead` moves ahead of the
/// nearest opponent (a tie usually goes to the opponent's earlier command).
#[inline]
pub fn p_win(lead: f64, p: &Params) -> f64 {
    sigmoid((lead - 0.5) / p.race_temp)
}

/// Legal, outcome-distinct actions of animal `me` as a bit mask over [`NA`].
pub fn legal_mask(g: &Game, me: usize, grid: &Grid, stay_zk: i32) -> u8 {
    let a = &g.animals[me];
    let pos = grid.idx(a.x, a.y);
    let mut mask = 0u8;
    let mut dests = [u32::MAX; 4];
    let mut stay = None;
    for k in 0..4 {
        let d = grid.nbr[pos][k];
        if d as usize == pos {
            if stay.is_none() {
                stay = Some(k);
            }
            continue;
        } else if dests[..k].contains(&d) {
            continue;
        }
        dests[k] = d;
        mask |= 1 << k;
    }
    // Standing still (a blocked direction) only when a zookeeper is near: otherwise it only
    // loses a tick, and its value is too close to the moves' for the search to tell.
    if let Some(k) = stay {
        let near = g
            .zookeepers
            .iter()
            .any(|z| (z.x - a.x).abs() + (z.y - a.y).abs() <= stay_zk);
        if near || mask == 0 {
            mask |= 1 << k;
        }
    }
    if a.held.is_some() {
        mask |= 1 << USE;
    }
    mask
}

/// The cheap greedy policy (our rollouts, opponents off their predicted path): adjacent food
/// first (power-ups only when not holding one), else the first step towards the nearest food
/// on the live map (bounded search), else down the root food-distance field; never next to a
/// zookeeper if a safer move exists; mild dislike of reversing; random tie-breaking. Returns a
/// direction value (1..4).
pub fn greedy_dir(
    g: &Game,
    i: usize,
    grid: &mut Grid,
    food_dist: &[u16],
    rng: &mut Rng64,
    noise: f64,
    shun_cloak: bool,
) -> u8 {
    let is_food = |c: u8, holding: bool| is_food(c, holding) && !(shun_cloak && c == cell::CHAMELEON_CLOAK);
    let a = &g.animals[i];
    let pos = grid.idx(a.x, a.y);
    let holding = a.held.is_some();
    let rev = reverse(a.dir);
    let mut scores = [f64::NEG_INFINITY; 4];
    let mut any_food = false;
    for k in 0..4 {
        let d = grid.nbr[pos][k] as usize;
        if d == pos {
            continue;
        }
        let (dx, dy) = grid.xy(d);
        let mut s = 0.0;
        for z in &g.zookeepers {
            let m = (z.x - dx).abs() + (z.y - dy).abs();
            if m == 0 {
                s -= 100.0;
            } else if m == 1 {
                s -= 30.0;
            } else if m < 6 {
                // Do not walk towards a nearby zookeeper.
                let m0 = (z.x - a.x).abs() + (z.y - a.y).abs();
                if m < m0 {
                    s -= (6 - m) as f64 * 1.5;
                }
            }
        }
        let c = g.cells[d];
        if is_food(c, holding) {
            any_food = true;
            s += match c {
                cell::PELLET => 10.0,
                cell::POWER_PELLET => 14.0,
                cell::SCAVENGER => 30.0,
                _ => 12.0,
            };
        }
        if dir_of(k) == rev {
            s -= 1.5;
        }
        scores[k] = s + rng.next_f64() * noise;
    }
    if !any_food {
        let cells = &g.cells;
        match grid.nearest_food_dir(pos, 300, |c| is_food(cells[c], holding)) {
            Some((k, _)) => {
                if scores[k] > f64::NEG_INFINITY {
                    scores[k] += 8.0;
                }
            }
            None => {
                for (k, s) in scores.iter_mut().enumerate() {
                    if *s > f64::NEG_INFINITY {
                        let d = grid.nbr[pos][k] as usize;
                        *s -= food_dist[d].min(200) as f64 * 0.5;
                    }
                }
            }
        }
    }
    let mut best = None;
    let mut best_s = f64::NEG_INFINITY;
    for (k, &s) in scores.iter().enumerate() {
        if s > best_s {
            best_s = s;
            best = Some(k);
        }
    }
    match best {
        Some(k) => dir_of(k),
        None => {
            if (1..=4).contains(&a.dir) {
                a.dir
            } else {
                1
            }
        }
    }
}

/// Our rollout policy: run for the race target (if any, still on the map and still ours to
/// pick up) down its distance field with probability `race_follow`, else [`greedy_dir`].
pub fn rollout_dir(g: &Game, me: usize, grid: &mut Grid, ctx: &MoveCtx, rng: &mut Rng64, p: &Params) -> u8 {
    if let Some(r) = ctx.race {
        let pu = &ctx.powerups[r];
        let a = &g.animals[me];
        if g.cells[pu.cell] == pu.contents
            && (pu.contents == cell::POWER_PELLET || a.held.is_none() || slot_target(p, pu, a.held))
            && rng.next_f64() < p.race_follow
        {
            let pos = grid.idx(a.x, a.y);
            let mut best = None;
            let mut best_s = f64::INFINITY;
            for k in 0..4 {
                let d = grid.nbr[pos][k] as usize;
                if d == pos || pu.dist[d] == FAR {
                    continue;
                }
                let (dx, dy) = grid.xy(d);
                let mut s = pu.dist[d] as f64 + rng.next_f64() * 0.5;
                for z in &g.zookeepers {
                    let m = (z.x - dx).abs() + (z.y - dy).abs();
                    if m == 0 {
                        s += 100.0;
                    } else if m == 1 {
                        s += 30.0;
                    }
                }
                if s < best_s {
                    best_s = s;
                    best = Some(k);
                }
            }
            if let Some(k) = best {
                return dir_of(k);
            }
        }
    }
    greedy_dir(g, me, grid, &ctx.food_dist, rng, p.roll_noise, ctx.shun_cloak)
}

/// `slot`: a Scavenger on the map stays a target while we hold a cloak or a juice, because the
/// item can be used on the way.
#[inline]
pub fn slot_target(p: &Params, pu: &PowerUpInfo, held: Option<PowerUpType>) -> bool {
    p.slot && pu.contents == cell::SCAVENGER && held != Some(PowerUpType::Scavenger)
}

/// Value of the power-up `pu` to us if we get it (a Scavenger by where it lies with
/// `scav_decay`, else [`powerup_value`]).
pub fn on_map_value(pu: &PowerUpInfo, ctx: &MoveCtx, score: i32, streak: f64, p: &Params) -> f64 {
    if pu.contents == cell::SCAVENGER && !ctx.scav_field.is_empty() {
        return 5.0 * 256.0 * p.scav_frac * ctx.scav_field[pu.cell] as f64;
    }
    let kind = PowerUpType::from_cell(pu.contents).unwrap_or(PowerUpType::PowerPellet);
    powerup_value(kind, ctx, score, streak, p)
}

pub struct Search {
    pub nodes: Vec<Node>,
    g: Game,
    path: Vec<u32>,
    acc: Vec<f64>,
    pub iterations: u32,
    pub sim_ticks: u64,
    pub max_depth: u32,
    /// Welford statistics of the root returns (adaptive exploration).
    ret_n: f64,
    ret_mean: f64,
    ret_m2: f64,
    root_min: f64,
}

impl Search {
    pub fn new(template: &Game) -> Search {
        Search {
            nodes: Vec::with_capacity(1 << 14),
            g: template.clone(),
            path: Vec::with_capacity(64),
            acc: Vec::with_capacity(64),
            iterations: 0,
            sim_ticks: 0,
            max_depth: 0,
            ret_n: 0.0,
            ret_mean: 0.0,
            ret_m2: 0.0,
            root_min: 0.0,
        }
    }

    /// Standard deviation of the root returns so far.
    pub fn ret_std(&self) -> f64 {
        if self.ret_n < 2.0 {
            0.0
        } else {
            (self.ret_m2 / (self.ret_n - 1.0)).sqrt()
        }
    }

    pub fn reset(&mut self) {
        self.nodes.clear();
        self.nodes.push(Node::default());
        self.iterations = 0;
        self.sim_ticks = 0;
        self.max_depth = 0;
        self.ret_n = 0.0;
        self.ret_mean = 0.0;
        self.ret_m2 = 0.0;
    }

    /// Keeps the subtree under root child `child` as the new tree (tree reuse after the real
    /// move), with visit counts and value sums scaled by `decay` (means are kept). Falls back
    /// to [`reset`](Self::reset) when there is nothing to keep.
    pub fn reroot(&mut self, child: usize, decay: f64) {
        if child == 0 || child >= self.nodes.len() || decay <= 0.0 || self.nodes[child].n == 0 {
            self.reset();
            return;
        }
        let mut fresh: Vec<Node> = Vec::with_capacity(self.nodes.capacity());
        fresh.push(Node::default());
        let mut queue: Vec<(usize, usize)> = vec![(child, 0)];
        let mut head = 0;
        while head < queue.len() {
            let (old, new) = queue[head];
            head += 1;
            let o = self.nodes[old];
            let n_new = ((o.n as f64) * decay).floor() as u32;
            let mut nd = Node { n: n_new, w: o.q() * n_new as f64, child: [0; NA] };
            for k in 0..NA {
                let c = o.child[k] as usize;
                if c != 0 && (self.nodes[c].n as f64 * decay).floor() >= 1.0 {
                    let ni = fresh.len();
                    fresh.push(Node::default());
                    nd.child[k] = ni as u32;
                    queue.push((c, ni));
                }
            }
            fresh[new] = nd;
        }
        self.nodes = fresh;
        self.iterations = 0;
        self.sim_ticks = 0;
        self.max_depth = 0;
        self.ret_n = 0.0;
        self.ret_mean = 0.0;
        self.ret_m2 = 0.0;
    }

    /// One engine tick: opponents' commands (fresh, first), then ours, then `tick()`.
    #[allow(clippy::too_many_arguments)]
    fn step(
        g: &mut Game,
        me: usize,
        k: usize,
        depth: u32,
        ctx: &MoveCtx,
        grid: &mut Grid,
        rng: &mut Rng64,
        p: &Params,
    ) {
        for j in 0..g.animals.len() {
            if j == me {
                continue;
            }
            let a = &g.animals[j];
            let pos = grid.idx(a.x, a.y) as u32;
            let mut d = 0u8;
            if let Some(path) = &ctx.opp_paths[j] {
                let t = depth as usize;
                if t < path.dirs.len() && path.pos[t] == pos {
                    d = path.dirs[t];
                }
            }
            if d == 0 {
                d = greedy_dir(g, j, grid, &ctx.food_dist, rng, p.opp_noise.max(0.3), false);
            }
            g.enqueue(j, d);
        }
        let act = if k == USE { action::USE_ITEM } else { dir_of(k) };
        let a = &g.animals[me];
        let repeat = act != action::USE_ITEM
            && a.queue.is_empty()
            && a.last_cmd.map(|c| c.action) == Some(act);
        if !repeat && !(p.drain && !a.queue.is_empty()) {
            g.enqueue(me, act);
        }
        g.tick();
    }

    /// UCB1 over the legal actions of `node` (unvisited ones first, in random order).
    fn select(&mut self, node: usize, legal: u8, explore: f64, rng: &mut Rng64) -> usize {
        let nd = self.nodes[node];
        // Unvisited legal actions.
        let mut unvisited = [0usize; NA];
        let mut nu = 0;
        for k in 0..NA {
            if legal & (1 << k) == 0 {
                continue;
            }
            let c = nd.child[k] as usize;
            if c == 0 || self.nodes[c].n == 0 {
                unvisited[nu] = k;
                nu += 1;
            }
        }
        if nu > 0 {
            return unvisited[rng.below(nu as u64) as usize];
        }
        if node == 0 && self.root_min > 0.0 {
            // Every root action gets at least root_min * sqrt(N) visits: early samples are
            // noisy (one unlucky rollout into a zookeeper) and UCB alone may never come back.
            let floor = self.root_min * (nd.n as f64).sqrt();
            let mut least = usize::MAX;
            let mut least_n = u32::MAX;
            for k in 0..NA {
                if legal & (1 << k) != 0 {
                    let c = &self.nodes[nd.child[k] as usize];
                    if (c.n as f64) < floor && c.n < least_n {
                        least_n = c.n;
                        least = k;
                    }
                }
            }
            if least != usize::MAX {
                return least;
            }
        }
        let ln = (nd.n.max(1) as f64).ln();
        let mut best = usize::MAX;
        let mut best_s = f64::NEG_INFINITY;
        for k in 0..NA {
            if legal & (1 << k) == 0 {
                continue;
            }
            let c = &self.nodes[nd.child[k] as usize];
            let s = c.q() + explore * (ln / c.n as f64).sqrt();
            if s > best_s {
                best_s = s;
                best = k;
            }
        }
        best
    }

    /// One MCTS iteration from `root`, whose next power-up spawn is `spawn_t` ticks away (used
    /// by the territory term only).
    pub fn iterate(
        &mut self,
        root: &Game,
        spawn_t: u32,
        ctx: &MoveCtx,
        grid: &mut Grid,
        p: &Params,
        rng: &mut Rng64,
    ) {
        self.g.clone_from(root);
        let me = ctx.me;
        let cap_pen = p.cap_pen;
        // `bonus`: race discounts of power-ups we picked up in the simulation.
        let mut bonus = 0.0f64;
        let mut picked = 0u64;
        let adj = |g: &Game, bonus: f64| {
            g.animals[me].score as f64 - cap_pen * g.animals[me].captured as f64 + bonus
        };
        let acc0 = adj(&self.g, 0.0);
        self.path.clear();
        self.acc.clear();
        self.path.push(0);
        self.acc.push(acc0);
        let mut node = 0usize;
        let mut depth = 0u32;
        // Tick (depth) at which we got the item we hold: its value is discounted by it.
        let mut hold_t = 0u32;
        let mut holding = self.g.animals[me].held.is_some();
        self.root_min = p.root_min;
        let explore = p.explore.max(p.explore_rel * self.ret_std());
        // Tree phase.
        while depth < p.horizon && !self.g.game_over {
            let legal = legal_mask(&self.g, me, grid, p.stay_zk);
            if legal == 0 {
                break;
            }
            let k = self.select(node, legal, explore, rng);
            let mut child = self.nodes[node].child[k] as usize;
            if child == 0 {
                child = self.nodes.len();
                self.nodes.push(Node::default());
                self.nodes[node].child[k] = child as u32;
            }
            let expand = self.nodes[child].n == 0;
            Self::step(&mut self.g, me, k, depth, ctx, grid, rng, p);
            depth += 1;
            let h = self.g.animals[me].held.is_some();
            if h && !holding {
                hold_t = depth;
            }
            holding = h;
            if p.pickup_race {
                bonus += pickup_discount(&self.g, me, depth, ctx, grid, p, &mut picked);
            }
            if depth == spawn_t {
                bonus += terr_at(&self.g, ctx, grid);
            }
            self.path.push(child as u32);
            self.acc.push(adj(&self.g, bonus));
            node = child;
            if expand {
                break;
            }
        }
        self.max_depth = self.max_depth.max(depth);
        // Rollout phase.
        while depth < p.horizon && !self.g.game_over {
            let d = rollout_dir(&self.g, me, grid, ctx, rng, p);
            let a = &self.g.animals[me];
            // A free moment to empty the slot on the way to a Scavenger.
            let free_use = p.slot
                && a.dir == d
                && matches!(a.held, Some(PowerUpType::ChameleonCloak | PowerUpType::BigMooseJuice))
                && ctx.race.is_some_and(|r| {
                    let pu = &ctx.powerups[r];
                    pu.contents == cell::SCAVENGER && self.g.cells[pu.cell] == pu.contents
                });
            let k = if free_use { USE } else { d as usize - 1 };
            Self::step(&mut self.g, me, k, depth, ctx, grid, rng, p);
            depth += 1;
            let h = self.g.animals[me].held.is_some();
            if h && !holding {
                hold_t = depth;
            }
            holding = h;
            if p.pickup_race {
                bonus += pickup_discount(&self.g, me, depth, ctx, grid, p, &mut picked);
            }
            if depth == spawn_t {
                bonus += terr_at(&self.g, ctx, grid);
            }
        }
        if spawn_t > depth && !self.g.game_over {
            // Beyond the horizon: where we end up still matters for it, a little less.
            bonus += terr_at(&self.g, ctx, grid) * 0.97f64.powi((spawn_t - depth).min(1000) as i32);
        }
        self.sim_ticks += depth as u64;
        let total = adj(&self.g, bonus) + potential(&self.g, depth, hold_t, ctx, grid, p);
        let ret = total - acc0;
        self.ret_n += 1.0;
        let delta = ret - self.ret_mean;
        self.ret_mean += delta / self.ret_n;
        self.ret_m2 += delta * (ret - self.ret_mean);
        for i in 0..self.path.len() {
            let base = if i == 0 { acc0 } else { self.acc[i - 1] };
            let nd = &mut self.nodes[self.path[i] as usize];
            nd.n += 1;
            nd.w += total - base;
        }
        self.iterations += 1;
    }

    /// The most visited legal root action (ties: higher mean value).
    pub fn best_action(&self, legal: u8) -> Option<usize> {
        let root = &self.nodes[0];
        let mut best = None;
        let mut key = (0u32, f64::NEG_INFINITY);
        for k in 0..NA {
            if legal & (1 << k) == 0 {
                continue;
            }
            let c = root.child[k] as usize;
            if c == 0 {
                continue;
            }
            let nd = &self.nodes[c];
            let kk = (nd.n, nd.q());
            if best.is_none() || kk.0 > key.0 || (kk.0 == key.0 && kk.1 > key.1) {
                best = Some(k);
                key = kk;
            }
        }
        best
    }

    /// Most-visited line from the root (up to `max` actions).
    pub fn principal_line(&self, max: usize) -> Vec<usize> {
        let mut line = Vec::new();
        let mut node = 0usize;
        while line.len() < max {
            let nd = &self.nodes[node];
            let mut best = None;
            let mut best_n = 0;
            for k in 0..NA {
                let c = nd.child[k] as usize;
                if c != 0 && self.nodes[c].n > best_n {
                    best_n = self.nodes[c].n;
                    best = Some((k, c));
                }
            }
            match best {
                Some((k, c)) if best_n >= 2 => {
                    line.push(k);
                    node = c;
                }
                _ => break,
            }
        }
        line
    }
}

/// When we just picked up one of the root's power-ups at simulated tick `depth`: minus its
/// value times the chance that an opponent racing for it from the root would have been
/// there first (the opponent model does not always race, so the simulation alone lets us
/// dawdle).
fn pickup_discount(
    g: &Game,
    me: usize,
    depth: u32,
    ctx: &MoveCtx,
    grid: &Grid,
    p: &Params,
    picked: &mut u64,
) -> f64 {
    let a = &g.animals[me];
    let pos = grid.idx(a.x, a.y);
    let mut out = 0.0;
    for (r, pu) in ctx.powerups.iter().enumerate() {
        if r >= 64 || *picked & (1 << r) != 0 || pu.cell != pos || g.cells[pu.cell] == pu.contents {
            continue;
        }
        *picked |= 1 << r;
        let lead = pu.opp_dist as f64 - depth as f64;
        out -= (1.0 - p_win(lead, p)) * on_map_value(pu, ctx, a.score, a.streak_mult, p);
    }
    out
}

/// The territory term where we stand now: chance to be nearest to the spawn x its value (none
/// while holding a Scavenger, which blocks the pickup).
fn terr_at(g: &Game, ctx: &MoveCtx, grid: &Grid) -> f64 {
    let a = &g.animals[ctx.me];
    if ctx.terr.is_empty() || a.held == Some(PowerUpType::Scavenger) {
        return 0.0;
    }
    ctx.terr_value * ctx.terr[grid.idx(a.x, a.y)] as f64
}

/// Value a power-up type is worth to us when we hold (or win) it.
pub fn powerup_value(kind: PowerUpType, ctx: &MoveCtx, score: i32, streak: f64, p: &Params) -> f64 {
    match kind {
        PowerUpType::Scavenger => 5.0 * 256.0 * ctx.scav_best * p.scav_frac,
        PowerUpType::BigMooseJuice => p.bmj_value,
        PowerUpType::ChameleonCloak => p.cloak_value + p.cloak_frac * score.max(0) as f64,
        PowerUpType::PowerPellet => 640.0 * streak.max(2.0),
    }
}

/// Leaf potential: what the position after the simulated ticks is worth beyond the score
/// already counted (see the module docs and `Params`).
pub fn potential(g: &Game, depth: u32, hold_t: u32, ctx: &MoveCtx, grid: &mut Grid, p: &Params) -> f64 {
    if g.game_over {
        return 0.0;
    }
    let me = ctx.me;
    let a = &g.animals[me];
    let remaining = (ctx.max_ticks - g.tick).max(0) as f64;
    let ts = (remaining / 30.0).min(1.0);
    let pos = grid.idx(a.x, a.y);
    let mut v = p.k_streak * (a.streak_mult - 1.0) * ts;
    let mut scav_box = -1.0;
    let mut scav_now = |g: &Game| {
        if scav_box < 0.0 {
            scav_box = box_pellets(g, a.x, a.y, 5, 10) as f64;
        }
        scav_box
    };
    let mut held_v = 0.0;
    if let Some(h) = a.held {
        // Discounted by when we got it (no procrastination: the rollouts pick up a nearby
        // power-up whatever the first move was, so undiscounted every move looks the same).
        let hv = match h {
            PowerUpType::Scavenger if !ctx.scav_field.is_empty() => {
                5.0 * 256.0 * p.scav_frac * ctx.scav_field[pos] as f64
            }
            PowerUpType::Scavenger if p.scav_here > 0.0 => (5.0 * 256.0 * p.scav_here * scav_now(g))
                .max(powerup_value(h, ctx, a.score, a.streak_mult, p)),
            _ => powerup_value(h, ctx, a.score, a.streak_mult, p),
        };
        held_v = ts * hv * p.race_gamma.powi(hold_t as i32);
        v += held_v;
    }
    if let Some(act) = a.active {
        let t = (act.ticks_remaining.max(0) as f64).min(remaining);
        v += match act.kind {
            PowerUpType::Scavenger => t * 256.0 * scav_now(g),
            PowerUpType::BigMooseJuice => t * 120.0,
            PowerUpType::ChameleonCloak => t * 20.0,
            PowerUpType::PowerPellet => 0.0,
        };
    }
    for pu in &ctx.powerups {
        if g.cells[pu.cell] != pu.contents {
            continue;
        }
        let through = a.held.is_some() && slot_target(p, pu, a.held);
        if pu.contents != cell::POWER_PELLET && a.held.is_some() && !through {
            continue;
        }
        let dme = pu.dist[pos];
        if dme == FAR || dme as f64 >= remaining {
            continue;
        }
        let lead = pu.opp_dist as f64 - depth as f64 - dme as f64;
        let mut w = p_win(lead, p) * p.race_gamma.powi((depth + dme as u32) as i32);
        if through {
            // Getting it uses up what we hold.
            v -= held_v * w;
            w *= p.race_gamma;
        }
        v += on_map_value(pu, ctx, a.score, a.streak_mult, p) * w;
    }
    v += p.k_dens * box_pellets(g, a.x, a.y, 3, 1) as f64 * ts;
    if p.k_food > 0.0 {
        // Distance to the nearest food on the live map (bounded search; beyond it the root
        // food field): long-range pull out of eaten-out areas.
        let holding = a.held.is_some();
        let cells = &g.cells;
        let fd = match grid.nearest_food_dist(pos, 500, |c| is_food(cells[c], holding)) {
            Some(d) => d as f64,
            None => (ctx.food_dist[pos].min(60) as f64).max(12.0),
        };
        v -= p.k_food * fd.min(40.0) * ts;
    }
    let cap_cost = 0.1 * a.score.max(0) as f64 + p.cap_pen;
    for z in &g.zookeepers {
        if z.target == Some(me) {
            let m = (z.x - a.x).abs() + (z.y - a.y).abs();
            if m <= 1 {
                v -= p.danger1 * cap_cost;
            } else if m == 2 {
                v -= p.danger2 * cap_cost;
            }
        }
    }
    v
}
