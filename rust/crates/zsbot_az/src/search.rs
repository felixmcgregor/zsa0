//! Decoupled multi-agent open-loop PUCT on the exact simulator.
//!
//! # Formulation
//!
//! Four animals move simultaneously; spawns are random; the bot never sees the engine RNG. The
//! search runs from one determinized root (the tracker's estimate at play time, the true state
//! with a fresh RNG in self-play) and gives **every searching animal its own tree over its own
//! action sequence** (open-loop: a node is "my actions so far", whatever the others did). One
//! simulation:
//!
//! 1. clone the root; every searcher starts at the root of its tree;
//! 2. while every searcher is at an expanded node: each picks its action by PUCT on its own
//!    statistics, the joint action steps the exact engine (commands enqueued in random order;
//!    "continue in the current direction" is sent as *nothing*, as the bot does, so it keeps
//!    its old timestamp), and each searcher moves to (or creates) the child for its action;
//! 3. at the first state where some searcher's node is new (or the depth cap, at least 1): one
//!    batched network call evaluates the state for every searcher (only the searchers);
//!    new nodes get the priors; at a terminal state the exact placement utilities are used
//!    instead;
//! 4. every searcher backs its own value up its own path.
//!
//! So one simulation costs one batched evaluation, and each search yields an improved policy
//! (root visit distribution) for every searching animal: four training targets per search in
//! self-play. Animals that are not searchers (other bots in an opponent mixture, or opponents
//! in [`OppModel::Greedy`] mode at play time) act by a fixed policy inside the simulation.
//!
//! A joint-action tree (one node per joint action) was rejected: with ~3 choices per animal a
//! node has ~81 joint children, so a few hundred simulations never get past depth 2. With one
//! tree per animal the depth grows like a single-agent search; the price is that statistics
//! average over the others' choices (they are not conditioned on them).
//!
//! PUCT: `a* = argmax Q(a) + c_puct * P(a) * sqrt(N) / (1 + N(a))`, unvisited actions use the
//! node's own network value minus `fpu` as `Q`. Legal actions are recomputed from the actual
//! state at every step (a capture can move an animal off its expected path). Values are
//! expected placement utilities (1, 1/3, -1/3, -1 for 1st..4th), from each animal's own
//! perspective, never discounted (the network predicts the final placement).
//!
//! # Points
//!
//! One move out of 2,000 hardly changes the final place, so with placement values alone the `Q`
//! of the moves differ by far less than the prior term and the search mostly repeats the prior.
//! With `points_w > 0` a simulation is therefore also worth the points it makes: the score changes
//! along its path, which the exact engine gives, plus the network's prediction of the discounted
//! points to come at the leaf ([`Eval::ret`]):
//!
//! `value = points_w * (r_1 + g r_2 + ... + g^(d-1) r_d + g^d ret) + place_w * utility`
//!
//! with `g =` [`GAMMA`] per tick and points in units of [`POINTS`]. Leaves at different depths are
//! comparable because the return is discounted over the whole rest of the game. `points_w = 0`,
//! `place_w = 1` is the placement-only search.
//!
//! # Random spawns
//!
//! The root carries one random stream, and every simulation starts from a copy of it. So all
//! simulations of a decision meet the same power-up spawns for the same line of play, and near a
//! spawn tick the search can pick a move for a power-up that only exists in its imagination.
//! [`SearchConfig::reroll`] gives every simulation its own stream instead. A tree's statistics
//! then average over the spawns, like they average over the other animals' choices. It is off by
//! default: with 64 simulations on 64 maps it made no clear difference (+14k points per game,
//! 95 % interval -26k to +54k; RESULTS.md, 2026-12-23).

use std::time::{Duration, Instant};

use zooscape::engine::dotnet_random::DotNetRandom;
use zooscape::engine::game::{action, Game};
use zsbots::rng::Rng64;

use crate::features::{legal_mask, N_ACTIONS, USE};
use crate::net::PLACEMENT_UTILITY;

const NONE: u32 = u32::MAX;
/// Discount per tick of the points return (half of it falls in the next 46 ticks).
pub const GAMMA: f64 = 0.985;
/// Points per unit of return.
pub const POINTS: f64 = 20_000.0;
pub const MAX_ANIMALS: usize = 4;

/// What an evaluator returns for one animal of a state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Eval {
    /// Prior over the network actions (only legal ones are used).
    pub prior: [f32; N_ACTIONS],
    /// Expected utility in `[-1, 1]` from this animal's perspective.
    pub value: f32,
    /// Expected discounted points to come ([`GAMMA`], in units of [`POINTS`]).
    pub ret: f32,
}

/// Leaf evaluation (the network in practice; tests use toy evaluators).
pub trait Evaluator {
    /// Evaluates the animals `animals` of `game` into `out[..animals.len()]`.
    fn evaluate(&mut self, game: &Game, animals: &[usize], out: &mut [Eval]);

    /// Optional cheap policy for animals that do not search (default: keep going, or the
    /// first legal move).
    fn fixed_action(&mut self, game: &Game, animal: usize, rng: &mut Rng64) -> usize {
        default_fixed_action(game, animal, rng)
    }
}

/// "Keep going if possible, else a random legal move."
pub fn default_fixed_action(game: &Game, animal: usize, rng: &mut Rng64) -> usize {
    let legal = legal_mask(game, animal) & 0xf;
    let dir = game.animals[animal].dir;
    if (1..=4).contains(&dir) && legal & (1 << (dir - 1)) != 0 {
        return (dir - 1) as usize;
    }
    let moves: Vec<usize> = (0..4).filter(|a| legal & (1 << a) != 0).collect();
    if moves.is_empty() {
        0
    } else {
        moves[rng.below(moves.len() as u64) as usize]
    }
}

/// How the animals that are not "me" are modelled at play time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OppModel {
    /// They search too (decoupled statistics with network priors): AlphaZero-style.
    Decoupled,
    /// They follow [`Evaluator::fixed_action`] (cheaper: one animal encoded and evaluated per
    /// simulation instead of four).
    Greedy,
}

#[derive(Clone, Debug)]
pub struct SearchConfig {
    /// Simulation cap (`0` = no cap; then `time` must be set).
    pub sims: usize,
    /// Wall-clock budget for the whole search, including the root evaluation.
    pub time: Option<Duration>,
    pub c_puct: f32,
    /// First-play urgency: unvisited actions get `Q = node value - fpu`.
    pub fpu: f32,
    /// With `points_w > 0`: virtual visits of the node's own network value in the reference that
    /// `fpu` is subtracted from (the rest is the mean of the real visits).
    pub fpu_visits: f32,
    /// Root noise (self-play): `P = (1 - frac) P + frac Dir(alpha)` over legal actions.
    pub dirichlet_alpha: f32,
    pub dirichlet_frac: f32,
    /// Simulations stop at this depth (ticks) and evaluate there (`0` acts as `1`: every
    /// simulation takes at least one step, so the root's visits add up to the simulations).
    pub max_depth: usize,
    /// Weights of the points return and of the placement utility (module docs, "Points").
    pub points_w: f32,
    pub place_w: f32,
    /// Temperature of the network's priors, `P^(1 / T)` renormalised, at every node. An imitated
    /// policy gives its first choice ~1.00 in most states, and then no number of simulations tries
    /// a second move; `T > 1` lets the search find out where the imitation is wrong.
    pub prior_temp: f32,
    /// Fresh dice for every simulation. Without it all simulations share the root's random stream, so
    /// the same line of play always meets the same power-up spawns: the search picks its moves for a
    /// spawn that only exists in its imagination (module docs, "Random spawns").
    pub reroll: bool,
}

impl Default for SearchConfig {
    fn default() -> Self {
        SearchConfig { sims: 64, time: None, c_puct: 1.5, fpu: 0.2, fpu_visits: 1.0, dirichlet_alpha: 0.0, dirichlet_frac: 0.0, max_depth: 64, points_w: 0.0, place_w: 1.0, prior_temp: 1.0, reroll: false }
    }
}

#[derive(Clone, Debug)]
struct Node {
    prior: [f32; N_ACTIONS],
    n: [u32; N_ACTIONS],
    w: [f32; N_ACTIONS],
    child: [u32; N_ACTIONS],
    /// Network value when expanded (for first-play urgency).
    value: f32,
    expanded: bool,
}

impl Node {
    fn fresh() -> Node {
        Node { prior: [0.0; N_ACTIONS], n: [0; N_ACTIONS], w: [0.0; N_ACTIONS], child: [NONE; N_ACTIONS], value: 0.0, expanded: false }
    }

    fn total(&self) -> u32 {
        self.n.iter().sum()
    }
}

/// The result for one searching animal.
#[derive(Clone, Debug, Default)]
pub struct RootStats {
    pub animal: usize,
    pub visits: [u32; N_ACTIONS],
    pub q: [f32; N_ACTIONS],
    /// Root priors as evaluated (before noise).
    pub prior: [f32; N_ACTIONS],
    /// Network value of the root state (placement utility) and its predicted points return.
    pub value: f32,
    pub ret: f32,
    pub legal: u8,
}

impl RootStats {
    /// Visit distribution over the network actions (sums to 1 when any visit happened, else
    /// the priors).
    pub fn policy(&self) -> [f32; N_ACTIONS] {
        let total: u32 = self.visits.iter().sum();
        let mut p = [0.0f32; N_ACTIONS];
        if total == 0 {
            return self.prior;
        }
        for a in 0..N_ACTIONS {
            p[a] = self.visits[a] as f32 / total as f32;
        }
        p
    }

    /// Root visits with **policy-target pruning** (KataGo; Wu 2019, "Accelerating Self-Play
    /// Learning in Go", section 3.2), for a root whose priors were noised (self-play full
    /// searches): visits that the Dirichlet noise bought are removed, child by child, using the
    /// PUCT bound with the *un-noised* prior.
    ///
    /// With `c*` the most visited child, `N` the root's total and `P` the raw prior normalised
    /// over the legal actions (as [`Search`] uses it), every other child `c` keeps the smallest
    /// visit count `n <= N(c)` with `Q(c) + c_puct P(c) sqrt(N) / (1 + n) <= Q(c*) + c_puct
    /// P(c*) sqrt(N) / (1 + N(c*))`, i.e. as many visits as the un-noised PUCT rule would have
    /// spent on it to keep it level with `c*`. A child whose `Q` beats that bound keeps all its
    /// visits (that is what the noise is for: finding moves the prior underrates). KataGo caps
    /// the subtraction at the visits its *forced playouts* added; this search has none, the
    /// extra visits come from the noised prior, so the bound uses the raw prior instead and
    /// the subtraction is not capped.
    ///
    /// Why (review finding, `tests/review_ml_parity.rs::policy_target_composition`): at 32-64
    /// simulations the searched visits follow the prior closely (total variation 0.03-0.04),
    /// while root noise (alpha 0.5, fraction 0.25) moved the raw visit targets by 0.10-0.13, so
    /// the targets were mostly `0.75 prior + 0.25 noise` and every generation regressed the
    /// policy towards uniform (smoke nets: mean entropy 0.11 -> 0.33 -> 0.45 nats). Pruned, the
    /// noise moves the targets by 0.024-0.030, less than the search does. With a toy evaluator
    /// the rule removes 2% of a noise-free search's visits and 5x as many from noised ones
    /// (`tests::pruning_leaves_a_noise_free_search_nearly_unchanged`).
    pub fn pruned_visits(&self, c_puct: f32) -> [u32; N_ACTIONS] {
        let total: u32 = self.visits.iter().sum();
        let mut out = self.visits;
        if total == 0 {
            return out;
        }
        let legal = self.legal;
        let psum: f32 = (0..N_ACTIONS).filter(|&a| legal & (1 << a) != 0).map(|a| self.prior[a]).sum();
        let nlegal = legal.count_ones().max(1) as f32;
        let p = |a: usize| if psum > 1e-6 { self.prior[a] / psum } else { 1.0 / nlegal };
        let k = c_puct * (total as f32).sqrt();
        let best = self.best();
        let bound = self.q[best] + k * p(best) / (1.0 + self.visits[best] as f32);
        for a in 0..N_ACTIONS {
            if a == best || self.visits[a] == 0 {
                continue;
            }
            let gap = bound - self.q[a];
            if gap <= 0.0 {
                continue;
            }
            // Smallest n with k p / (1 + n) <= gap.
            let need = (k * p(a) / gap - 1.0).ceil().max(0.0);
            if need < self.visits[a] as f32 {
                out[a] = need as u32;
            }
        }
        out
    }

    /// [`RootStats::pruned_visits`] as a distribution (the raw visit distribution when nothing
    /// is left).
    pub fn pruned_policy(&self, c_puct: f32) -> [f32; N_ACTIONS] {
        let v = self.pruned_visits(c_puct);
        let total: u32 = v.iter().sum();
        if total == 0 {
            return self.policy();
        }
        let mut p = [0.0f32; N_ACTIONS];
        for a in 0..N_ACTIONS {
            p[a] = v[a] as f32 / total as f32;
        }
        p
    }

    /// Most visited legal action (ties: higher Q, then higher prior).
    pub fn best(&self) -> usize {
        let mut best = None;
        for a in 0..N_ACTIONS {
            if self.legal & (1 << a) == 0 {
                continue;
            }
            let key = (self.visits[a], self.q[a], self.prior[a]);
            match best {
                None => best = Some((a, key)),
                Some((_, k)) if key.0 > k.0 || (key.0 == k.0 && (key.1 > k.1 || (key.1 == k.1 && key.2 > k.2))) => best = Some((a, key)),
                _ => {}
            }
        }
        best.map_or(0, |(a, _)| a)
    }

    /// Sample from `visits^(1 / temperature)` (`temperature <= 0`: [`RootStats::best`]).
    pub fn sample(&self, temperature: f32, rng: &mut Rng64) -> usize {
        if temperature <= 1e-3 {
            return self.best();
        }
        let mut w = [0.0f64; N_ACTIONS];
        let mut sum = 0.0;
        for a in 0..N_ACTIONS {
            if self.legal & (1 << a) != 0 && self.visits[a] > 0 {
                w[a] = (self.visits[a] as f64).powf(1.0 / temperature as f64);
                sum += w[a];
            }
        }
        if sum <= 0.0 {
            return self.best();
        }
        let mut r = rng.next_f64() * sum;
        for a in 0..N_ACTIONS {
            if w[a] > 0.0 {
                if r < w[a] {
                    return a;
                }
                r -= w[a];
            }
        }
        self.best()
    }
}

/// Summary of one search.
#[derive(Clone, Debug, Default)]
pub struct SearchResult {
    pub roots: Vec<RootStats>,
    pub sims: usize,
    pub evals: usize,
    pub terminal_sims: usize,
    pub max_depth: usize,
    pub mean_depth: f32,
    pub elapsed: Duration,
}

impl SearchResult {
    pub fn root(&self, animal: usize) -> Option<&RootStats> {
        self.roots.iter().find(|r| r.animal == animal)
    }
}

/// The engine command for network action `a` of animal `i`: `None` ("send nothing") when the
/// engine would apply that direction anyway, i.e. when it is the animal's effective last
/// command (the newest queued one, else the last applied one, which the engine repeats with
/// its old timestamp); never after a `UseItem` (it would be repeated).
///
/// Sending nothing whenever possible also drains a backlog: once a late reply has put two
/// commands in the queue, every later command is applied a tick late until the bot sends
/// nothing for a tick (an earlier version only sent nothing with an empty queue and never
/// recovered: 606 late commands after one 210 ms reply in a stdio arena game).
pub fn command_for(game: &Game, i: usize, a: usize) -> Option<u8> {
    if a == USE {
        return Some(action::USE_ITEM);
    }
    let d = a as u8 + 1;
    let an = &game.animals[i];
    let effective = an.queue.back().or(an.last_cmd.as_ref()).map(|c| c.action);
    if effective == Some(d) {
        None
    } else {
        Some(d)
    }
}

/// Placement utilities of the final (or current) state, by animal (engine ranking order).
pub fn terminal_utilities(game: &Game, out: &mut [f32]) {
    let ranking = game.ranking();
    let n = ranking.len();
    for (place, &i) in ranking.iter().enumerate() {
        // With fewer than four animals the utilities are spread over the same range.
        let u = if n >= 4 {
            PLACEMENT_UTILITY[place.min(3)]
        } else if n > 1 {
            1.0 - 2.0 * place as f32 / (n - 1) as f32
        } else {
            0.0
        };
        out[i] = u;
    }
}

/// `P^(1 / T)`, renormalised (illegal actions stay at zero).
fn temper(prior: &mut [f32; N_ACTIONS], temp: f32) {
    if temp == 1.0 || temp <= 0.0 {
        return;
    }
    for p in prior.iter_mut().filter(|p| **p > 0.0) {
        *p = p.powf(1.0 / temp);
    }
    let sum: f32 = prior.iter().sum();
    if sum > 0.0 {
        prior.iter_mut().for_each(|p| *p /= sum);
    }
}

fn gamma_sample(alpha: f64, rng: &mut Rng64) -> f64 {
    if alpha < 1.0 {
        let u = rng.next_f64().max(1e-300);
        return gamma_sample(alpha + 1.0, rng) * u.powf(1.0 / alpha);
    }
    // Marsaglia & Tsang.
    let d = alpha - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let (x, v) = loop {
            // Box-Muller normal.
            let u1 = rng.next_f64().max(1e-300);
            let u2 = rng.next_f64();
            let x = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            let v = 1.0 + c * x;
            if v > 0.0 {
                break (x, v * v * v);
            }
        };
        let u = rng.next_f64();
        if u < 1.0 - 0.0331 * x * x * x * x || u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

/// Reusable search state (node arenas, scratch game); one per thread.
pub struct Search {
    pub config: SearchConfig,
    trees: Vec<Vec<Node>>,
    scratch: Option<Game>,
    rng: Rng64,
    evals: Vec<Eval>,
    /// Per searcher: node, action, points made by the step (in units of [`POINTS`]).
    paths: Vec<Vec<(u32, u8, f32)>>,
}

impl Search {
    pub fn new(config: SearchConfig, seed: u64) -> Search {
        Search { config, trees: Vec::new(), scratch: None, rng: Rng64::new(seed), evals: vec![Eval::default(); MAX_ANIMALS], paths: Vec::new() }
    }

    pub fn reseed(&mut self, seed: u64) {
        self.rng = Rng64::new(seed);
    }

    fn select(&self, k: usize, node: u32, game: &Game, animal: usize) -> usize {
        let nd = &self.trees[k][node as usize];
        let legal = legal_mask(game, animal);
        let total = nd.total();
        let sqrt_n = (total.max(1) as f32).sqrt();
        let prior_sum: f32 = (0..N_ACTIONS).filter(|&a| legal & (1 << a) != 0).map(|a| nd.prior[a]).sum();
        let uniform = prior_sum < 1e-6;
        let nlegal = legal.count_ones() as f32;
        // With points the reference is the mean of what the node's simulations brought, which
        // cancels most of the network's error in `ret` (larger than a pellet), and of `fpu_visits`
        // virtual visits worth the network's value. Without those the reference falls one for one
        // with the only move visited, and a near-certain prior is followed into a capture.
        let visited: u32 = (0..N_ACTIONS).filter(|&a| legal & (1 << a) != 0).map(|a| nd.n[a]).sum();
        let base = if self.config.points_w > 0.0 && visited > 0 {
            let sum = (0..N_ACTIONS).filter(|&a| legal & (1 << a) != 0).map(|a| nd.w[a]).sum::<f32>();
            (self.config.fpu_visits * nd.value + sum) / (self.config.fpu_visits + visited as f32)
        } else {
            nd.value
        };
        let fpu_q = base - self.config.fpu;
        let mut best = (f32::NEG_INFINITY, 0usize);
        for a in 0..N_ACTIONS {
            if legal & (1 << a) == 0 {
                continue;
            }
            let p = if uniform { 1.0 / nlegal } else { nd.prior[a] / prior_sum };
            let q = if nd.n[a] > 0 { nd.w[a] / nd.n[a] as f32 } else { fpu_q };
            let score = q + self.config.c_puct * p * sqrt_n / (1.0 + nd.n[a] as f32);
            if score > best.0 {
                best = (score, a);
            }
        }
        best.1
    }

    fn expand(&mut self, k: usize, node: u32, eval: &Eval, legal: u8, noise: bool) {
        let alpha = self.config.dirichlet_alpha as f64;
        let frac = self.config.dirichlet_frac;
        let mut prior = eval.prior;
        let sum: f32 = (0..N_ACTIONS).filter(|&a| legal & (1 << a) != 0).map(|a| prior[a]).sum();
        for (a, p) in prior.iter_mut().enumerate() {
            *p = if legal & (1 << a) == 0 {
                0.0
            } else if sum > 1e-6 {
                *p / sum
            } else {
                1.0 / legal.count_ones() as f32
            };
        }
        if noise && alpha > 0.0 && frac > 0.0 && legal.count_ones() > 1 {
            let mut eta = [0.0f64; N_ACTIONS];
            let mut total = 0.0;
            for (a, e) in eta.iter_mut().enumerate() {
                if legal & (1 << a) != 0 {
                    *e = gamma_sample(alpha, &mut self.rng);
                    total += *e;
                }
            }
            if total > 0.0 {
                for a in 0..N_ACTIONS {
                    if legal & (1 << a) != 0 {
                        prior[a] = (1.0 - frac) * prior[a] + frac * (eta[a] / total) as f32;
                    }
                }
            }
        }
        let nd = &mut self.trees[k][node as usize];
        nd.prior = prior;
        nd.value = if self.config.points_w > 0.0 { self.config.points_w * eval.ret + self.config.place_w * eval.value } else { eval.value };
        nd.expanded = true;
    }

    /// Runs one search from `root`. `searchers` are the animals with trees (their root stats
    /// are returned in that order); every other animal acts by `ev.fixed_action`.
    /// `noise`: Dirichlet noise at the roots (self-play).
    pub fn run(&mut self, root: &Game, searchers: &[usize], ev: &mut dyn Evaluator, noise: bool) -> SearchResult {
        let started = Instant::now();
        let na = root.animals.len();
        assert!(na <= MAX_ANIMALS && !searchers.is_empty());
        let ns = searchers.len();
        while self.trees.len() < ns {
            self.trees.push(Vec::new());
            self.paths.push(Vec::new());
        }
        for t in self.trees.iter_mut().take(ns) {
            t.clear();
            t.push(Node::fresh());
        }
        // Only the searchers are evaluated (`evals[k]` belongs to `searchers[k]`): the others act
        // by `fixed_action` and their values are never backed up. (Evaluating all animals cost
        // `opp=greedy` ~3x its simulations; review finding, `tests/review_sys_search.rs`.)
        let max_depth = self.config.max_depth.max(1);
        let mut result = SearchResult::default();
        // Root evaluation.
        let mut root_eval = vec![Eval::default(); ns];
        let mut root_values = [0.0f32; MAX_ANIMALS];
        if root.game_over {
            terminal_utilities(root, &mut root_values);
        } else {
            ev.evaluate(root, searchers, &mut root_eval);
            result.evals += 1;
        }
        let mut roots = Vec::with_capacity(ns);
        for (k, &i) in searchers.iter().enumerate() {
            let legal = legal_mask(root, i);
            if !root.game_over {
                // `RootStats::prior` stays the network's own: the visits that temperature and noise
                // bought are both pruned from the policy target unless their `Q` earns them.
                let mut e = root_eval[k];
                temper(&mut e.prior, self.config.prior_temp);
                self.expand(k, 0, &e, legal, noise);
            }
            roots.push(RootStats { animal: i, prior: root_eval[k].prior, value: if root.game_over { root_values[i] } else { root_eval[k].value }, ret: root_eval[k].ret, legal, ..RootStats::default() });
        }
        if root.game_over {
            result.roots = roots;
            result.elapsed = started.elapsed();
            return result;
        }
        let mut scratch = self.scratch.take().unwrap_or_else(|| root.clone());
        let mut is_searcher = [usize::MAX; MAX_ANIMALS];
        for (k, &i) in searchers.iter().enumerate() {
            is_searcher[i] = k;
        }
        let mut depth_sum = 0usize;
        let mut cur = [0u32; MAX_ANIMALS];
        let mut acts = [0usize; MAX_ANIMALS];
        let mut order: Vec<usize> = (0..na).collect();
        let mut values = [0.0f32; MAX_ANIMALS];
        let mut returns = [0.0f32; MAX_ANIMALS];
        let mut before = [0i32; MAX_ANIMALS];
        let (points_w, place_w) = (self.config.points_w, self.config.place_w);
        let loop_start = Instant::now();
        loop {
            if self.config.sims > 0 && result.sims >= self.config.sims {
                break;
            }
            if let Some(t) = self.config.time {
                // Stop when the next simulation (estimated by the mean so far) would not fit.
                let per_sim = if result.sims > 0 { loop_start.elapsed() / result.sims as u32 } else { Duration::ZERO };
                if started.elapsed() + per_sim >= t {
                    break;
                }
            }
            if self.config.sims == 0 && self.config.time.is_none() {
                break;
            }
            scratch.clone_from(root);
            if self.config.reroll {
                scratch.rng = DotNetRandom::new(self.rng.next_u64() as i32);
            }
            for k in 0..ns {
                cur[k] = 0;
                self.paths[k].clear();
            }
            let mut depth = 0usize;
            let terminal;
            loop {
                if scratch.game_over {
                    terminal_utilities(&scratch, &mut values);
                    returns = [0.0; MAX_ANIMALS];
                    terminal = true;
                    break;
                }
                let need = (0..ns).any(|k| !self.trees[k][cur[k] as usize].expanded);
                if need || depth >= max_depth {
                    ev.evaluate(&scratch, searchers, &mut self.evals[..ns]);
                    result.evals += 1;
                    for k in 0..ns {
                        let i = searchers[k];
                        let mut e = self.evals[k];
                        temper(&mut e.prior, self.config.prior_temp);
                        if !self.trees[k][cur[k] as usize].expanded {
                            let legal = legal_mask(&scratch, i);
                            self.expand(k, cur[k], &e, legal, false);
                        }
                        values[i] = e.value;
                        returns[i] = e.ret;
                    }
                    terminal = false;
                    break;
                }
                // Select and step.
                for i in 0..na {
                    let k = is_searcher[i];
                    acts[i] = if k != usize::MAX { self.select(k, cur[k], &scratch, i) } else { ev.fixed_action(&scratch, i, &mut self.rng) };
                }
                self.rng.shuffle(&mut order);
                for &i in &order {
                    if let Some(cmd) = command_for(&scratch, i, acts[i]) {
                        scratch.enqueue(i, cmd);
                    }
                }
                for i in 0..na {
                    before[i] = scratch.animals[i].score;
                }
                scratch.tick();
                for k in 0..ns {
                    let a = acts[searchers[k]];
                    let made = (scratch.animals[searchers[k]].score - before[searchers[k]]) as f64 / POINTS;
                    self.paths[k].push((cur[k], a as u8, made as f32));
                    let child = self.trees[k][cur[k] as usize].child[a];
                    cur[k] = if child == NONE {
                        let id = self.trees[k].len() as u32;
                        self.trees[k].push(Node::fresh());
                        self.trees[k][cur[k] as usize].child[a] = id;
                        id
                    } else {
                        child
                    };
                }
                depth += 1;
            }
            // Back up.
            for k in 0..ns {
                let placed = if points_w > 0.0 { place_w * values[searchers[k]] } else { values[searchers[k]] };
                let mut ret = returns[searchers[k]];
                for &(node, a, made) in self.paths[k].iter().rev() {
                    ret = made + GAMMA as f32 * ret;
                    let v = if points_w > 0.0 { points_w * ret + placed } else { placed };
                    let nd = &mut self.trees[k][node as usize];
                    nd.n[a as usize] += 1;
                    nd.w[a as usize] += v;
                }
            }
            result.sims += 1;
            if terminal {
                result.terminal_sims += 1;
            }
            depth_sum += depth;
            result.max_depth = result.max_depth.max(depth);
        }
        self.scratch = Some(scratch);
        for (k, r) in roots.iter_mut().enumerate() {
            let nd = &self.trees[k][0];
            r.visits = nd.n;
            for a in 0..N_ACTIONS {
                r.q[a] = if nd.n[a] > 0 { nd.w[a] / nd.n[a] as f32 } else { 0.0 };
            }
        }
        result.roots = roots;
        result.mean_depth = if result.sims > 0 { depth_sum as f32 / result.sims as f32 } else { 0.0 };
        result.elapsed = started.elapsed();
        result
    }

    /// The most visited line of searcher `k` after the last search: its actions with their visits,
    /// down to the last one tried at least `min_visits` times (for explaining a decision).
    pub fn main_line(&self, k: usize, min_visits: u32) -> Vec<(usize, u32)> {
        let mut line = Vec::new();
        let Some(tree) = self.trees.get(k).filter(|t| !t.is_empty()) else {
            return line;
        };
        let mut node = 0usize;
        loop {
            let nd = &tree[node];
            let a = (0..N_ACTIONS).max_by_key(|&a| nd.n[a]).unwrap_or(0);
            if nd.n[a] < min_visits.max(1) || nd.child[a] == NONE {
                return line;
            }
            line.push((a, nd.n[a]));
            node = nd.child[a] as usize;
        }
    }

    /// Number of nodes in searcher `k`'s tree after the last search.
    pub fn tree_size(&self, k: usize) -> usize {
        self.trees.get(k).map_or(0, |t| t.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zooscape::engine::settings::Settings;

    /// Uniform priors, value from a fixed table per animal.
    struct Fixed {
        prior: [f32; N_ACTIONS],
        value: f32,
    }
    impl Evaluator for Fixed {
        fn evaluate(&mut self, _game: &Game, animals: &[usize], out: &mut [Eval]) {
            for k in 0..animals.len() {
                out[k] = Eval { prior: self.prior, value: self.value, ret: 0.0 };
            }
        }
    }

    #[test]
    fn dirichlet_sums_to_one_and_varies() {
        let mut rng = Rng64::new(3);
        let mut mean = 0.0;
        for _ in 0..2000 {
            let g = gamma_sample(0.5, &mut rng);
            assert!(g >= 0.0);
            mean += g;
        }
        mean /= 2000.0;
        assert!((mean - 0.5).abs() < 0.08, "gamma(0.5) mean {mean}");
    }

    #[test]
    fn command_mapping_sends_nothing_only_when_repeating() {
        let mut game = Game::new(&Settings::competition(), 3);
        // Before any command: always send.
        assert_eq!(command_for(&game, 0, 0), Some(action::UP));
        assert_eq!(command_for(&game, 0, USE), Some(action::USE_ITEM));
        let legal = legal_mask(&game, 0);
        let a = (0..4).find(|a| legal & (1 << a) != 0).unwrap();
        game.enqueue(0, a as u8 + 1);
        // Queued but not applied yet: the engine will apply it, nothing to send; another
        // direction must be sent.
        assert_eq!(command_for(&game, 0, a), None);
        assert_eq!(command_for(&game, 0, (a + 1) % 4), Some(((a + 1) % 4) as u8 + 1));
        game.tick();
        assert_eq!(command_for(&game, 0, a), None, "repeat of the last command is sent as nothing");
        let other = (a + 1) % 4;
        assert_eq!(command_for(&game, 0, other), Some(other as u8 + 1));
        // After UseItem the last command is UseItem: continuing must be sent explicitly.
        game.enqueue(0, action::USE_ITEM);
        game.tick();
        assert_eq!(game.animals[0].last_cmd.unwrap().action, action::USE_ITEM);
        assert_eq!(command_for(&game, 0, a), Some(a as u8 + 1));
    }

    /// A one-animal "bandit": the value depends only on the first action; PUCT puts almost all
    /// visits on the best one and the visit split follows the PUCT formula.
    #[test]
    fn puct_concentrates_on_the_best_action_with_a_toy_evaluator() {
        struct Bandit;
        impl Evaluator for Bandit {
            fn evaluate(&mut self, game: &Game, animals: &[usize], out: &mut [Eval]) {
                for (k, &i) in animals.iter().enumerate() {
                    // Value by the direction the animal last moved: right is best.
                    let v = match game.animals[i].dir {
                        4 => 0.8,
                        3 => 0.2,
                        1 | 2 => -0.2,
                        _ => 0.0,
                    };
                    out[k] = Eval { prior: [0.25, 0.25, 0.25, 0.25, 0.0], value: v, ret: 0.0 };
                }
            }
        }
        let mut settings = Settings::competition();
        settings.number_of_bots = 1;
        let mut game = Game::new(&settings, 11);
        // Walk the animal out of its cage into a spot where left and right are both open.
        let mut found = false;
        for _ in 0..200 {
            let legal = legal_mask(&game, 0);
            if legal & 0b1100 == 0b1100 && !game.animals[0].on_spawn() {
                found = true;
                break;
            }
            let moves: Vec<u8> = (0..4).filter(|a| legal & (1 << a) != 0).collect();
            game.enqueue(0, moves[(game.tick as usize) % moves.len()] + 1);
            game.tick();
        }
        assert!(found);
        let cfg = SearchConfig { sims: 400, c_puct: 1.0, fpu: 0.0, max_depth: 1, ..SearchConfig::default() };
        let mut s = Search::new(cfg, 1);
        let r = s.run(&game, &[0], &mut Bandit, false);
        let root = &r.roots[0];
        assert_eq!(root.best(), 3, "{root:?}");
        let right = root.visits[3] as f32 / r.sims as f32;
        assert!(right > 0.8, "{root:?}");
        assert!(root.visits[2] > root.visits[0].max(root.visits[1]) || root.legal & 0b11 == 0, "{root:?}");
        // Q of the visited actions equals the toy values exactly (depth 1).
        assert!((root.q[3] - 0.8).abs() < 1e-6);
        assert_eq!(r.sims, 400);
        assert_eq!(r.max_depth, 1);
    }

    /// Searching at the end of the game uses the exact final placement, not the evaluator.
    #[test]
    fn terminal_states_use_exact_utilities() {
        let mut settings = Settings::competition();
        settings.max_ticks = 6;
        let mut game = Game::new(&settings, 5);
        for _ in 0..5 {
            game.tick();
        }
        // Give animal 2 the lead.
        game.animals[2].score = 1000;
        game.animals[1].score = 500;
        let mut ev = Fixed { prior: [0.2; 5], value: 0.0 };
        let mut s = Search::new(SearchConfig { sims: 50, ..SearchConfig::default() }, 2);
        let r = s.run(&game, &[0, 1, 2, 3], &mut ev, false);
        assert_eq!(r.terminal_sims, 50);
        assert_eq!(r.max_depth, 1);
        // Animal 2 is first whatever happens in the last tick (no pellets near enough to change it).
        let q2 = r.root(2).unwrap();
        for a in 0..N_ACTIONS {
            if q2.visits[a] > 0 {
                assert!((q2.q[a] - 1.0).abs() < 1e-6, "{q2:?}");
            }
        }
        // A finished game: no simulation at all, exact values at the root.
        let mut over = game.clone();
        over.tick();
        assert!(over.game_over);
        let r = s.run(&over, &[2], &mut ev, false);
        assert_eq!(r.sims, 0);
        assert_eq!(r.roots[0].value, 1.0);
    }

    /// UseItem is only searched when an item is held, and the root's legal set excludes walls.
    #[test]
    fn legal_actions_and_use_item() {
        let mut game = Game::new(&Settings::competition(), 9);
        let mut ev = Fixed { prior: [0.2; 5], value: 0.0 };
        let mut s = Search::new(SearchConfig { sims: 60, max_depth: 3, ..SearchConfig::default() }, 3);
        let r = s.run(&game, &[0], &mut ev, false);
        let root = &r.roots[0];
        assert_eq!(root.visits[USE], 0);
        for a in 0..4 {
            if root.legal & (1 << a) == 0 {
                assert_eq!(root.visits[a], 0);
            }
        }
        game.animals[0].held = Some(zooscape::engine::settings::PowerUpType::Scavenger);
        let r = s.run(&game, &[0], &mut ev, false);
        assert!(r.roots[0].legal & (1 << USE) != 0);
        assert!(r.roots[0].visits[USE] > 0);
    }

    /// With `points_w`, a root action's `Q` is the mean over its simulations of the discounted
    /// points made on the way (the engine's score changes) plus the discounted leaf return.
    #[test]
    fn points_value_is_the_discounted_score_change_plus_the_leaf() {
        struct Leaf([f32; N_ACTIONS]);
        impl Evaluator for Leaf {
            fn evaluate(&mut self, _game: &Game, animals: &[usize], out: &mut [Eval]) {
                for o in out.iter_mut().take(animals.len()) {
                    *o = Eval { prior: self.0, value: 0.5, ret: 2.0 };
                }
            }
        }
        let mut game = Game::new(&Settings::competition(), 5);
        game.tick();
        let me = 0;
        let cfg = SearchConfig { sims: 1, max_depth: 1, points_w: 10.0, place_w: 3.0, ..SearchConfig::default() };
        let mut search = Search::new(cfg, 1);
        let mut checked = 0;
        let mut walk = Rng64::new(4);
        for _ in 0..60 {
            // The prior sends the single simulation along a random walk that never turns back.
            let mut leaf = Leaf([0.0; N_ACTIONS]);
            leaf.0[default_fixed_action(&game, me, &mut walk)] = 1.0;
            let res = search.run(&game, &[me], &mut leaf, false);
            let r = res.root(me).unwrap();
            let a = r.best();
            // The same single step by hand (the other animals keep going, as in the search).
            let mut g = game.clone();
            let mut rng = Rng64::new(1);
            for i in 0..4 {
                let act = if i == me { a } else { default_fixed_action(&g, i, &mut rng) };
                if let Some(c) = command_for(&g, i, act) {
                    g.enqueue(i, c);
                }
            }
            g.tick();
            let made = (g.animals[me].score - game.animals[me].score) as f64 / POINTS;
            let want = 10.0 * (made + GAMMA * 2.0) + 3.0 * 0.5;
            assert!((r.q[a] as f64 - want).abs() < 1e-4, "Q {} vs {want}", r.q[a]);
            checked += (made > 0.0) as u32;
            game = g;
        }
        assert!(checked > 10, "only {checked} steps made points");
    }

    /// Points alone (uniform priors, a network that knows nothing) make the search eat: the mean
    /// score after 150 ticks is far above that of the placement-only search.
    #[test]
    fn points_make_the_search_eat_without_a_trained_network() {
        let play = |points_w: f32| -> i32 {
            let mut game = Game::new(&Settings::competition(), 8);
            let mut ev = Fixed { prior: [0.2; N_ACTIONS], value: 0.0 };
            let mut search = Search::new(SearchConfig { sims: 48, points_w, ..SearchConfig::default() }, 3);
            game.tick();
            for _ in 0..150 {
                let res = search.run(&game, &[0, 1, 2, 3], &mut ev, false);
                for r in &res.roots {
                    if let Some(c) = command_for(&game, r.animal, r.best()) {
                        game.enqueue(r.animal, c);
                    }
                }
                game.tick();
            }
            game.animals.iter().map(|a| a.score).sum()
        };
        let (without, with) = (play(0.0), play(10.0));
        assert!(with > 3 * without.max(1000), "points search {with}, placement search {without}");
    }

    /// The policy is almost certain of a move after which the outlook collapses (a zookeeper is
    /// there). The search has to try another move; with the mean of the visited moves alone as the
    /// first-play reference, the alternatives fall together with the bad move and stay unvisited.
    #[test]
    fn a_near_certain_move_that_turns_bad_is_abandoned() {
        struct Trap {
            prior: [f32; N_ACTIONS],
            start: (i32, i32),
            bad: (i32, i32),
        }
        impl Evaluator for Trap {
            fn evaluate(&mut self, game: &Game, animals: &[usize], out: &mut [Eval]) {
                for (k, &i) in animals.iter().enumerate() {
                    let a = &game.animals[i];
                    let step = (a.x - self.start.0, a.y - self.start.1);
                    out[k] = Eval { prior: self.prior, value: 0.0, ret: if step == self.bad { -1.0 } else { 0.0 } };
                }
            }
        }
        let mut game = Game::new(&Settings::competition(), 5);
        let mut walk = Rng64::new(9);
        while (legal_mask(&game, 0) & 0xf).count_ones() < 3 || game.tick < 5 {
            let a = default_fixed_action(&game, 0, &mut walk);
            if let Some(c) = command_for(&game, 0, a) {
                game.enqueue(0, c);
            }
            game.tick();
        }
        let bad = (0..4).find(|d| legal_mask(&game, 0) & (1 << d) != 0).unwrap();
        let mut prior = [0.0025f32; N_ACTIONS];
        prior[bad] = 0.99;
        let a = &game.animals[0];
        let best = |fpu_visits: f32| {
            let mut ev = Trap { prior, start: (a.x, a.y), bad: [(0, -1), (0, 1), (-1, 0), (1, 0)][bad] };
            let cfg = SearchConfig { sims: 64, max_depth: 1, points_w: 10.0, fpu_visits, ..SearchConfig::default() };
            Search::new(cfg, 1).run(&game, &[0], &mut ev, false).roots[0].clone()
        };
        assert_eq!(best(0.0).visits[bad], 64, "the case this guards against");
        let r = best(SearchConfig::default().fpu_visits);
        assert!(r.best() != bad && r.visits[bad] < 8, "still {} of 64 visits on the bad move", r.visits[bad]);
    }

    /// A prior temperature makes a certain policy try its second choice; the policy target keeps
    /// those visits only when their `Q` earns them.
    #[test]
    fn prior_temperature_explores_but_does_not_flatten_the_target() {
        let mut game = Game::new(&Settings::competition(), 5);
        let mut walk = Rng64::new(9);
        // A state with at least three ways to go.
        while legal_mask(&game, 0).count_ones() < 3 || game.tick < 5 {
            let a = default_fixed_action(&game, 0, &mut walk);
            if let Some(c) = command_for(&game, 0, a) {
                game.enqueue(0, c);
            }
            game.tick();
        }
        let legal = legal_mask(&game, 0);
        let first = (0..4).find(|a| legal & (1 << a) != 0).unwrap();
        let mut prior = [0.001f32; N_ACTIONS];
        prior[first] = 0.996;
        let visits = |prior_temp: f32| {
            let mut ev = Fixed { prior, value: 0.0 };
            let cfg = SearchConfig { sims: 200, max_depth: 1, fpu: 0.0, points_w: 1e-6, place_w: 1.0, prior_temp, ..SearchConfig::default() };
            let res = Search::new(cfg, 1).run(&game, &[0], &mut ev, true);
            let r = res.roots[0].clone();
            assert_eq!(r.prior, prior, "the root keeps the network's own prior");
            (200 - r.visits[first], 1.0 - r.pruned_policy(1.5)[first])
        };
        let (plain, _) = visits(1.0);
        let (tempered, kept) = visits(3.0);
        assert!(tempered > plain + 20, "temperature 3 gave {tempered} visits to other moves, temperature 1 {plain}");
        assert!(kept < 0.03, "{kept:.3} of the target sits on moves that only the temperature bought");
    }

    /// Policy-target pruning: visits a child got beyond what the un-noised PUCT bound justifies
    /// are removed; a child whose Q beats the best child's bound keeps them; the best child and
    /// unvisited children are untouched.
    #[test]
    fn pruning_removes_visits_the_noise_bought() {
        // Raw prior 0.9 / 0.05 / 0.05 (legal: up, down, left); noise sent 7 and 3 visits to the
        // weak moves, whose Q is no better than the best move's.
        let r = RootStats { animal: 0, visits: [22, 7, 3, 0, 0], q: [0.30, 0.28, 0.25, 0.0, 0.0], prior: [0.9, 0.05, 0.05, 0.0, 0.0], value: 0.3, legal: 0b00111, ..RootStats::default() };
        let k = 1.5 * 32f32.sqrt();
        let bound = 0.30 + k * 0.9 / 23.0;
        let keep = |q: f32| (k * 0.05 / (bound - q) - 1.0).ceil().max(0.0) as u32;
        let v = r.pruned_visits(1.5);
        assert_eq!(v, [22, keep(0.28), keep(0.25), 0, 0]);
        assert!(v[1] < 7 && v[2] < 3, "{v:?}");
        let p = r.pruned_policy(1.5);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6 && p[0] > r.policy()[0]);
        // A weak-prior move that turned out better than the best move's bound keeps its visits.
        let found = RootStats { q: [0.30, 0.95, 0.25, 0.0, 0.0], ..r.clone() };
        assert_eq!(found.pruned_visits(1.5)[1], 7);
        // Nothing to prune without visits; the prior is normalised over the legal actions.
        assert_eq!(RootStats { visits: [0; N_ACTIONS], ..r.clone() }.pruned_visits(1.5), [0; N_ACTIONS]);
        let scaled = RootStats { prior: [0.45, 0.025, 0.025, 0.3, 0.2], ..r.clone() };
        assert_eq!(scaled.pruned_visits(1.5), v);
    }

    /// Without noise the visits were allocated by the same PUCT rule the pruning applies, so it
    /// removes (almost) nothing: compared over real searches with a peaked toy prior.
    #[test]
    fn pruning_leaves_a_noise_free_search_nearly_unchanged() {
        struct Peaked;
        impl Evaluator for Peaked {
            fn evaluate(&mut self, game: &Game, animals: &[usize], out: &mut [Eval]) {
                for (k, &i) in animals.iter().enumerate() {
                    let a = &game.animals[i];
                    out[k] = Eval { prior: [0.6, 0.2, 0.1, 0.1, 0.0], value: ((a.x * 7 + a.y * 3) % 11) as f32 / 11.0 - 0.5, ret: 0.0 };
                }
            }
        }
        let mut game = Game::new(&Settings::competition(), 13);
        let (mut total, mut removed, mut removed_noisy) = (0u32, 0u32, 0u32);
        for t in 0..40 {
            for i in 0..4 {
                let legal = legal_mask(&game, i) & 0xf;
                let a = (0..4).filter(|a| legal & (1 << a) != 0).nth(t % legal.count_ones().max(1) as usize).unwrap_or(0);
                game.enqueue(i, a as u8 + 1);
            }
            game.tick();
            if t % 4 != 3 {
                continue;
            }
            let cfg = SearchConfig { sims: 64, dirichlet_alpha: 0.5, dirichlet_frac: 0.25, ..SearchConfig::default() };
            let mut s = Search::new(cfg.clone(), t as u64);
            for noise in [false, true] {
                let r = s.run(&game, &[0, 1, 2, 3], &mut Peaked, noise);
                for root in &r.roots {
                    let gone = root.visits.iter().sum::<u32>() - root.pruned_visits(cfg.c_puct).iter().sum::<u32>();
                    if noise {
                        removed_noisy += gone;
                    } else {
                        total += root.visits.iter().sum::<u32>();
                        removed += gone;
                    }
                }
            }
        }
        println!("pruning removed {removed} of {total} noise-free visits, {removed_noisy} of the noised searches' visits");
        // Measured: 51 of 2560 noise-free visits (2.0%), 254 noised.
        assert!(removed * 20 <= total, "pruning removed {removed} of {total} visits of noise-free searches");
        assert!(removed_noisy > 3 * removed.max(1), "pruning removed {removed_noisy} noised visits vs {removed} noise-free");
    }

    #[test]
    fn decoupled_search_gives_every_animal_a_policy() {
        let mut game = Game::new(&Settings::competition(), 21);
        for _ in 0..3 {
            game.tick();
        }
        let mut ev = Fixed { prior: [0.2; 5], value: 0.1 };
        let mut s = Search::new(SearchConfig { sims: 100, ..SearchConfig::default() }, 4);
        let r = s.run(&game, &[0, 1, 2, 3], &mut ev, true);
        assert_eq!(r.roots.len(), 4);
        for root in &r.roots {
            assert_eq!(root.visits.iter().sum::<u32>(), 100);
            let p = root.policy();
            assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
        assert!(r.mean_depth > 1.0, "depth {}", r.mean_depth);
    }
}
