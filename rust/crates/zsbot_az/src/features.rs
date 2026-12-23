//! The network input: one animal's view of a [`Game`] (feature set [`FEATURE_VERSION`]).
//!
//! # Where the input comes from
//!
//! The encoder reads a `Game`, but only the parts a bot can know: everything in the
//! [`Observation`](zsbots::obs::Observation) (cells, positions, scores, viability, held/active
//! power-ups, zookeeper positions) plus the hidden fields the tracker (`zstracker`) reconstructs
//! from the observation stream: streak multiplier and missed-pellet counter of every animal,
//! zookeeper target and retarget counter, every animal's current direction, and the respawn
//! estimate of eaten pellets, and the power-up countdown (`ticks_until_powerup`, which the
//! tracker estimates from the power-ups it has seen appear). It never reads the engine RNG, the
//! other spawn timers, command queues, command stamps or the cumulative counters
//! (`ticks_on_spawn`, `power_ups_used`). Self-play searches from the true state, so the generator
//! puts the tracker's countdown into its search roots (`selfplay`).
//! `tests/encoder.rs` checks this by changing every field the encoder must not read.
//!
//! In self-play each animal's training input comes from its own tracker's
//! [`root`](zstracker::Tracker::root) (exactly what the bot computes at play time); inside a
//! search the same function encodes simulated states.
//!
//! # Layout
//!
//! * `planes`: [`plane::COUNT`] x `S` x `S` (`S = 2 * radius + 1`, channel-major like PyTorch's
//!   NCHW): an egocentric crop centred on the animal. Animals wrap around the map edges, so the
//!   crop wraps too (cell `(x + dx) mod W, (y + dy) mod H`); zookeepers do not wrap, which is
//!   what the zookeeper-distance planes encode (their BFS never crosses an edge).
//! * `scalars`: [`N_SCALARS`] values, see [`scalar_names`]. Opponents appear in a canonical
//!   order that does not depend on seats: by score (highest first), ties by seat distance from
//!   the encoded animal (`(j - me) mod n`). Zookeepers by their maze distance to the animal.
//!
//! Distances come from breadth-first searches on the exact map: per animal with wrap, capped
//! at [`ANIMAL_CAP`] (and, for the per-direction features, the set of first moves that start
//! a shortest path to each cell, so ties are handled symmetrically), per zookeeper without
//! wrap (capped at [`ZK_CAP`]). The maze is static, so a distance field depends only on its
//! source cell: the encoder caches one BFS per source cell (keyed by maze content, so tracker
//! roots share the cache with the true game) and a warm cache costs no BFS at all.
//! Measured (`zs-az-tool encode-bench`, 2 greedy games, loaded machine): one BFS miss 13 us
//! (animal) / 3.6 us (zookeeper); `prepare` 25 us and `encode` of all four animals 86 us per
//! state, versus 430-580 us + 200-270 us with uncached full-map BFS.
//! One [`Encoder::prepare`] per state finds them for every animal and zookeeper, after which
//! [`Encoder::encode`] fills any animal's input.
//!
//! # Mirror symmetry
//!
//! Generated maps are mirror-symmetric in x and in y (`mapgen`: a quadrant mirrored twice), so
//! mirroring a whole game gives a valid game. In the encoding that is a flip of the crop plus a
//! permutation of the directional scalars and a sign flip of the relative offsets;
//! [`scalar_layout`] lists them (the training code uses it for augmentation). The rules are
//! mirror-symmetric except for the zookeepers' A* tie-breaks among equally long paths.

use serde_json::{json, Value};
use std::sync::Arc;
use zooscape::engine::game::{cell, Game, Shared};
use zooscape::engine::settings::PowerUpType;

/// Bumped whenever the meaning or order of any input changes.
pub const FEATURE_VERSION: u32 = 2;

/// Network actions: Up, Down, Left, Right, UseItem (engine action = index + 1).
pub const N_ACTIONS: usize = 5;
pub const USE: usize = 4;
pub const ACTION_NAMES: [&str; N_ACTIONS] = ["up", "down", "left", "right", "use"];
/// `(dx, dy)` of the four moves in network order.
pub const DXY: [(i32, i32); 4] = [(0, -1), (0, 1), (-1, 0), (1, 0)];

/// "Not reached" in a distance field.
pub const FAR: u16 = u16::MAX;
/// Zookeeper BFS radius (cells farther away count as far).
pub const ZK_CAP: u16 = 16;
/// Animal BFS radius (per-direction features, distances to opponents and the distance planes
/// look no farther).
pub const ANIMAL_CAP: u16 = 32;
const NONE: u32 = u32::MAX;
/// Range of the danger plane (cells within this many zookeeper steps are marked).
const DANGER_RANGE: f32 = 12.0;

pub mod plane {
    pub const WALL: usize = 0;
    pub const PELLET: usize = 1;
    pub const POWER_PELLET: usize = 2;
    pub const CLOAK: usize = 3;
    pub const SCAVENGER: usize = 4;
    pub const BMJ: usize = 5;
    /// Eaten pellet expected back: `1 - (respawn_tick - now) / 100`, clamped to `[0, 1]`.
    pub const RESPAWN: usize = 6;
    pub const ZOOKEEPER: usize = 7;
    /// `max_z (1 - d_z / 12)` with `d_z` the zookeeper's maze distance (no wrap).
    pub const DANGER: usize = 8;
    /// `1 - d / (2 * radius)` for cells this animal reaches within `2 * radius` steps.
    pub const MY_DIST: usize = 9;
    /// Opponents in canonical order (three planes).
    pub const OPP0: usize = 10;
    /// `clamp((d_nearest_opponent - d_me) / 6, -1, 1)` where anyone reaches the cell.
    pub const TERRITORY: usize = 13;
    /// Zookeepers whose current target is this animal.
    pub const CHASER: usize = 14;
    pub const COUNT: usize = 15;
    pub const NAMES: [&str; COUNT] = [
        "wall", "pellet", "power_pellet", "cloak", "scavenger", "bmj", "respawn", "zookeeper",
        "danger", "my_dist", "opp0", "opp1", "opp2", "territory", "chaser",
    ];
}

// ---- scalar layout -------------------------------------------------------------------------

pub const G_TICK: usize = 0;
pub const G_ENDGAME: usize = 1;
pub const G_ZOOKEEPERS: usize = 2;
pub const G_PELLETS: usize = 3;
pub const G_RANK: usize = 4;
pub const G_TIED: usize = 5;
pub const N_GLOBAL: usize = 6;

pub const ME: usize = N_GLOBAL; // 6
pub const ME_SCORE: usize = ME;
pub const ME_STREAK: usize = ME + 1;
pub const ME_MISSED: usize = ME + 2; // one-hot 0, 1, 2, 3+
pub const ME_HELD: usize = ME + 6; // cloak, scavenger, bmj
pub const ME_ACTIVE: usize = ME + 9; // cloak, scavenger, bmj
pub const ME_ACTIVE_TICKS: usize = ME + 12;
pub const ME_VIABLE: usize = ME + 13;
pub const ME_CAGED: usize = ME + 14;
pub const ME_DIR: usize = ME + 15; // idle, up, down, left, right
pub const ME_SCAV_PELLETS: usize = ME + 20;
pub const ME_SCAV_POWER: usize = ME + 21;
pub const ME_NEAREST_PELLET: usize = ME + 22;
pub const N_ME: usize = 23;

pub const DIRF: usize = ME + N_ME; // 29
pub const DIR_LEGAL: usize = 0;
pub const DIR_NEAR_PELLET: usize = 1;
pub const DIR_P6: usize = 2;
pub const DIR_P12: usize = 3;
pub const DIR_P24: usize = 4;
pub const DIR_NEAR_POWER: usize = 5;
pub const DIR_DANGER: usize = 6;
pub const DIR_TERR12: usize = 7;
pub const N_DIRF: usize = 8;

pub const OPP: usize = DIRF + 4 * N_DIRF; // 61
pub const OPP_PRESENT: usize = 0;
pub const OPP_SCORE_DIFF: usize = 1;
pub const OPP_STREAK: usize = 2;
pub const OPP_VIABLE: usize = 3;
pub const OPP_CAGED: usize = 4;
pub const OPP_HELD: usize = 5; // 3
pub const OPP_ACTIVE: usize = 8; // 3
pub const OPP_DIST: usize = 11;
pub const OPP_DX: usize = 12;
pub const OPP_DY: usize = 13;
pub const OPP_DIR: usize = 14; // up, down, left, right
pub const N_OPPF: usize = 18;

pub const ZK: usize = OPP + 3 * N_OPPF; // 115
pub const ZK_PRESENT: usize = 0;
pub const ZK_DIST: usize = 1;
pub const ZK_MANHATTAN: usize = 2;
pub const ZK_TGT_ME: usize = 3;
pub const ZK_TGT_OTHER: usize = 4;
pub const ZK_TGT_NONE: usize = 5;
pub const ZK_COUNTER: usize = 6;
pub const ZK_DX: usize = 7;
pub const ZK_DY: usize = 8;
pub const ZK_CLOSEST_ME: usize = 9;
pub const ZK_DIR: usize = 10; // up, down, left, right
pub const N_ZKF: usize = 14;
pub const MAX_ZK_FEATURES: usize = 4;

// Feature set 2: the next power-up, the power-ups on the map, and where a Scavenger pays.
pub const PU: usize = ZK + MAX_ZK_FEATURES * N_ZKF; // 171
/// Expected ticks until the next power-up / 50, and `exp(-ticks / 10)`.
pub const PU_ETA: usize = PU;
pub const PU_SOON: usize = PU + 1;
/// Chance of being the closest animal to a power-up that appears now ([`Encoder::race`]).
pub const PU_RACE: usize = PU + 2;
/// Per power-up type (power pellet, cloak, Scavenger, juice), the nearest one: present,
/// `1 - d / 64` and `clamp((d_nearest_opponent - d) / 8, -1, 1)` (walking distances, no cap).
pub const PU_KIND: usize = PU + 3;
pub const N_PU_KINDS: usize = 4;
pub const N_PU_KINDF: usize = 3;
pub const PDIR: usize = PU_KIND + N_PU_KINDS * N_PU_KINDF; // 186
/// Per direction: [`PU_RACE`] after the move; whether the move starts a shortest path to the
/// nearest power-up of each type; the best Scavenger box within [`BOX_RANGE`] steps that way.
pub const PDIR_RACE: usize = 0;
pub const PDIR_TOWARDS: usize = 1; // 4 types
pub const PDIR_BOX: usize = 5;
pub const N_PDIRF: usize = 6;

pub const N_SCALARS: usize = PDIR + 4 * N_PDIRF; // 210
/// Steps to look for a dense Scavenger box, and the discount per step.
pub const BOX_RANGE: u16 = 14;
const BOX_DECAY: f32 = 0.98;

/// Names of the scalars in order (for docs, the shard header and debugging).
pub fn scalar_names() -> Vec<String> {
    let mut n: Vec<String> = ["tick", "endgame", "zookeepers", "pellets_left", "rank", "tied"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    for s in [
        "score", "streak", "missed0", "missed1", "missed2", "missed3", "held_cloak", "held_scav",
        "held_bmj", "active_cloak", "active_scav", "active_bmj", "active_ticks", "viable", "caged",
        "dir_idle", "dir_up", "dir_down", "dir_left", "dir_right", "scav_box_pellets",
        "scav_box_power", "nearest_pellet",
    ] {
        n.push(format!("me.{s}"));
    }
    for d in ["up", "down", "left", "right"] {
        for s in ["legal", "near_pellet", "p6", "p12", "p24", "near_power", "danger", "terr12"] {
            n.push(format!("dir_{d}.{s}"));
        }
    }
    for k in 0..3 {
        for s in [
            "present", "score_diff", "streak", "viable", "caged", "held_cloak", "held_scav",
            "held_bmj", "active_cloak", "active_scav", "active_bmj", "dist", "dx", "dy", "dir_up",
            "dir_down", "dir_left", "dir_right",
        ] {
            n.push(format!("opp{k}.{s}"));
        }
    }
    for k in 0..MAX_ZK_FEATURES {
        for s in [
            "present", "dist", "manhattan", "tgt_me", "tgt_other", "tgt_none", "counter", "dx", "dy",
            "closest_me", "dir_up", "dir_down", "dir_left", "dir_right",
        ] {
            n.push(format!("zk{k}.{s}"));
        }
    }
    for s in ["pu.eta", "pu.soon", "pu.race"] {
        n.push(s.to_string());
    }
    for k in ["pellet", "cloak", "scav", "bmj"] {
        for s in ["present", "near", "margin"] {
            n.push(format!("pu_{k}.{s}"));
        }
    }
    for d in ["up", "down", "left", "right"] {
        for s in ["race", "to_pellet", "to_cloak", "to_scav", "to_bmj", "box"] {
            n.push(format!("pdir_{d}.{s}"));
        }
    }
    debug_assert_eq!(n.len(), N_SCALARS);
    n
}

/// Which scalars change under a mirror: `dir_groups` are `[up, down, left, right]` index
/// quadruples (an x-mirror swaps left/right, a y-mirror up/down), `x_sign` / `y_sign` are
/// offsets that change sign under the x / y mirror.
pub fn scalar_layout() -> Value {
    let mut groups: Vec<[usize; 4]> = vec![[ME_DIR + 1, ME_DIR + 2, ME_DIR + 3, ME_DIR + 4]];
    for f in 0..N_DIRF {
        groups.push([DIRF + f, DIRF + N_DIRF + f, DIRF + 2 * N_DIRF + f, DIRF + 3 * N_DIRF + f]);
    }
    for f in 0..N_PDIRF {
        groups.push([PDIR + f, PDIR + N_PDIRF + f, PDIR + 2 * N_PDIRF + f, PDIR + 3 * N_PDIRF + f]);
    }
    let mut x_sign = Vec::new();
    let mut y_sign = Vec::new();
    for k in 0..3 {
        let b = OPP + k * N_OPPF;
        groups.push([b + OPP_DIR, b + OPP_DIR + 1, b + OPP_DIR + 2, b + OPP_DIR + 3]);
        x_sign.push(b + OPP_DX);
        y_sign.push(b + OPP_DY);
    }
    for k in 0..MAX_ZK_FEATURES {
        let b = ZK + k * N_ZKF;
        groups.push([b + ZK_DIR, b + ZK_DIR + 1, b + ZK_DIR + 2, b + ZK_DIR + 3]);
        x_sign.push(b + ZK_DX);
        y_sign.push(b + ZK_DY);
    }
    json!({
        "feature_version": FEATURE_VERSION,
        "planes": plane::NAMES,
        "scalars": scalar_names(),
        "dir_groups": groups,
        "x_sign": x_sign,
        "y_sign": y_sign,
        "actions": ACTION_NAMES,
    })
}

/// `sign(x) * ln(1 + |x|)`.
#[inline]
pub fn symlog(x: f64) -> f64 {
    x.signum() * x.abs().ln_1p()
}

/// One cached BFS from a source cell: dense distances (`FAR8` beyond the cap or unreachable)
/// and the reached cells in BFS order, each packed as `cell | dist << 16 | first_moves << 24`.
struct SrcBfs {
    dist: Box<[u8]>,
    order: Vec<u32>,
}

const FAR8: u8 = u8::MAX;

/// One cell's view of the engine's spawn cells (`Shared::spawn_cells` order): walking distance
/// (no cap; `FAR8` unreachable) and `0xff` where a spawn is ruled out because an animal here would be
/// within the engine's distance from players.
struct SpawnRow {
    dist: Box<[u8]>,
    near: Box<[u8]>,
}

/// Static per-map data: neighbour lists and, filled lazily, the BFS of every source cell that
/// has been needed so far (the maze never changes, so a distance field depends only on its
/// source: after warm-up a state costs no BFS at all).
struct MapCache {
    shared: Arc<Shared>,
    w: i32,
    h: i32,
    /// Traversable neighbour in each direction with wrap (animal moves), else `NONE`. Defined
    /// for every cell, also walls and cages (an animal starts in its cage).
    nbr_wrap: Vec<[u32; 4]>,
    /// The same without wrap (zookeepers).
    nbr_zk: Vec<[u32; 4]>,
    initial_pellets: u32,
    animal: Vec<Option<Box<SrcBfs>>>,
    zk: Vec<Option<Box<[u8]>>>,
    /// Per source cell, filled lazily like `animal`.
    spawn: Vec<Option<Box<SpawnRow>>>,
    scratch_dist: Vec<u16>,
    scratch_mask: Vec<u8>,
    scratch_order: Vec<u32>,
}

impl MapCache {
    fn new(shared: &Arc<Shared>) -> MapCache {
        let (w, h) = (shared.width, shared.height);
        let n = (w * h) as usize;
        assert!(n < 1 << 16, "map too large for the packed BFS cache");
        let mut nbr_wrap = vec![[NONE; 4]; n];
        let mut nbr_zk = vec![[NONE; 4]; n];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                for (d, &(dx, dy)) in DXY.iter().enumerate() {
                    let (rx, ry) = (x + dx, y + dy);
                    let (wx, wy) = (rx.rem_euclid(w), ry.rem_euclid(h));
                    let j = (wy * w + wx) as usize;
                    if shared.traversable[j] {
                        nbr_wrap[i][d] = j as u32;
                        if rx == wx && ry == wy {
                            nbr_zk[i][d] = j as u32;
                        }
                    }
                }
            }
        }
        let initial_pellets = shared.initial_cells.iter().filter(|&&c| c == cell::PELLET).count() as u32;
        MapCache {
            shared: shared.clone(),
            w,
            h,
            nbr_wrap,
            nbr_zk,
            initial_pellets,
            animal: (0..n).map(|_| None).collect(),
            zk: (0..n).map(|_| None).collect(),
            spawn: (0..n).map(|_| None).collect(),
            scratch_dist: vec![FAR; n],
            scratch_mask: vec![0; n],
            scratch_order: Vec::with_capacity(n),
        }
    }

    fn ensure_animal(&mut self, src: usize) {
        if self.animal[src].is_some() {
            return;
        }
        bfs(&self.nbr_wrap, src, ANIMAL_CAP, &mut self.scratch_dist, Some(&mut self.scratch_mask), &mut self.scratch_order);
        let mut dist = vec![FAR8; self.scratch_dist.len()].into_boxed_slice();
        let mut order = Vec::with_capacity(self.scratch_order.len());
        for &c in &self.scratch_order {
            let d = self.scratch_dist[c as usize];
            dist[c as usize] = d as u8;
            order.push(c | (d as u32) << 16 | (self.scratch_mask[c as usize] as u32) << 24);
        }
        self.animal[src] = Some(Box::new(SrcBfs { dist, order }));
    }

    fn ensure_spawn(&mut self, src: usize) {
        if self.spawn[src].is_some() {
            return;
        }
        bfs(&self.nbr_wrap, src, FAR8 as u16 - 1, &mut self.scratch_dist, None, &mut self.scratch_order);
        let dist = self.shared.spawn_cells.iter().map(|&c| self.scratch_dist[c as usize].min(FAR8 as u16) as u8).collect();
        let (x, y) = (src as i32 % self.w, src as i32 / self.w);
        let r = self.shared.settings.power_ups.distance_from_players;
        let near = self.shared.spawn_xy.iter().map(|&(cx, cy)| if (cx - x) * (cx - x) + (cy - y) * (cy - y) <= r * r { 0xff } else { 0 }).collect();
        self.spawn[src] = Some(Box::new(SpawnRow { dist, near }));
    }

    #[inline]
    fn srow(&self, src: usize) -> &SpawnRow {
        self.spawn[src].as_deref().expect("spawn row not prepared")
    }

    fn ensure_zk(&mut self, src: usize) {
        if self.zk[src].is_some() {
            return;
        }
        bfs(&self.nbr_zk, src, ZK_CAP, &mut self.scratch_dist, None, &mut self.scratch_order);
        let mut dist = vec![FAR8; self.scratch_dist.len()].into_boxed_slice();
        for &c in &self.scratch_order {
            dist[c as usize] = self.scratch_dist[c as usize] as u8;
        }
        self.zk[src] = Some(dist);
    }

    #[inline]
    fn adist(&self, src: usize) -> &SrcBfs {
        self.animal[src].as_deref().expect("animal BFS not prepared")
    }

    #[inline]
    fn zdist(&self, src: usize) -> &[u8] {
        self.zk[src].as_deref().expect("zookeeper BFS not prepared")
    }
}

/// BFS from `src` over `nbr` (`dist` and `order` are overwritten; `mask`, if given, gets the
/// set of first moves on shortest paths). Cells farther than `cap` are not reached.
fn bfs(nbr: &[[u32; 4]], src: usize, cap: u16, dist: &mut [u16], mut mask: Option<&mut [u8]>, order: &mut Vec<u32>) {
    dist.fill(FAR);
    if let Some(m) = mask.as_deref_mut() {
        m.fill(0);
    }
    order.clear();
    dist[src] = 0;
    order.push(src as u32);
    if cap == 0 {
        return;
    }
    // First ring: the move itself is the label.
    for (d, &v) in nbr[src].iter().enumerate() {
        if v == NONE {
            continue;
        }
        let v = v as usize;
        if dist[v] == FAR {
            dist[v] = 1;
            order.push(v as u32);
        }
        if dist[v] == 1 {
            if let Some(m) = mask.as_deref_mut() {
                m[v] |= 1 << d;
            }
        }
    }
    let mut head = 1;
    match mask {
        Some(m) => {
            while head < order.len() {
                let u = order[head] as usize;
                head += 1;
                let du = dist[u];
                if du >= cap {
                    continue;
                }
                let mu = m[u];
                for &v in &nbr[u] {
                    if v == NONE {
                        continue;
                    }
                    let v = v as usize;
                    if dist[v] == FAR {
                        dist[v] = du + 1;
                        m[v] = mu;
                        order.push(v as u32);
                    } else if dist[v] == du + 1 {
                        m[v] |= mu;
                    }
                }
            }
        }
        None => {
            while head < order.len() {
                let u = order[head] as usize;
                head += 1;
                let du = dist[u];
                if du >= cap {
                    continue;
                }
                for &v in &nbr[u] {
                    if v != NONE && dist[v as usize] == FAR {
                        dist[v as usize] = du + 1;
                        order.push(v);
                    }
                }
            }
        }
    }
}

/// Legal network actions of animal `i` as a bit mask: a move is legal if the (wrapped) target
/// cell is traversable, `UseItem` if the animal holds a power-up. Never empty: an animal with
/// no legal move (cannot happen on generated maps) gets all four moves.
pub fn legal_mask(game: &Game, i: usize) -> u8 {
    let a = &game.animals[i];
    let (w, h) = (game.width(), game.height());
    let mut m = 0u8;
    for (d, &(dx, dy)) in DXY.iter().enumerate() {
        let (x, y) = ((a.x + dx).rem_euclid(w), (a.y + dy).rem_euclid(h));
        if game.shared.traversable[(y * w + x) as usize] {
            m |= 1 << d;
        }
    }
    if m == 0 {
        m = 0b1111;
    }
    if a.held.is_some() {
        m |= 1 << USE;
    }
    m
}

fn kind_slot(kind: PowerUpType) -> Option<usize> {
    match kind {
        PowerUpType::ChameleonCloak => Some(0),
        PowerUpType::Scavenger => Some(1),
        PowerUpType::BigMooseJuice => Some(2),
        PowerUpType::PowerPellet => None,
    }
}

/// Canonical opponent order for animal `me`: score descending, ties by seat distance.
pub fn opponent_order(game: &Game, me: usize) -> Vec<usize> {
    let n = game.animals.len();
    let mut opp: Vec<usize> = (0..n).filter(|&j| j != me).collect();
    opp.sort_by_key(|&j| (std::cmp::Reverse(game.animals[j].score), (j + n - me) % n));
    opp
}

/// Wrapped offset `to - from` in `[-(len / 2), len / 2]`.
#[inline]
fn wrap_delta(from: i32, to: i32, len: i32) -> i32 {
    let d = (to - from).rem_euclid(len);
    if d > len / 2 {
        d - len
    } else {
        d
    }
}

/// Over the spawn cells: how many are open to a power-up, and twice the number this animal is
/// nearest to (a tie counts one).
#[inline(always)]
fn count_race_body(dist: &[u8], near: &[u8], open: &[u8], opp_dist: &[u8], opp_near: &[u8]) -> (u32, u32) {
    let n = open.len();
    let (dist, near, opp_dist, opp_near) = (&dist[..n], &near[..n], &opp_dist[..n], &opp_near[..n]);
    let (mut total, mut wins2) = (0u32, 0u32);
    let mut k = 0;
    while k < n {
        let end = (k + 64).min(n); // at most 128 per block: the byte counters cannot overflow
        let (mut t, mut w) = (0u8, 0u8);
        for j in k..end {
            let valid = open[j] & !near[j] & !opp_near[j] & 1;
            t += valid;
            w += valid * ((dist[j] < opp_dist[j]) as u8 + (dist[j] <= opp_dist[j]) as u8);
        }
        total += t as u32;
        wins2 += w as u32;
        k = end;
    }
    (total, wins2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_race_avx2(dist: &[u8], near: &[u8], open: &[u8], opp_dist: &[u8], opp_near: &[u8]) -> (u32, u32) {
    count_race_body(dist, near, open, opp_dist, opp_near)
}

/// [`count_race_body`], compiled for AVX2 where the CPU has it (the same integer arithmetic).
fn count_race(dist: &[u8], near: &[u8], open: &[u8], opp_dist: &[u8], opp_near: &[u8]) -> (u32, u32) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // Safety: the CPU has AVX2.
        return unsafe { count_race_avx2(dist, near, open, opp_dist, opp_near) };
    }
    count_race_body(dist, near, open, opp_dist, opp_near)
}

/// Computes what a state needs once ([`Encoder::prepare`]: cached distance fields of every
/// animal and zookeeper, the respawn plane) and then the input of any animal
/// ([`Encoder::encode`]). One per thread; its BFS cache lives as long as the map does.
pub struct Encoder {
    pub radius: usize,
    map: Option<MapCache>,
    /// Cell of each animal / zookeeper of the prepared state.
    apos: Vec<usize>,
    zpos: Vec<usize>,
    /// The respawn plane of the whole map.
    respawn: Vec<f32>,
    respawn_cells: Vec<u32>,
    /// `0xff` for the spawn cells where the engine could put a power-up now, animals aside.
    spawn_open: Vec<u8>,
    /// Power-ups on the map: spawn-cell index and type (`PU_KIND` order).
    power_ups: Vec<(u32, u8)>,
    /// Summed-area table (`(w + 1) x (h + 1)`) of what a Scavenger scores: pellets 1, power
    /// pellets 10.
    sat: Vec<i32>,
    prepared: bool,
}

impl Encoder {
    pub fn new(radius: usize) -> Encoder {
        assert!((1..=25).contains(&radius), "crop radius {radius} out of range");
        Encoder { radius, map: None, apos: Vec::new(), zpos: Vec::new(), respawn: Vec::new(), respawn_cells: Vec::new(), spawn_open: Vec::new(), power_ups: Vec::new(), sat: Vec::new(), prepared: false }
    }

    pub fn side(&self) -> usize {
        2 * self.radius + 1
    }

    pub fn plane_len(&self) -> usize {
        plane::COUNT * self.side() * self.side()
    }

    /// Keeps the BFS cache when `shared` describes the same maze as the cached map (tracker
    /// roots each carry their own copy of the static map), else starts a new cache.
    fn ensure_map(&mut self, shared: &Arc<Shared>) {
        match &mut self.map {
            Some(m) if Arc::ptr_eq(&m.shared, shared) => {}
            Some(m) if m.w == shared.width && m.h == shared.height && m.shared.traversable == shared.traversable => {
                m.initial_pellets = shared.initial_cells.iter().filter(|&&c| c == cell::PELLET).count() as u32;
                m.shared = shared.clone();
            }
            _ => {
                self.map = Some(MapCache::new(shared));
                self.prepared = false;
            }
        }
    }

    /// Number of source cells whose BFS is cached (animal, zookeeper).
    pub fn cached_sources(&self) -> (usize, usize) {
        self.map.as_ref().map_or((0, 0), |m| (m.animal.iter().filter(|e| e.is_some()).count(), m.zk.iter().filter(|e| e.is_some()).count()))
    }

    /// Distance fields for every animal and zookeeper of `game`, and the respawn plane.
    pub fn prepare(&mut self, game: &Game) {
        self.ensure_map(&game.shared);
        let map = self.map.as_mut().expect("map");
        let n = (map.w * map.h) as usize;
        self.apos.clear();
        for a in &game.animals {
            let src = (a.y * map.w + a.x) as usize;
            map.ensure_animal(src);
            map.ensure_spawn(src);
            for d in 0..4 {
                let nb = map.nbr_wrap[src][d];
                if nb != NONE {
                    map.ensure_spawn(nb as usize);
                }
            }
            self.apos.push(src);
        }
        self.zpos.clear();
        for zk in &game.zookeepers {
            let src = (zk.y * map.w + zk.x) as usize;
            map.ensure_zk(src);
            self.zpos.push(src);
        }
        if self.respawn.len() != n {
            self.respawn = vec![0.0; n];
            self.respawn_cells.clear();
        }
        for &c in &self.respawn_cells {
            self.respawn[c as usize] = 0.0;
        }
        self.respawn_cells.clear();
        for r in &game.respawn {
            let c = r.cell as usize;
            if c < n && game.cells[c] == cell::EMPTY {
                let v = (1.0 - (r.tick - game.tick) as f32 / 100.0).clamp(0.0, 1.0);
                if v > self.respawn[c] {
                    self.respawn[c] = v;
                }
                self.respawn_cells.push(c as u32);
            }
        }
        // Where the next power-up can appear (`GameStateService.IsValidPowerUpSpawnPoint` without
        // the animals, which `race` adds), the power-ups there are, and the Scavenger table.
        self.power_ups.clear();
        self.spawn_open.clear();
        for (k, &c) in game.shared.spawn_cells.iter().enumerate() {
            let v = game.cells[c as usize];
            self.spawn_open.push(if matches!(v, cell::EMPTY | cell::PELLET) { 0xff } else { 0 });
            let kind = match v {
                cell::POWER_PELLET => 0,
                cell::CHAMELEON_CLOAK => 1,
                cell::SCAVENGER => 2,
                cell::BIG_MOOSE_JUICE => 3,
                _ => continue,
            };
            self.power_ups.push((k as u32, kind));
        }
        let r = game.shared.settings.power_ups.distance_from_other_power_ups;
        for &(k, _) in &self.power_ups {
            let (px, py) = game.shared.spawn_xy[k as usize];
            for (open, &(x, y)) in self.spawn_open.iter_mut().zip(&game.shared.spawn_xy) {
                *open &= if (px - x).abs() <= r && (py - y).abs() <= r { 0 } else { 0xff };
            }
        }
        let (w, h) = (map.w as usize, map.h as usize);
        self.sat.resize((w + 1) * (h + 1), 0);
        for y in 0..h {
            let mut row = 0;
            for x in 0..w {
                row += match game.cells[y * w + x] {
                    cell::PELLET => 1,
                    cell::POWER_PELLET => 10,
                    _ => 0,
                };
                self.sat[(y + 1) * (w + 1) + x + 1] = self.sat[y * (w + 1) + x + 1] + row;
            }
        }
        self.prepared = true;
    }

    /// Chance that an animal on cell `src` is the closest one to a power-up that appears now, for
    /// the opponents whose nearest distances and exclusion mask are given (ties count half; the
    /// engine draws uniformly among the valid cells). `zsbot_beam::territory` uses the same rule.
    fn race(&self, src: usize, opp_dist: &[u8], opp_near: &[u8]) -> f32 {
        let row = self.map.as_ref().expect("map").srow(src);
        let (total, wins2) = count_race(&row.dist, &row.near, &self.spawn_open, opp_dist, opp_near);
        if total > 0 {
            wins2 as f32 / (2 * total) as f32
        } else {
            0.0
        }
    }

    /// What a Scavenger used on cell `c` scores per tick, in pellets (its box, clamped to the map).
    fn scavenger_box(&self, c: usize, reach: i32) -> i32 {
        let map = self.map.as_ref().expect("map");
        let (w, h) = (map.w, map.h);
        let (x, y) = (c as i32 % w, c as i32 / w);
        let (x0, x1) = ((x - reach).max(0), (x + reach).min(w - 1) + 1);
        let (y0, y1) = ((y - reach).max(0), (y + reach).min(h - 1) + 1);
        let at = |x: i32, y: i32| self.sat[(y * (w + 1) + x) as usize];
        at(x1, y1) - at(x0, y1) - at(x1, y0) + at(x0, y0)
    }

    /// Zookeeper `z`'s maze distance to cell `c` (no wrap; `FAR` beyond [`ZK_CAP`]).
    #[inline]
    pub fn zk_dist(&self, z: usize, c: usize) -> u16 {
        let d = self.map.as_ref().expect("prepared").zdist(self.zpos[z])[c];
        if d == FAR8 {
            FAR
        } else {
            d as u16
        }
    }

    /// Animal `k`'s maze distance to cell `c` (with wrap; `FAR` beyond [`ANIMAL_CAP`]).
    #[inline]
    pub fn animal_dist(&self, k: usize, c: usize) -> u16 {
        let d = self.map.as_ref().expect("prepared").adist(self.apos[k]).dist[c];
        if d == FAR8 {
            FAR
        } else {
            d as u16
        }
    }

    /// The input of animal `me` for the state last given to [`Encoder::prepare`].
    /// `planes.len() == self.plane_len()`, `scalars.len() == N_SCALARS`.
    pub fn encode(&self, game: &Game, me: usize, planes: &mut [f32], scalars: &mut [f32]) {
        assert!(self.prepared, "Encoder::encode before prepare");
        let map = self.map.as_ref().expect("map");
        let (w, h) = (map.w, map.h);
        let s = self.side();
        let r = self.radius as i32;
        let area = s * s;
        assert_eq!(planes.len(), plane::COUNT * area);
        assert_eq!(scalars.len(), N_SCALARS);
        planes.fill(0.0);
        scalars.fill(0.0);
        let na = game.animals.len();
        let nz = game.zookeepers.len();
        let a = &game.animals[me];
        let (mx, my) = (a.x, a.y);
        let opp = opponent_order(game, me);
        let mine = map.adist(self.apos[me]);
        let mydist: &[u8] = &mine.dist;
        let opp_dists: Vec<&[u8]> = opp.iter().map(|&j| &map.adist(self.apos[j]).dist[..]).collect();
        let zk_dists: Vec<&[u8]> = self.zpos.iter().map(|&z| map.zdist(z)).collect();
        let opp_min = |c: usize| -> u8 { opp_dists.iter().map(|d| d[c]).min().unwrap_or(FAR8) };
        let danger_at = |c: usize| -> f32 {
            let mut v = 0.0f32;
            for d in &zk_dists {
                let d = d[c];
                if d != FAR8 {
                    v = v.max(1.0 - d as f32 / DANGER_RANGE);
                }
            }
            v
        };
        let my_range = (2 * r) as f32;

        // ---- planes
        for cy in 0..s {
            let y = (my + cy as i32 - r).rem_euclid(h);
            for cx in 0..s {
                let x = (mx + cx as i32 - r).rem_euclid(w);
                let c = (y * w + x) as usize;
                let p = cy * s + cx;
                let contents = game.cells[c];
                if !game.shared.traversable[c] {
                    planes[plane::WALL * area + p] = 1.0;
                    continue;
                }
                match contents {
                    cell::PELLET => planes[plane::PELLET * area + p] = 1.0,
                    cell::POWER_PELLET => planes[plane::POWER_PELLET * area + p] = 1.0,
                    cell::CHAMELEON_CLOAK => planes[plane::CLOAK * area + p] = 1.0,
                    cell::SCAVENGER => planes[plane::SCAVENGER * area + p] = 1.0,
                    cell::BIG_MOOSE_JUICE => planes[plane::BMJ * area + p] = 1.0,
                    _ => {}
                }
                planes[plane::RESPAWN * area + p] = self.respawn[c];
                planes[plane::DANGER * area + p] = danger_at(c);
                let dm = mydist[c];
                if dm != FAR8 && (dm as f32) <= my_range {
                    planes[plane::MY_DIST * area + p] = 1.0 - dm as f32 / my_range;
                }
                let dopp = opp_min(c);
                if dm != FAR8 || dopp != FAR8 {
                    let t = if dm == FAR8 {
                        -1.0
                    } else if dopp == FAR8 {
                        1.0
                    } else {
                        ((dopp as f32 - dm as f32) / 6.0).clamp(-1.0, 1.0)
                    };
                    planes[plane::TERRITORY * area + p] = t;
                }
            }
        }
        let crop_pos = |x: i32, y: i32| -> Option<usize> {
            let dx = wrap_delta(mx, x, w);
            let dy = wrap_delta(my, y, h);
            if dx.abs() <= r && dy.abs() <= r {
                Some(((dy + r) as usize) * s + (dx + r) as usize)
            } else {
                None
            }
        };
        for zk in &game.zookeepers {
            if let Some(p) = crop_pos(zk.x, zk.y) {
                planes[plane::ZOOKEEPER * area + p] = 1.0;
                if zk.target == Some(me) {
                    planes[plane::CHASER * area + p] = 1.0;
                }
            }
        }
        for (k, &j) in opp.iter().enumerate().take(3) {
            let o = &game.animals[j];
            if let Some(p) = crop_pos(o.x, o.y) {
                planes[(plane::OPP0 + k) * area + p] = 1.0;
            }
        }

        // ---- global scalars
        let settings = &game.shared.settings;
        let max_ticks = settings.max_ticks.max(1) as f32;
        scalars[G_TICK] = game.tick as f32 / max_ticks;
        scalars[G_ENDGAME] = ((game.tick as f32 - (max_ticks - 200.0)) / 200.0).clamp(0.0, 1.0);
        scalars[G_ZOOKEEPERS] = nz as f32 / 4.0;
        scalars[G_PELLETS] = game.pellet_count as f32 / map.initial_pellets.max(1) as f32;
        let higher = opp.iter().filter(|&&j| game.animals[j].score > a.score).count();
        let tied = opp.iter().filter(|&&j| game.animals[j].score == a.score).count();
        scalars[G_RANK] = higher as f32 / 3.0;
        scalars[G_TIED] = tied as f32 / 3.0;

        // ---- me
        scalars[ME_SCORE] = (symlog(a.score as f64 / 20000.0) / 4.0) as f32;
        scalars[ME_STREAK] = ((a.streak_mult - 1.0) / 3.0) as f32;
        scalars[ME_MISSED + (a.streak_missed.clamp(0, 3) as usize)] = 1.0;
        if let Some(slot) = a.held.and_then(kind_slot) {
            scalars[ME_HELD + slot] = 1.0;
        }
        if let Some(act) = a.active {
            if let Some(slot) = kind_slot(act.kind) {
                scalars[ME_ACTIVE + slot] = 1.0;
            }
            scalars[ME_ACTIVE_TICKS] = act.ticks_remaining as f32 / 20.0;
        }
        scalars[ME_VIABLE] = a.viable as u8 as f32;
        scalars[ME_CAGED] = a.on_spawn() as u8 as f32;
        scalars[ME_DIR + (a.dir.min(4) as usize)] = 1.0;
        // Scavenger box (the engine's: clamped to the map, no wrap).
        {
            let value = game.shared.power_up_params[PowerUpType::Scavenger as usize].value;
            let (x0, x1) = ((mx - value).max(0), (mx + value).min(w - 1));
            let (y0, y1) = ((my - value).max(0), (my + value).min(h - 1));
            let (mut pellets, mut power) = (0u32, 0u32);
            for y in y0..=y1 {
                let row = (y * w) as usize;
                for x in x0..=x1 {
                    match game.cells[row + x as usize] {
                        cell::PELLET => pellets += 1,
                        cell::POWER_PELLET => power += 1,
                        _ => {}
                    }
                }
            }
            scalars[ME_SCAV_PELLETS] = pellets as f32 / 60.0;
            scalars[ME_SCAV_POWER] = power as f32 / 4.0;
        }

        // ---- per-direction features (from the first-move masks of our BFS)
        let mut near_pellet = [FAR; 4];
        let mut near_power = [FAR; 4];
        let mut cnt = [[0u32; 4]; 4]; // p6, p12, p24, terr12
        let mut nearest_pellet = FAR;
        let mut best_box = [0.0f32; 4];
        let mut decay = [1.0f32; BOX_RANGE as usize + 1];
        for d in 1..decay.len() {
            decay[d] = decay[d - 1] * BOX_DECAY;
        }
        let reach = game.shared.power_up_params[PowerUpType::Scavenger as usize].value;
        for &packed in mine.order.iter().skip(1) {
            let v = (packed & 0xffff) as usize;
            let d = ((packed >> 16) & 0xff) as u16;
            let m = (packed >> 24) as u8;
            if d <= BOX_RANGE {
                let b = self.scavenger_box(v, reach) as f32 * decay[d as usize];
                for (dir, best) in best_box.iter_mut().enumerate() {
                    if m & (1 << dir) != 0 {
                        *best = best.max(b);
                    }
                }
            }
            match game.cells[v] {
                cell::PELLET => {
                    nearest_pellet = nearest_pellet.min(d);
                    let ours = d <= 12 && (d as u8) < opp_min(v);
                    for dir in 0..4 {
                        if m & (1 << dir) == 0 {
                            continue;
                        }
                        near_pellet[dir] = near_pellet[dir].min(d);
                        if d <= 6 {
                            cnt[0][dir] += 1;
                        }
                        if d <= 12 {
                            cnt[1][dir] += 1;
                        }
                        if d <= 24 {
                            cnt[2][dir] += 1;
                        }
                        if ours {
                            cnt[3][dir] += 1;
                        }
                    }
                }
                cell::POWER_PELLET | cell::CHAMELEON_CLOAK | cell::SCAVENGER | cell::BIG_MOOSE_JUICE => {
                    for (dir, near) in near_power.iter_mut().enumerate() {
                        if m & (1 << dir) != 0 {
                            *near = (*near).min(d);
                        }
                    }
                }
                _ => {}
            }
        }
        let legal = legal_mask(game, me);
        let me_cell = (my * w + mx) as usize;
        for dir in 0..4 {
            let b = DIRF + dir * N_DIRF;
            scalars[b + DIR_LEGAL] = ((legal >> dir) & 1) as f32;
            if near_pellet[dir] != FAR {
                scalars[b + DIR_NEAR_PELLET] = 1.0 - (near_pellet[dir].min(32) as f32) / 32.0;
            }
            scalars[b + DIR_P6] = cnt[0][dir] as f32 / 6.0;
            scalars[b + DIR_P12] = cnt[1][dir] as f32 / 15.0;
            scalars[b + DIR_P24] = cnt[2][dir] as f32 / 40.0;
            if near_power[dir] != FAR {
                scalars[b + DIR_NEAR_POWER] = 1.0 - (near_power[dir].min(32) as f32) / 32.0;
            }
            let nb = map.nbr_wrap[me_cell][dir];
            if nb != NONE {
                scalars[b + DIR_DANGER] = danger_at(nb as usize);
            }
            scalars[b + DIR_TERR12] = cnt[3][dir] as f32 / 15.0;
        }
        if nearest_pellet != FAR {
            scalars[ME_NEAREST_PELLET] = 1.0 - (nearest_pellet.min(32) as f32) / 32.0;
        } else {
            scalars[ME_NEAREST_PELLET] = 0.0;
        }

        // ---- the next power-up and the ones on the map
        let eta = game.ticks_until_powerup.clamp(0, 75) as f32;
        scalars[PU_ETA] = eta / 50.0;
        scalars[PU_SOON] = (-eta / 10.0).exp();
        let ns = self.spawn_open.len();
        let (mut opp_dist, mut opp_near) = (vec![FAR8; ns], vec![0u8; ns]);
        for &j in &opp {
            let row = map.srow(self.apos[j]);
            for k in 0..ns {
                opp_dist[k] = opp_dist[k].min(row.dist[k]);
                opp_near[k] |= row.near[k];
            }
        }
        scalars[PU_RACE] = self.race(me_cell, &opp_dist, &opp_near);
        let my_row = map.srow(me_cell);
        let mut nearest = [FAR8; N_PU_KINDS];
        for &(k, kind) in &self.power_ups {
            nearest[kind as usize] = nearest[kind as usize].min(my_row.dist[k as usize]);
        }
        // Equally near power-ups of a type all count (the best margin, every direction): picking
        // one of them would depend on the cell order and break the mirror symmetry.
        for (kind, &d) in nearest.iter().enumerate() {
            if d != FAR8 {
                let b = PU_KIND + kind * N_PU_KINDF;
                scalars[b] = 1.0;
                scalars[b + 1] = 1.0 - d.min(64) as f32 / 64.0;
                scalars[b + 2] = -1.0;
            }
        }
        for &(k, kind) in &self.power_ups {
            let d = my_row.dist[k as usize];
            if d != FAR8 && d == nearest[kind as usize] {
                let margin = &mut scalars[PU_KIND + kind as usize * N_PU_KINDF + 2];
                *margin = margin.max(((opp_dist[k as usize] as f32 - d as f32) / 8.0).clamp(-1.0, 1.0));
            }
        }
        for dir in 0..4 {
            let b = PDIR + dir * N_PDIRF;
            let nb = map.nbr_wrap[me_cell][dir];
            if nb == NONE {
                continue;
            }
            scalars[b + PDIR_RACE] = self.race(nb as usize, &opp_dist, &opp_near);
            let row = map.srow(nb as usize);
            for &(k, kind) in &self.power_ups {
                let d = my_row.dist[k as usize];
                if d != FAR8 && d == nearest[kind as usize] && row.dist[k as usize] < d {
                    scalars[b + PDIR_TOWARDS + kind as usize] = 1.0;
                }
            }
            scalars[b + PDIR_BOX] = best_box[dir] / 60.0;
        }

        // ---- opponents
        for (k, &j) in opp.iter().enumerate().take(3) {
            let o = &game.animals[j];
            let b = OPP + k * N_OPPF;
            scalars[b + OPP_PRESENT] = 1.0;
            scalars[b + OPP_SCORE_DIFF] = (symlog((o.score as f64 - a.score as f64) / 20000.0) / 3.0) as f32;
            scalars[b + OPP_STREAK] = ((o.streak_mult - 1.0) / 3.0) as f32;
            scalars[b + OPP_VIABLE] = o.viable as u8 as f32;
            scalars[b + OPP_CAGED] = o.on_spawn() as u8 as f32;
            if let Some(slot) = o.held.and_then(kind_slot) {
                scalars[b + OPP_HELD + slot] = 1.0;
            }
            if let Some(slot) = o.active.and_then(|p| kind_slot(p.kind)) {
                scalars[b + OPP_ACTIVE + slot] = 1.0;
            }
            let d = mydist[(o.y * w + o.x) as usize];
            scalars[b + OPP_DIST] = if d == FAR8 { 1.0 } else { d as f32 / ANIMAL_CAP as f32 };
            scalars[b + OPP_DX] = wrap_delta(mx, o.x, w) as f32 / 25.0;
            scalars[b + OPP_DY] = wrap_delta(my, o.y, h) as f32 / 25.0;
            if (1..=4).contains(&o.dir) {
                scalars[b + OPP_DIR + (o.dir as usize - 1)] = 1.0;
            }
        }

        // ---- zookeepers, nearest first
        let mut zs: Vec<(u8, i32, usize)> = game
            .zookeepers
            .iter()
            .enumerate()
            .map(|(z, zk)| (zk_dists[z][me_cell], (zk.x - mx).abs() + (zk.y - my).abs(), z))
            .collect();
        zs.sort();
        for (k, &(d, manhattan, z)) in zs.iter().enumerate().take(MAX_ZK_FEATURES) {
            let zk = &game.zookeepers[z];
            let b = ZK + k * N_ZKF;
            scalars[b + ZK_PRESENT] = 1.0;
            scalars[b + ZK_DIST] = if d == FAR8 { 1.0 } else { d as f32 / ZK_CAP as f32 };
            scalars[b + ZK_MANHATTAN] = (manhattan.min(50) as f32) / 50.0;
            match zk.target {
                Some(t) if t == me => scalars[b + ZK_TGT_ME] = 1.0,
                Some(_) => scalars[b + ZK_TGT_OTHER] = 1.0,
                None => scalars[b + ZK_TGT_NONE] = 1.0,
            }
            scalars[b + ZK_COUNTER] = (zk.ticks_since_target.clamp(0, 20) as f32) / 20.0;
            scalars[b + ZK_DX] = ((zk.x - mx).clamp(-25, 25)) as f32 / 25.0;
            scalars[b + ZK_DY] = ((zk.y - my).clamp(-25, 25)) as f32 / 25.0;
            // Would this zookeeper pick us (strictly nearest viable animal, Manhattan)?
            if a.viable {
                let dme = manhattan;
                let unique = (0..na).all(|j| {
                    j == me || !game.animals[j].viable || {
                        let o = &game.animals[j];
                        (zk.x - o.x).abs() + (zk.y - o.y).abs() > dme
                    }
                });
                if unique {
                    scalars[b + ZK_CLOSEST_ME] = 1.0;
                }
            }
            if (1..=4).contains(&zk.dir) {
                scalars[b + ZK_DIR + (zk.dir as usize - 1)] = 1.0;
            }
        }
    }

    /// `prepare` + `encode` for several animals of one state.
    pub fn encode_all(&mut self, game: &Game, animals: &[usize], planes: &mut [f32], scalars: &mut [f32]) {
        self.prepare(game);
        let pl = self.plane_len();
        for (k, &i) in animals.iter().enumerate() {
            self.encode(game, i, &mut planes[k * pl..(k + 1) * pl], &mut scalars[k * N_SCALARS..(k + 1) * N_SCALARS]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zooscape::engine::settings::Settings;

    #[test]
    fn layout_is_consistent() {
        assert_eq!(scalar_names().len(), N_SCALARS);
        let l = scalar_layout();
        let groups = l["dir_groups"].as_array().unwrap();
        let mut seen = std::collections::HashSet::new();
        for g in groups {
            for i in g.as_array().unwrap() {
                assert!(seen.insert(i.as_u64().unwrap()), "index in two groups");
            }
        }
    }

    #[test]
    fn bfs_masks_cover_ties() {
        let game = Game::new(&Settings::competition(), 5);
        let mut enc = Encoder::new(5);
        enc.prepare(&game);
        let w = game.width();
        // Every reached cell's mask is the set of first moves d with
        // 1 + dist(neighbour_d, cell) == dist(src, cell); check against BFS from neighbours.
        let a = &game.animals[0];
        let map = enc.map.as_ref().unwrap();
        let src = (a.y * w + a.x) as usize;
        let n = (w * game.height()) as usize;
        let mut nd: Vec<Vec<u16>> = Vec::new();
        for d in 0..4 {
            let mut dist = vec![FAR; n];
            let mut order = Vec::new();
            if map.nbr_wrap[src][d] != NONE {
                bfs(&map.nbr_wrap, map.nbr_wrap[src][d] as usize, u16::MAX - 1, &mut dist, None, &mut order);
            }
            nd.push(dist);
        }
        let cached = map.adist(src);
        let mut checked = 0;
        for &packed in cached.order.iter().skip(1) {
            let c = (packed & 0xffff) as usize;
            let dc = ((packed >> 16) & 0xff) as u16;
            assert_eq!(cached.dist[c] as u16, dc);
            let mut expect = 0u8;
            for d in 0..4 {
                if nd[d][c] != FAR && nd[d][c] + 1 == dc {
                    expect |= 1 << d;
                }
            }
            assert_eq!((packed >> 24) as u8, expect, "cell {c}");
            checked += 1;
        }
        assert!(checked > 100);
        assert!(cached.order.iter().all(|&p| ((p >> 16) & 0xff) as u16 <= ANIMAL_CAP));
    }
}

/// Micro-benchmark helper: average microseconds of one animal BFS (capped at
/// [`ANIMAL_CAP`], with first-move masks) and one zookeeper BFS (capped at [`ZK_CAP`]), i.e.
/// the cost of a cache miss.
pub fn bfs_timing(game: &Game, reps: usize) -> (f64, f64) {
    let map = MapCache::new(&game.shared);
    let n = (map.w * map.h) as usize;
    let mut dist = vec![FAR; n];
    let mut mask = vec![0u8; n];
    let mut order = Vec::with_capacity(n);
    let a = &game.animals[0];
    let src = (a.y * map.w + a.x) as usize;
    let t = std::time::Instant::now();
    for _ in 0..reps {
        bfs(&map.nbr_wrap, src, ANIMAL_CAP, &mut dist, Some(&mut mask), &mut order);
    }
    let animal = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
    let z = &game.zookeepers[0];
    let src = (z.y * map.w + z.x) as usize;
    let t = std::time::Instant::now();
    for _ in 0..reps {
        bfs(&map.nbr_zk, src, ZK_CAP, &mut dist, None, &mut order);
    }
    (animal, t.elapsed().as_secs_f64() * 1e6 / reps as f64)
}

impl Encoder {
    /// First moves (bit mask over the four moves) that start a shortest path to the nearest
    /// pellet, power pellet or power-up within [`ANIMAL_CAP`] of animal `i` (0 if none): the
    /// cheap "greedy" policy used for animals that do not search. Only needs the map cache.
    pub fn nearest_target_moves(&mut self, game: &Game, i: usize) -> u8 {
        self.ensure_map(&game.shared);
        let map = self.map.as_mut().expect("map");
        let a = &game.animals[i];
        let src = (a.y * map.w + a.x) as usize;
        map.ensure_animal(src);
        let bfs = map.adist(src);
        let mut best_d = u32::MAX;
        let mut mask = 0u8;
        for &packed in bfs.order.iter().skip(1) {
            let d = (packed >> 16) & 0xff;
            if d > best_d {
                break;
            }
            let c = (packed & 0xffff) as usize;
            if matches!(
                game.cells[c],
                cell::PELLET | cell::POWER_PELLET | cell::CHAMELEON_CLOAK | cell::SCAVENGER | cell::BIG_MOOSE_JUICE
            ) {
                best_d = d;
                mask |= (packed >> 24) as u8;
            }
        }
        mask
    }
}
