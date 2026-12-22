//! Per-tick policies and the simulation step used by the macro search.
//!
//! Everything here runs on the exact engine (`zooscape::engine::game::Game`): a simulated tick
//! enqueues one command per animal (opponents from a cheap target-seeking model, our own from
//! the macro being executed) and calls `Game::tick`, so zookeepers, captures, scoring, streaks,
//! power-ups and pellet respawns are the engine's own.
//!
//! Command order: opponents (sisterbottina replies within ~10 ms) send a fresh command every
//! tick; we answer late in the tick, so a fresh command of ours is enqueued after theirs. When
//! we keep going in the direction of our last command we send nothing, and the engine repeats
//! that command with its original (old) stamp, so we move first. [`sim_step`] reproduces this.

use crate::map::{reverse, MapInfo, DIRS, FAR, NONE};
use zooscape::engine::game::{cell, Game};
use zooscape::engine::settings::PowerUpType;

pub const USE: u8 = 5;

/// Root-level data shared by every simulation of one decision.
pub struct RootInfo {
    pub me: usize,
    /// Power-up cells on the board at the root: (node, cell contents).
    pub items: Vec<(u32, u8)>,
    /// Scavenger box value per cell index: pellets + 10 x power pellets in the 11x11 box,
    /// clamped to the map (the engine's box), from the root board.
    pub boxv: Vec<u16>,
    /// Pellets in the 9x9 box around each cell (root board): region density.
    pub dens: Vec<u16>,
    /// Default policy: activate a held Scavenger where `boxv` is at least this.
    pub scav_threshold: u16,
    pub max_ticks: i32,
    /// Absolute tick at which every simulation stops.
    pub horizon_tick: i32,
    /// Score of our animal at the root.
    pub root_score: i32,
    pub scav_held_value: f64,
    pub bmj_held_value: f64,
    pub cloak_held_value: f64,
    /// Fraction of the score to charge when a rollout ends next to a zookeeper.
    pub end_danger: f64,
    /// Where and when power-ups may spawn (value of being the nearest animal then).
    pub spawn: Option<SpawnModel>,
    /// Lookahead depth of our trail policy (0 = nearest pellet).
    pub look: u32,
    /// Region macros: 0 = shortest path, else `drift_toward` with this progress weight.
    pub go_beta: f32,
    /// Progress weight of position macros (pellets per step).
    pub pos_beta: f32,
    /// Race for the next power-up spawn ([`crate::race`]); `None` = ignored.
    pub race: Option<RaceTerm>,
    pub slot: SlotPolicy,
}

#[cfg(test)]
impl RootInfo {
    pub fn for_test(me: usize, max_ticks: i32, horizon_tick: i32) -> RootInfo {
        RootInfo {
            me,
            items: Vec::new(),
            boxv: Vec::new(),
            dens: Vec::new(),
            scav_threshold: 1,
            max_ticks,
            horizon_tick,
            root_score: 0,
            scav_held_value: 0.0,
            bmj_held_value: 0.0,
            cloak_held_value: 0.0,
            end_danger: 0.0,
            spawn: None,
            look: 7,
            go_beta: 0.0,
            pos_beta: 0.7,
            race: None,
            slot: SlotPolicy::default(),
        }
    }
}

/// Credit for standing where we would win the race for the next power-up when it appears.
pub struct RaceTerm {
    /// Per node: probability of being nearest to the next power-up.
    pub map: Vec<f32>,
    /// Absolute tick at which the next power-up is expected.
    pub tick: i32,
    /// Expected value of the power-up without / with our pickup slot blocked by a Scavenger.
    pub value: f64,
    pub value_blocked: f64,
    /// Weight of the race probability in the trail lookahead, in pellets (0 = off).
    pub look: f32,
    /// Its decay per tick before the spawn.
    pub look_decay: f32,
}

/// What we pick up and when we clear the item slot. [`SlotPolicy::default`] is the original
/// behaviour.
#[derive(Clone, Copy, Debug)]
pub struct SlotPolicy {
    /// Farthest Cloak / Juice worth a detour: tree macros and default policy.
    pub cloak_fetch: u16,
    pub cloak_worth: u16,
    pub bmj_fetch: u16,
    pub bmj_worth: u16,
    /// Activate a held item when a wanted item is at most this many steps away.
    pub free_dist: u16,
    /// No detours for Cloaks / Juice in the last `window` ticks before the expected spawn.
    pub window: i32,
    /// Charge for holding a Cloak / Juice at the expected spawn tick (points).
    pub cost: f64,
    /// Expected tick of the next spawn.
    pub spawn_tick: i32,
}

impl Default for SlotPolicy {
    fn default() -> Self {
        SlotPolicy {
            cloak_fetch: 10,
            cloak_worth: 8,
            bmj_fetch: 20,
            bmj_worth: 12,
            free_dist: 3,
            window: 0,
            cost: 0.0,
            spawn_tick: i32::MAX,
        }
    }
}

impl SlotPolicy {
    /// Too close to the expected spawn to fill the slot with a low-value item.
    #[inline]
    pub fn reserved(&self, tick: i32) -> bool {
        self.window > 0 && tick < self.spawn_tick && self.spawn_tick - tick <= self.window
    }
}

/// Next power-up spawns: a sample of the cells a power-up can appear on and the ticks around
/// which one is expected. Around those ticks a simulation is credited `w` times the share of
/// eligible cells we are strictly nearest to (ties half): the race for a fresh power-up is
/// decided by who is closest when it appears.
pub struct SpawnModel {
    /// (node, x, y) of a subsample of the engine's spawn cells.
    pub cells: Vec<(u32, i16, i16)>,
    /// Expected spawn ticks (absolute) within the horizon.
    pub ticks: Vec<i32>,
    /// Credit every tick within +-window of an expected spawn tick.
    pub window: i32,
    /// Value of a power-up for the animal that gets it (averaged over the types).
    pub w: f64,
}

/// Reusable BFS buffers.
pub struct Scratch {
    stamp: Vec<u32>,
    gen: u32,
    first: Vec<u8>,
    queue: Vec<u32>,
    /// Paths of the search's path macros (`Macro::Path::id`), as nodes after each step.
    pub paths: Vec<Vec<u32>>,
    /// Simulated ticks (work counter).
    pub ticks: u64,
    /// Value credited along the current simulation (spawn coverage).
    pub acc: f64,
    /// Wall-clock mode: rollouts and safety checks stop at this instant.
    pub abort_at: Option<std::time::Instant>,
    /// Set when a rollout or safety check stopped at `abort_at`.
    pub aborted: bool,
}

impl Scratch {
    pub fn new(n: usize) -> Scratch {
        Scratch {
            stamp: vec![0; n],
            gen: 0,
            first: vec![0; n],
            queue: Vec::with_capacity(n),
            paths: Vec::new(),
            ticks: 0,
            acc: 0.0,
            abort_at: None,
            aborted: false,
        }
    }

    /// True (and `aborted` set) once `abort_at` has passed; checks the clock every 16th call.
    #[inline]
    pub fn out_of_time(&mut self, k: u32) -> bool {
        if self.aborted {
            return true;
        }
        if let Some(t) = self.abort_at {
            if k & 15 == 0 && std::time::Instant::now() >= t {
                self.aborted = true;
            }
        }
        self.aborted
    }

    fn next_gen(&mut self) -> u32 {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.stamp.fill(0);
            self.gen = 1;
        }
        self.gen
    }
}

/// Zookeeper positions of one tick.
#[derive(Clone, Copy)]
pub struct Zk {
    pub n: usize,
    pub p: [(i32, i32); 8],
}

impl Zk {
    pub fn of(game: &Game) -> Zk {
        let mut z = Zk { n: 0, p: [(0, 0); 8] };
        for k in game.zookeepers.iter().take(8) {
            z.p[z.n] = (k.x, k.y);
            z.n += 1;
        }
        z
    }

    #[inline]
    pub fn min_manhattan(&self, x: i32, y: i32) -> i32 {
        let mut best = i32::MAX;
        for &(zx, zy) in &self.p[..self.n] {
            best = best.min((zx - x).abs() + (zy - y).abs());
        }
        best
    }

    /// A zookeeper is on the cell or next to it (it can step onto it this tick).
    #[inline]
    pub fn danger(&self, x: i32, y: i32) -> bool {
        self.min_manhattan(x, y) <= 1
    }
}

#[inline]
fn is_pellet(c: u8) -> bool {
    c == cell::PELLET || c == cell::POWER_PELLET
}

#[inline]
fn is_food(c: u8, items: bool) -> bool {
    is_pellet(c) || (items && (cell::CHAMELEON_CLOAK..=cell::BIG_MOOSE_JUICE).contains(&c))
}

/// Straight on first, then the two turns, reversing last.
#[inline]
pub fn dir_order(cur: u8) -> [u8; 4] {
    match cur {
        1 => [1, 3, 4, 2],
        2 => [2, 4, 3, 1],
        3 => [3, 2, 1, 4],
        4 => [4, 1, 2, 3],
        _ => [1, 2, 3, 4],
    }
}

/// Heads for the nearest pellet (power pellets count, items too if `items`), straight on
/// preferred, never onto a cell next to a zookeeper while another move exists.
pub fn trail_dir(game: &Game, map: &MapInfo, sc: &mut Scratch, i: usize, zk: &Zk, items: bool) -> u8 {
    let a = &game.animals[i];
    let (x, y) = (a.x, a.y);
    let mut cand = [(0u8, NONE, false); 4];
    let mut nc = 0;
    for d in dir_order(a.dir) {
        let nb = map.step_from(x, y, d);
        if nb == NONE {
            continue;
        }
        let (nx, ny) = map.xy(nb);
        cand[nc] = (d, nb, zk.danger(nx, ny));
        nc += 1;
    }
    if nc == 0 {
        return if a.dir == 0 { 1 } else { a.dir };
    }
    for &(d, nb, danger) in &cand[..nc] {
        if !danger && is_food(game.cells[map.cell_of[nb as usize] as usize], items) {
            return d;
        }
    }
    let gen = sc.next_gen();
    let here = map.node(x, y);
    if here != NONE {
        sc.stamp[here as usize] = gen;
    }
    sc.queue.clear();
    for &(d, nb, danger) in &cand[..nc] {
        if danger || sc.stamp[nb as usize] == gen {
            continue;
        }
        sc.stamp[nb as usize] = gen;
        sc.first[nb as usize] = d;
        sc.queue.push(nb);
    }
    let mut head = 0;
    while head < sc.queue.len() && head < 600 {
        let u = sc.queue[head] as usize;
        head += 1;
        if is_food(game.cells[map.cell_of[u] as usize], items) {
            return sc.first[u];
        }
        let f = sc.first[u];
        for &v in &map.nbr[u] {
            if v == NONE || sc.stamp[v as usize] == gen {
                continue;
            }
            sc.stamp[v as usize] = gen;
            let (vx, vy) = map.xy(v);
            if zk.danger(vx, vy) {
                continue;
            }
            sc.first[v as usize] = f;
            sc.queue.push(v);
        }
    }
    for &(d, _, danger) in &cand[..nc] {
        if !danger {
            return d;
        }
    }
    flee_dir(game, map, i, zk)
}

/// Trail value of a cell: pellets 1, power pellets 10 (640 vs 64 points).
#[inline]
fn food_val(game: &Game, map: &MapInfo, node: u32) -> f32 {
    match game.cells[map.cell_of[node as usize] as usize] {
        cell::PELLET => 1.0,
        cell::POWER_PELLET => 10.0,
        _ => 0.0,
    }
}

fn look_dfs(game: &Game, map: &MapInfo, u: u32, prev: u32, path: &mut [u32; 12], len: usize, left: u32) -> f32 {
    if left == 0 {
        return 0.0;
    }
    let mut best = 0.0f32;
    for &v in &map.nbr[u as usize] {
        if v == NONE || v == prev {
            continue;
        }
        let mut val = if path[..len].contains(&v) { 0.0 } else { food_val(game, map, v) };
        path[len] = v;
        val += 0.9 * look_dfs(game, map, v, u, path, len + 1, left - 1);
        if val > best {
            best = val;
        }
    }
    best
}

/// Our trail: the first move that opens the best pellet path of `depth` steps (pellets along
/// the path discounted by 0.9 per step, each cell counted once, no immediate reversals),
/// straight on breaking ties; moves next to a zookeeper only if nothing else; the
/// nearest-pellet trail when no pellet is within `depth` steps.
pub fn trail_look(game: &Game, map: &MapInfo, sc: &mut Scratch, i: usize, zk: &Zk, depth: u32) -> u8 {
    let a = &game.animals[i];
    let (x, y) = (a.x, a.y);
    let here = map.node(x, y);
    let mut best = (f32::MIN, 0u8);
    let mut path = [NONE; 12];
    let depth = depth.clamp(1, 11);
    for d in dir_order(a.dir) {
        let nb = map.step_from(x, y, d);
        if nb == NONE {
            continue;
        }
        let (nx, ny) = map.xy(nb);
        if zk.danger(nx, ny) {
            continue;
        }
        path[0] = nb;
        let mut v = food_val(game, map, nb) + 0.9 * look_dfs(game, map, nb, here, &mut path, 1, depth - 1);
        if d == a.dir {
            v += 0.01;
        }
        if v > best.0 {
            best = (v, d);
        }
    }
    if best.0 < 0.3 {
        return trail_dir(game, map, sc, i, zk, false);
    }
    best.1
}

/// [`look_dfs`] plus `w * (race[leaf] - base)` at the end of the path.
#[allow(clippy::too_many_arguments)]
fn look_dfs_race(game: &Game, map: &MapInfo, u: u32, prev: u32, path: &mut [u32; 12], len: usize, left: u32, race: (&[f32], f32, f32)) -> f32 {
    if left == 0 {
        return race.2 * (race.0[u as usize] - race.1);
    }
    let mut best = f32::MIN;
    for &v in &map.nbr[u as usize] {
        if v == NONE || v == prev {
            continue;
        }
        let mut val = if path[..len].contains(&v) { 0.0 } else { food_val(game, map, v) };
        path[len] = v;
        val += 0.9 * look_dfs_race(game, map, v, u, path, len + 1, left - 1, race);
        if val > best {
            best = val;
        }
    }
    // Dead end: stay there.
    if best == f32::MIN {
        race.2 * (race.0[u as usize] - race.1)
    } else {
        best
    }
}

/// [`trail_look`] with the race for the next spawn added at the end of each path: between
/// similar pellet paths, take the one that ends where we would win it.
fn trail_look_race(game: &Game, map: &MapInfo, i: usize, zk: &Zk, depth: u32, rt: &RaceTerm) -> Option<u8> {
    let left = rt.tick - game.tick;
    if rt.look <= 0.0 || left <= 0 {
        return None;
    }
    let a = &game.animals[i];
    let (x, y) = (a.x, a.y);
    let here = map.node(x, y);
    if here == NONE {
        return None;
    }
    let depth = depth.clamp(1, 11).min(left as u32);
    // Undo the per-step discount so that `look` is in undiscounted pellets.
    let w = rt.look * rt.look_decay.powi(left) / 0.9f32.powi(depth as i32);
    let race = (rt.map.as_slice(), rt.map[here as usize], w);
    let mut best = (f32::MIN, 0u8);
    let mut path = [NONE; 12];
    for d in dir_order(a.dir) {
        let nb = map.step_from(x, y, d);
        if nb == NONE {
            continue;
        }
        let (nx, ny) = map.xy(nb);
        if zk.danger(nx, ny) {
            continue;
        }
        path[0] = nb;
        let mut v = food_val(game, map, nb) + 0.9 * look_dfs_race(game, map, nb, here, &mut path, 1, depth - 1, race);
        if d == a.dir {
            v += 0.01;
        }
        if v > best.0 {
            best = (v, d);
        }
    }
    (best.0 >= 0.3).then_some(best.1)
}

/// Towards `target` while eating: the trail lookahead value of each move plus `beta` per
/// step of progress towards the target (a detour step costs `beta`, standing still is not an
/// option); moves next to a zookeeper only if nothing else.
pub fn drift_toward(game: &Game, map: &MapInfo, i: usize, target: u32, zk: &Zk, depth: u32, beta: f32) -> u8 {
    let a = &game.animals[i];
    let (x, y) = (a.x, a.y);
    let here = map.node(x, y);
    let dcur = map.d_from_xy(x, y, target) as f32;
    let mut best = (f32::MIN, 0u8);
    let mut path = [NONE; 12];
    let depth = depth.clamp(1, 11);
    for d in dir_order(a.dir) {
        let nb = map.step_from(x, y, d);
        if nb == NONE {
            continue;
        }
        let (nx, ny) = map.xy(nb);
        let danger = zk.danger(nx, ny);
        path[0] = nb;
        let mut v = food_val(game, map, nb) + 0.9 * look_dfs(game, map, nb, here, &mut path, 1, depth - 1);
        v += beta * (dcur - map.d(nb, target) as f32);
        if d == a.dir {
            v += 0.01;
        }
        if danger {
            v -= 1000.0;
        }
        if v > best.0 {
            best = (v, d);
        }
    }
    if best.1 == 0 {
        return if a.dir == 0 { 1 } else { a.dir };
    }
    best.1
}

/// One step along a shortest path to `target` (a node): among the moves that get closest,
/// one onto a pellet, straight on preferred; moves next to a zookeeper only if nothing else.
pub fn step_toward(game: &Game, map: &MapInfo, i: usize, target: u32, zk: &Zk) -> u8 {
    let a = &game.animals[i];
    let (x, y) = (a.x, a.y);
    let mut best = (u64::MAX, if a.dir == 0 { 1 } else { a.dir });
    for d in dir_order(a.dir) {
        let nb = map.step_from(x, y, d);
        if nb == NONE {
            continue;
        }
        let dn = map.d(nb, target) as u64;
        let (nx, ny) = map.xy(nb);
        let danger = zk.danger(nx, ny) as u64;
        let food = !is_pellet(game.cells[map.cell_of[nb as usize] as usize]) as u64;
        let key = (danger << 40) | (dn << 4) | (food << 1) | (d != a.dir) as u64;
        if key < best.0 {
            best = (key, d);
        }
    }
    best.1
}

/// Away from the zookeepers: the move with the largest Manhattan distance to the nearest one,
/// pellets and straight on breaking ties.
pub fn flee_dir(game: &Game, map: &MapInfo, i: usize, zk: &Zk) -> u8 {
    let a = &game.animals[i];
    let (x, y) = (a.x, a.y);
    let mut best = (i64::MIN, if a.dir == 0 { 1 } else { a.dir });
    for d in dir_order(a.dir) {
        let nb = map.step_from(x, y, d);
        if nb == NONE {
            continue;
        }
        let (nx, ny) = map.xy(nb);
        let mut dz = zk.min_manhattan(nx, ny).min(20) as i64;
        // Prefer cells with more than one way out (dead ends are traps).
        let exits = map.nbr[nb as usize].iter().filter(|&&v| v != NONE).count() as i64;
        if exits <= 1 {
            dz -= 2;
        }
        let food = is_pellet(game.cells[map.cell_of[nb as usize] as usize]) as i64;
        let key = dz * 16 + food * 2 + (d == a.dir) as i64;
        if key > best.0 {
            best = (key, d);
        }
    }
    best.1
}

/// The power-up a sisterbottina-like opponent races for: its nearest PowerPellet /
/// Scavenger / BigMooseJuice if no other animal is more than 2 steps closer to it.
pub fn opp_race_target(game: &Game, map: &MapInfo, root: &RootInfo, i: usize) -> Option<u32> {
    let a = &game.animals[i];
    let mut best: Option<(u16, u32)> = None;
    for &(node, kind) in &root.items {
        if kind == cell::CHAMELEON_CLOAK || game.cells[map.cell_of[node as usize] as usize] != kind {
            continue;
        }
        let d = map.d_from_xy(a.x, a.y, node);
        if d != FAR && best.is_none_or(|b| d < b.0) {
            best = Some((d, node));
        }
    }
    let (d, node) = best?;
    for (j, b) in game.animals.iter().enumerate() {
        if j != i && (map.d_from_xy(b.x, b.y, node) as i32) + 2 < d as i32 {
            return None;
        }
    }
    Some(node)
}

/// What an opponent does this tick.
pub fn opp_action(game: &Game, map: &MapInfo, root: &RootInfo, sc: &mut Scratch, i: usize, zk: &Zk) -> u8 {
    if let Some(t) = opp_race_target(game, map, root, i) {
        return step_toward(game, map, i, t, zk);
    }
    trail_dir(game, map, sc, i, zk, false)
}

/// Is an item of kind `kind` (cell contents) worth racing for at distance `d` in a rollout?
fn worth(slot: &SlotPolicy, tick: i32, kind: u8, d: u16, holding: bool) -> bool {
    match kind {
        cell::SCAVENGER => d <= 60,
        cell::POWER_PELLET => d <= 25,
        cell::BIG_MOOSE_JUICE => d <= slot.bmj_worth && !holding && !slot.reserved(tick),
        cell::CHAMELEON_CLOAK => d <= slot.cloak_worth && !holding && !slot.reserved(tick),
        _ => false,
    }
}

/// The item our default policy races for: worth it and nobody gets there first (animals
/// holding an item cannot pick up another, so they do not compete for one).
pub fn my_race_target(game: &Game, map: &MapInfo, root: &RootInfo) -> Option<u32> {
    let me = root.me;
    let a = &game.animals[me];
    let mut best: Option<(u16, u32)> = None;
    'items: for &(node, kind) in &root.items {
        if game.cells[map.cell_of[node as usize] as usize] != kind {
            continue;
        }
        let d = map.d_from_xy(a.x, a.y, node);
        if d == FAR || !worth(&root.slot, game.tick, kind, d, a.held.is_some()) {
            continue;
        }
        for (j, b) in game.animals.iter().enumerate() {
            if j == me || (kind != cell::POWER_PELLET && b.held.is_some()) {
                continue;
            }
            if map.d_from_xy(b.x, b.y, node) < d {
                continue 'items;
            }
        }
        let rank = if kind == cell::SCAVENGER { d / 3 } else { d };
        if best.is_none_or(|b| rank < b.0) {
            best = Some((rank, node));
        }
    }
    best.map(|b| b.1)
}

/// Towards an item; frees the item slot (activates what we hold) on the last steps when the
/// item needs it and we are already moving the right way.
pub fn fetch_action(game: &Game, map: &MapInfo, me: usize, node: u32, zk: &Zk, free_dist: u16) -> u8 {
    let step = step_toward(game, map, me, node, zk);
    let a = &game.animals[me];
    let kind = game.cells[map.cell_of[node as usize] as usize];
    if a.held.is_some() && kind != cell::POWER_PELLET {
        let d = map.d_from_xy(a.x, a.y, node);
        if d <= free_dist && step == a.dir {
            return USE;
        }
    }
    step
}

#[inline]
pub fn boxv_at(root: &RootInfo, map: &MapInfo, x: i32, y: i32) -> u16 {
    root.boxv[(y * map.w + x) as usize]
}

/// While a Scavenger is active: the move whose next three cells have the best boxes.
pub fn scav_steer(game: &Game, map: &MapInfo, root: &RootInfo, i: usize, zk: &Zk) -> u8 {
    let a = &game.animals[i];
    let (x, y) = (a.x, a.y);
    let left = a.active.map(|p| p.ticks_remaining).unwrap_or(1).clamp(1, 3) as usize;
    let mut best = (i64::MIN, if a.dir == 0 { 1 } else { a.dir });
    for d in dir_order(a.dir) {
        let nb = map.step_from(x, y, d);
        if nb == NONE {
            continue;
        }
        let (nx, ny) = map.xy(nb);
        if zk.danger(nx, ny) {
            continue;
        }
        let mut v = root.boxv[map.cell_of[nb as usize] as usize] as i64 * 4;
        if left > 1 {
            let mut b2 = 0i64;
            for &n2 in &map.nbr[nb as usize] {
                if n2 == NONE {
                    continue;
                }
                let mut v2 = root.boxv[map.cell_of[n2 as usize] as usize] as i64 * 4;
                if left > 2 {
                    let mut b3 = 0i64;
                    for &n3 in &map.nbr[n2 as usize] {
                        if n3 != NONE {
                            b3 = b3.max(root.boxv[map.cell_of[n3 as usize] as usize] as i64 * 4);
                        }
                    }
                    v2 += b3;
                }
                b2 = b2.max(v2);
            }
            v += b2;
        }
        v += is_pellet(game.cells[map.cell_of[nb as usize] as usize]) as i64;
        if v > best.0 {
            best = (v, d);
        }
    }
    if best.0 == i64::MIN {
        return trail_dir_noscratch_fallback(game, map, i, zk);
    }
    best.1
}

fn trail_dir_noscratch_fallback(game: &Game, map: &MapInfo, i: usize, zk: &Zk) -> u8 {
    flee_dir(game, map, i, zk)
}

/// Our default (rollout) policy: use items by simple rules, steer an active Scavenger, race
/// for worthwhile items nobody else gets first, otherwise eat the nearest pellets.
pub fn my_default(game: &Game, map: &MapInfo, root: &RootInfo, sc: &mut Scratch, zk: &Zk) -> u8 {
    let me = root.me;
    let a = &game.animals[me];
    let remaining = root.max_ticks - game.tick;
    let in_cage = a.x == a.spawn_x && a.y == a.spawn_y;
    if let Some(held) = a.held {
        let scav_active = matches!(a.active, Some(p) if p.kind == PowerUpType::Scavenger);
        let use_now = !in_cage
            && match held {
                PowerUpType::Scavenger => {
                    !scav_active && (boxv_at(root, map, a.x, a.y) >= root.scav_threshold || remaining <= 8)
                }
                PowerUpType::BigMooseJuice => remaining <= 6 || power_pellet_near(game, map, root, a.x, a.y, 2),
                PowerUpType::ChameleonCloak => remaining <= 2 || zk.min_manhattan(a.x, a.y) <= 2,
                PowerUpType::PowerPellet => true,
            };
        if use_now {
            return USE;
        }
    }
    if let Some(p) = a.active {
        if p.kind == PowerUpType::Scavenger {
            return scav_steer(game, map, root, me, zk);
        }
    }
    if let Some(t) = my_race_target(game, map, root) {
        return fetch_action(game, map, me, t, zk, root.slot.free_dist);
    }
    if root.look > 0 {
        if let Some(d) = root.race.as_ref().and_then(|rt| trail_look_race(game, map, me, zk, root.look, rt)) {
            return d;
        }
        trail_look(game, map, sc, me, zk, root.look)
    } else {
        trail_dir(game, map, sc, me, zk, false)
    }
}

fn power_pellet_near(game: &Game, map: &MapInfo, root: &RootInfo, x: i32, y: i32, within: u16) -> bool {
    root.items.iter().any(|&(node, kind)| {
        kind == cell::POWER_PELLET
            && game.cells[map.cell_of[node as usize] as usize] == kind
            && map.d_from_xy(x, y, node) <= within
    })
}

/// What we actually send for a desired action: nothing when it is the direction the engine
/// already repeats for us (then our old stamp makes us move before fresh commands), and
/// nothing while a late command is still queued: a command sent now would only queue behind
/// it (the engine pops one per tick), keeping every later command a tick late for as long as
/// we send every tick; sending nothing drains the backlog, and what we send next tick is
/// applied just as early as a command sent now.
#[inline]
pub fn send_filter(game: &Game, me: usize, desired: u8) -> Option<u8> {
    let a = &game.animals[me];
    if !a.queue.is_empty() {
        return None;
    }
    if desired != USE && a.last_cmd.map(|c| c.action) == Some(desired) {
        None
    } else {
        Some(desired)
    }
}

/// One simulated tick: every opponent's model action (fresh commands, in animal order), then
/// ours (or nothing, see [`send_filter`]), then the engine tick.
pub fn sim_step(game: &mut Game, map: &MapInfo, root: &RootInfo, sc: &mut Scratch, zk: &Zk, mine: u8) {
    for i in 0..game.animals.len() {
        if i == root.me {
            continue;
        }
        let a = opp_action(game, map, root, sc, i, zk);
        game.enqueue(i, a);
    }
    if let Some(a) = send_filter(game, root.me, mine) {
        game.enqueue(root.me, a);
    }
    game.tick();
    sc.ticks += 1;
    if let Some(sm) = &root.spawn {
        if sm.ticks.iter().any(|&t| (game.tick - t).abs() <= sm.window) {
            sc.acc += sm.w * coverage(game, map, root, sm) / (2 * sm.window + 1) as f64;
        }
    }
    let a = &game.animals[root.me];
    if let Some(rt) = &root.race {
        if game.tick == rt.tick {
            let node = map.node(a.x, a.y);
            if node != NONE {
                let v = if a.held == Some(PowerUpType::Scavenger) { rt.value_blocked } else { rt.value };
                sc.acc += v * rt.map[node as usize] as f64;
            }
        }
    }
    if root.slot.cost != 0.0
        && game.tick == root.slot.spawn_tick
        && matches!(a.held, Some(PowerUpType::ChameleonCloak | PowerUpType::BigMooseJuice))
    {
        sc.acc -= root.slot.cost;
    }
}

/// Share of the eligible spawn cells (>= 10 from every animal, more than 20 (box) from the
/// power-ups on the board, empty or pellet) we are strictly nearest to; ties count half.
pub fn coverage(game: &Game, map: &MapInfo, root: &RootInfo, sm: &SpawnModel) -> f64 {
    let n = game.animals.len();
    let mut at = [(NONE, 0u16, 0i32, 0i32); 4];
    for (i, a) in game.animals.iter().enumerate().take(4) {
        let node = map.node(a.x, a.y);
        if node != NONE {
            at[i] = (node, 0, a.x, a.y);
        } else {
            let mut nb = NONE;
            for d in DIRS {
                nb = map.step_from(a.x, a.y, d);
                if nb != NONE {
                    break;
                }
            }
            at[i] = (nb, 1, a.x, a.y);
        }
    }
    let mut items = [(0i32, 0i32); 8];
    let mut ni = 0;
    for &(node, kind) in &root.items {
        if ni < 8 && game.cells[map.cell_of[node as usize] as usize] == kind {
            items[ni] = map.xy(node);
            ni += 1;
        }
    }
    let me = root.me;
    let (mut win, mut total) = (0.0f64, 0u32);
    'cells: for &(node, x, y) in &sm.cells {
        let (x, y) = (x as i32, y as i32);
        let c = game.cells[map.cell_of[node as usize] as usize];
        if c != cell::EMPTY && c != cell::PELLET {
            continue;
        }
        for &(_, _, ax, ay) in &at[..n] {
            let (dx, dy) = (ax - x, ay - y);
            if dx * dx + dy * dy <= 100 {
                continue 'cells;
            }
        }
        for &(ix, iy) in &items[..ni] {
            if (ix - x).abs() <= 20 && (iy - y).abs() <= 20 {
                continue 'cells;
            }
        }
        total += 1;
        let dm = map.d(at[me].0, node).saturating_add(at[me].1);
        let mut dother = u16::MAX;
        for (i, &(an, off, _, _)) in at[..n].iter().enumerate() {
            if i != me {
                dother = dother.min(map.d(an, node).saturating_add(off));
            }
        }
        if dm < dother {
            win += 1.0;
        } else if dm == dother {
            win += 0.5;
        }
    }
    if total == 0 {
        0.0
    } else {
        win / total as f64
    }
}

/// Runs the default policy until the horizon (or the end of the game).
pub fn rollout(game: &mut Game, map: &MapInfo, root: &RootInfo, sc: &mut Scratch) {
    while game.tick < root.horizon_tick && !game.game_over {
        if sc.out_of_time(game.tick as u32) {
            return;
        }
        let zk = Zk::of(game);
        let mine = my_default(game, map, root, sc, &zk);
        sim_step(game, map, root, sc, &zk, mine);
    }
}

/// Value of a simulated state at the horizon: score gained since the root plus what the
/// state still holds (items, an active Scavenger, the streak), minus danger at the end.
pub fn leaf_value(game: &Game, map: &MapInfo, root: &RootInfo) -> f64 {
    let a = &game.animals[root.me];
    let mut v = (a.score - root.root_score) as f64;
    let remaining = (root.max_ticks - game.tick).max(0) as f64;
    // Items only pay if there is time left to use them.
    let time_factor = (remaining / 40.0).min(1.0);
    match a.held {
        Some(PowerUpType::Scavenger) => v += root.scav_held_value * time_factor,
        Some(PowerUpType::BigMooseJuice) => v += root.bmj_held_value * time_factor,
        Some(PowerUpType::ChameleonCloak) => v += (root.cloak_held_value * a.score.max(0) as f64).max(300.0) * time_factor,
        _ => {}
    }
    if let Some(p) = a.active {
        if p.kind == PowerUpType::Scavenger && p.ticks_remaining > 0 {
            let here = boxv_at(root, map, a.x, a.y) as f64;
            v += p.ticks_remaining as f64 * here * 64.0 * a.streak_mult.max(3.0);
        }
    }
    if remaining > 0.0 {
        // A running streak is worth roughly the bonus of the next three pellets.
        v += (a.streak_mult - 1.0) / 3.0 * 400.0;
        let zk = Zk::of(game);
        if !(a.x == a.spawn_x && a.y == a.spawn_y) && zk.danger(a.x, a.y) {
            v -= root.end_danger * a.score.max(0) as f64;
        }
    }
    v
}

/// The engine's Scavenger box value (pellets + 10 x power pellets in the 11x11 box clamped to
/// the map) and a 9x9 pellet density, for every cell of `cells`.
pub fn box_tables(w: i32, h: i32, cells: &[u8]) -> (Vec<u16>, Vec<u16>) {
    let stride = (w + 1) as usize;
    let mut pel = vec![0u32; stride * (h + 1) as usize];
    let mut pp = vec![0u32; stride * (h + 1) as usize];
    for y in 0..h {
        let mut rp = 0u32;
        let mut rq = 0u32;
        for x in 0..w {
            let c = cells[(y * w + x) as usize];
            rp += (c == cell::PELLET) as u32;
            rq += (c == cell::POWER_PELLET) as u32;
            let k = (y as usize + 1) * stride + x as usize + 1;
            pel[k] = pel[k - stride] + rp;
            pp[k] = pp[k - stride] + rq;
        }
    }
    let sum = |t: &Vec<u32>, x0: i32, y0: i32, x1: i32, y1: i32| -> u32 {
        let (x0, y0) = (x0.max(0) as usize, y0.max(0) as usize);
        let (x1, y1) = ((x1.min(w - 1) + 1) as usize, (y1.min(h - 1) + 1) as usize);
        t[y1 * stride + x1] + t[y0 * stride + x0] - t[y0 * stride + x1] - t[y1 * stride + x0]
    };
    let mut boxv = vec![0u16; (w * h) as usize];
    let mut dens = vec![0u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let b = sum(&pel, x - 5, y - 5, x + 5, y + 5) + 10 * sum(&pp, x - 5, y - 5, x + 5, y + 5);
            boxv[(y * w + x) as usize] = b.min(u16::MAX as u32) as u16;
            dens[(y * w + x) as usize] = sum(&pel, x - 4, y - 4, x + 4, y + 4) as u16;
        }
    }
    (boxv, dens)
}

/// Directions an animal at `(x, y)` can move in.
pub fn legal_dirs(map: &MapInfo, x: i32, y: i32) -> impl Iterator<Item = u8> + '_ {
    DIRS.into_iter().filter(move |&d| map.step_from(x, y, d) != NONE)
}

/// Reverse of a direction (re-exported for the search).
pub fn rev(d: u8) -> u8 {
    reverse(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zooscape::engine::settings::Settings;

    /// The engine's slot rule: stepping onto a power-up with a full slot is refused, but using
    /// the held item on the very tick of that step frees the slot in time.
    #[test]
    fn using_a_held_item_while_stepping_on_another_frees_the_slot() {
        for use_first in [false, true] {
            let mut g = Game::new(&Settings::competition(), 60_002);
            let map = MapInfo::new(g.width(), g.height(), &g.cells);
            // Walk until straight on is free, then put a Scavenger on the next cell.
            let mut next = NONE;
            for _ in 0..40 {
                let a = &g.animals[0];
                next = if a.dir == 0 || a.on_spawn() { NONE } else { map.step_from(a.x, a.y, a.dir) };
                if next != NONE {
                    break;
                }
                let d = legal_dirs(&map, a.x, a.y).next().unwrap();
                g.enqueue(0, d);
                g.tick();
            }
            assert_ne!(next, NONE);
            g.cells[map.cell_of[next as usize] as usize] = cell::SCAVENGER;
            g.animals[0].held = Some(PowerUpType::ChameleonCloak);
            let dir = g.animals[0].dir;
            g.enqueue(0, if use_first { USE } else { dir });
            g.tick();
            let a = &g.animals[0];
            assert_eq!(map.node(a.x, a.y), next);
            if use_first {
                assert_eq!(a.held, Some(PowerUpType::Scavenger));
                assert_eq!(a.active.map(|p| p.kind), Some(PowerUpType::ChameleonCloak));
            } else {
                assert_eq!(a.held, Some(PowerUpType::ChameleonCloak));
                assert_eq!(g.cells[map.cell_of[next as usize] as usize], cell::SCAVENGER);
            }
        }
    }

    /// The slot policy only blocks detours inside its window, and is off by default.
    #[test]
    fn slot_window() {
        let off = SlotPolicy { spawn_tick: 100, ..SlotPolicy::default() };
        assert!((0..200).all(|t| !off.reserved(t)));
        let on = SlotPolicy { window: 12, ..off };
        assert!(!on.reserved(87) && on.reserved(88) && on.reserved(99) && !on.reserved(100));
        assert!(worth(&on, 50, cell::CHAMELEON_CLOAK, 8, false) && !worth(&on, 90, cell::CHAMELEON_CLOAK, 8, false));
        assert!(worth(&on, 90, cell::SCAVENGER, 60, true));
    }
}
