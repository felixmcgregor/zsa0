//! Literal ports of sisterbottina's three path searches: `DijkstraMain.DijkstraSearch`,
//! `AStarMain.AStarSearchPellet` and `BotSearch.EscapeZookeeper`.
//!
//! # Tie-breaking
//!
//! All three keep their frontier in a `SortedSet` ordered by cost and then by
//! `tuple.GetHashCode()`. The tuples hold a freshly allocated `List` (the path) whose identity
//! hash, mixed by `System.HashCode` (randomly seeded per process), makes that second key an
//! effectively uniform random number drawn once per entry. Here every frontier entry gets a
//! [`Ties`] key when it is created:
//!
//! * [`Ties::Random`]: a fresh 64-bit number from the bot's seeded PRNG (the faithful
//!   distribution; deterministic given the seed);
//! * [`Ties::Det`]: FNV-1a 64 of the entry's path, exactly the key of the patched C# oracle
//!   (`oracle/DetTie.cs`), so the port can be checked decision by decision against the C#.
//!
//! A `SortedSet` silently drops an entry that compares equal to one it already holds (same cost
//! and same 32-bit hash). With random 32-bit hashes that happens in roughly 1 search in 10^4
//! and is not modelled.
//!
//! # Paths and `collected`
//!
//! The C# copies the whole path and the `collected` set into every child. Here a node only
//! stores its parent; `collected` of a popped node is "pellet-like cells on its path" (plus the
//! start if it was a pellet), marked into a stamp array once per pop. The C# visited key
//! (`pos` + the last four path cells as a string) is the last four cell indices packed into a
//! `u64`.

use crate::grid::{self, content, DeadEnds, Grid, States, Warps, NOT_ALLOWED};
use crate::view::AnimalView;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use zooscape::engine::dotnet_random::DotNetRandom;
use zsbots::rng::Rng64;

/// An exception the C# would throw out of `ProcessState` (the bot then sends nothing for that
/// state and skips the rest of its bookkeeping).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exc {
    /// `deadEnds.Contains(...)` while `_deadEnds` is still null (its first state).
    NullDeadEnds,
    /// `string.Join(" -> ", deadEnds)` with a null set (step limit reached on the first state).
    JoinNullDeadEnds,
    /// `path[i]` past the end of the path (`ArgumentOutOfRangeException`).
    PathIndex,
    /// The bot's id is not in the state (`grid[-1, -1]`).
    NotFound,
}

/// Where the second (tie-break) key of every frontier entry comes from (see the module docs).
#[derive(Clone, Debug)]
pub enum Ties {
    Random(Rng64),
    Det,
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv_cell(h: u64, y: i32, x: i32) -> u64 {
    let h = (h ^ (y as u32 as u64)).wrapping_mul(FNV_PRIME);
    (h ^ (x as u32 as u64)).wrapping_mul(FNV_PRIME)
}

impl Ties {
    /// FNV state of a one-cell path.
    #[inline]
    fn root(&self, y: i32, x: i32) -> u64 {
        fnv_cell(FNV_OFFSET, y, x)
    }

    /// `(key, fnv state)` of a child path.
    #[inline]
    fn child(&mut self, parent_fnv: u64, y: i32, x: i32) -> (i64, u64) {
        let h = fnv_cell(parent_fnv, y, x);
        match self {
            Ties::Random(rng) => (rng.next_u64() as i64, h),
            Ties::Det => (h as i64, h),
        }
    }
}

/// The bot's other random numbers: `new Random()` in `Search.GetAction` and the direction
/// shuffle of `DijkstraSearch` (which cannot change a result, but its draws are replayed in
/// deterministic mode to keep the oracle's `Random` stream aligned).
#[derive(Clone, Debug)]
pub enum BotRng {
    Random(Rng64),
    /// The shared seeded `System.Random` of the patched C# oracle (boxed: keeps model clones in
    /// random mode small).
    Det(Box<DotNetRandom>),
}

impl BotRng {
    /// `Random.Next(min, max)`.
    pub fn next_range(&mut self, min: i32, max: i32) -> i32 {
        match self {
            BotRng::Random(r) => min + r.below((max - min) as u64) as i32,
            BotRng::Det(r) => r.next_range(min, max),
        }
    }

    /// `Random.Next(max)`.
    pub fn next_max(&mut self, max: i32) -> i32 {
        match self {
            BotRng::Random(r) => r.below(max as u64) as i32,
            BotRng::Det(r) => r.next_max(max),
        }
    }

    /// The four `random.Next()` of `directions.OrderBy(_ => random.Next())`.
    pub fn shuffle_draws(&mut self) {
        if let BotRng::Det(r) = self {
            for _ in 0..4 {
                r.next();
            }
        }
    }
}

/// What a search returns: `(cost, distance, pellets, path)`.
#[derive(Clone, Debug, Default)]
pub struct SearchResult {
    pub cost: i32,
    pub distance: i32,
    pub pellets: i32,
    pub path: Vec<(i32, i32)>,
    pub steps: i32,
}

#[derive(Clone, Copy, Debug)]
struct Node {
    parent: u32,
    cell: u32,
    distance: i32,
    pellets: i32,
    cost: i32,
    /// Last four cells of the path, 16 bits each, oldest first; 0xFFFF pads short paths.
    key4: u64,
    fnv: u64,
}

const NO_PARENT: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Entry {
    prio: f64,
    tie: i64,
    node: u32,
}

impl Eq for Entry {}

impl Ord for Entry {
    // BinaryHeap is a max-heap: reverse so that the smallest (prio, tie) is on top.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .prio
            .partial_cmp(&self.prio)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.tie.cmp(&self.tie))
    }
}

impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// A tiny open-addressing hash set of `u64` keys (the visited sets), cleared per search.
#[derive(Clone, Debug, Default)]
pub struct KeySet {
    slots: Vec<u64>,
    len: usize,
}

const EMPTY_SLOT: u64 = u64::MAX;

impl KeySet {
    fn clear(&mut self) {
        if self.slots.is_empty() {
            self.slots = vec![EMPTY_SLOT; 1 << 14];
        } else if self.len > 0 {
            self.slots.iter_mut().for_each(|s| *s = EMPTY_SLOT);
        }
        self.len = 0;
    }

    #[inline]
    fn hash(&self, k: u64) -> usize {
        (zsbots::rng::mix64(k) as usize) & (self.slots.len() - 1)
    }

    #[inline]
    fn contains(&self, k: u64) -> bool {
        let mask = self.slots.len() - 1;
        let mut i = self.hash(k);
        loop {
            let s = self.slots[i];
            if s == k {
                return true;
            }
            if s == EMPTY_SLOT {
                return false;
            }
            i = (i + 1) & mask;
        }
    }

    /// Returns false if `k` was already present.
    #[inline]
    fn insert(&mut self, k: u64) -> bool {
        if (self.len + 1) * 2 > self.slots.len() {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut i = self.hash(k);
        loop {
            let s = self.slots[i];
            if s == k {
                return false;
            }
            if s == EMPTY_SLOT {
                self.slots[i] = k;
                self.len += 1;
                return true;
            }
            i = (i + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let new_len = self.slots.len().max(1 << 14) * 2;
        let old = std::mem::replace(&mut self.slots, vec![EMPTY_SLOT; new_len]);
        self.len = 0;
        for k in old {
            if k != EMPTY_SLOT {
                self.insert(k);
            }
        }
    }
}

/// Reusable buffers for the searches (no allocation per search once grown).
#[derive(Clone, Debug, Default)]
pub struct Scratch {
    nodes: Vec<Node>,
    heap: BinaryHeap<Entry>,
    visited: KeySet,
    /// `collected` of the node being expanded: `stamp[cell] == gen`.
    collected: Vec<u32>,
    collected_gen: u32,
    /// `zookeeperAreaPositions`: `stamp[cell] == gen`.
    zk_area: Vec<u32>,
    zk_area_gen: u32,
    /// `zookeeperAreaPositions2`: bit d set if `(y, x, d)` is in the set.
    zk2: Vec<u8>,
    zk2_touched: Vec<u32>,
    bfs_seen: Vec<u32>,
    bfs_gen: u32,
    bfs_queue: Vec<(u32, u8)>,
    /// `GetMovesFromNearestZookeeper` buffers.
    pub dist: Vec<i32>,
    pub queue: Vec<u32>,
}

impl Scratch {
    fn prepare(&mut self, n: usize) {
        if self.collected.len() != n {
            self.collected = vec![0; n];
            self.collected_gen = 0;
            self.zk_area = vec![0; n];
            self.zk_area_gen = 0;
            self.zk2 = vec![0; n];
            self.zk2_touched.clear();
            self.bfs_seen = vec![0; n];
            self.bfs_gen = 0;
        }
        self.nodes.clear();
        self.heap.clear();
        self.visited.clear();
        for &i in &self.zk2_touched {
            self.zk2[i as usize] = 0;
        }
        self.zk2_touched.clear();
    }

    fn next_gen(stamp: &mut [u32], gen: &mut u32) -> u32 {
        *gen = gen.wrapping_add(1);
        if *gen == 0 {
            stamp.iter_mut().for_each(|s| *s = 0);
            *gen = 1;
        }
        *gen
    }

    /// `Utils.GetValidZookeeperMoves`: zookeeper cells plus their in-bounds Empty/Pellet
    /// neighbours (no wrap).
    fn mark_zk_area(&mut self, g: &Grid, zookeepers: &[(i32, i32)]) -> u32 {
        let gen = Scratch::next_gen(&mut self.zk_area, &mut self.zk_area_gen);
        for &(zy, zx) in zookeepers {
            if g.in_bounds(zy, zx) {
                self.zk_area[g.idx(zy, zx)] = gen;
            }
            for (y, x) in [(zy - 1, zx), (zy + 1, zx), (zy, zx - 1), (zy, zx + 1)] {
                if g.in_bounds(y, x) {
                    let c = g.at(y, x);
                    if c == content::EMPTY || c == content::PELLET {
                        self.zk_area[g.idx(y, x)] = gen;
                    }
                }
            }
        }
        gen
    }

    /// `Utils.GetValidZookeeperMoves2`: per zookeeper, a BFS (no wrap) to depth 6 over every
    /// cell but walls and animal spawns, recording `(y, x, depth)`.
    fn mark_zk_area2(&mut self, g: &Grid, zookeepers: &[(i32, i32)]) {
        const VALID: States = States((1 << 0) | (1 << 2) | (1 << 3) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8));
        for &(zy, zx) in zookeepers {
            let gen = Scratch::next_gen(&mut self.bfs_seen, &mut self.bfs_gen);
            self.bfs_queue.clear();
            if !g.in_bounds(zy, zx) {
                continue;
            }
            let s = g.idx(zy, zx);
            self.bfs_seen[s] = gen;
            self.bfs_queue.push((s as u32, 0));
            if self.zk2[s] == 0 {
                self.zk2_touched.push(s as u32);
            }
            self.zk2[s] |= 1;
            let mut head = 0;
            while head < self.bfs_queue.len() {
                let (cur, depth) = self.bfs_queue[head];
                head += 1;
                if depth == 6 {
                    continue;
                }
                let (y, x) = g.yx(cur as usize);
                for (ny, nx) in [(y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)] {
                    if !g.in_bounds(ny, nx) || !VALID.contains(g.at(ny, nx)) {
                        continue;
                    }
                    let ni = g.idx(ny, nx);
                    if self.bfs_seen[ni] == gen {
                        continue;
                    }
                    self.bfs_seen[ni] = gen;
                    if self.zk2[ni] == 0 {
                        self.zk2_touched.push(ni as u32);
                    }
                    self.zk2[ni] |= 1 << (depth + 1);
                    self.bfs_queue.push((ni as u32, depth + 1));
                }
            }
        }
    }

    /// Marks `collected` of node `n` (pellet-like cells on its path after the start, plus the
    /// start if `start_is_pellet`).
    fn mark_collected(&mut self, g: &Grid, n: u32, start_cell: u32, start_is_pellet: bool) -> u32 {
        let gen = Scratch::next_gen(&mut self.collected, &mut self.collected_gen);
        let mut cur = n;
        loop {
            let node = self.nodes[cur as usize];
            if node.parent == NO_PARENT {
                break;
            }
            let c = g.cells[node.cell as usize];
            if grid::END_STATES.contains(c) {
                self.collected[node.cell as usize] = gen;
            }
            cur = node.parent;
        }
        if start_is_pellet {
            self.collected[start_cell as usize] = gen;
        }
        gen
    }

    fn path_of(&self, g: &Grid, n: u32) -> Vec<(i32, i32)> {
        let mut path = Vec::new();
        let mut cur = n;
        loop {
            let node = self.nodes[cur as usize];
            path.push(g.yx(node.cell as usize));
            if node.parent == NO_PARENT {
                break;
            }
            cur = node.parent;
        }
        path.reverse();
        path
    }
}

#[inline]
fn dead_contains(dead: Option<&DeadEnds>, g: &Grid, p: (i32, i32)) -> Result<bool, Exc> {
    match dead {
        Some(d) => Ok(d.contains(g, p)),
        None => Err(Exc::NullDeadEnds),
    }
}

/// Parameters of `DijkstraSearch` that vary between calls (the rest are the C# defaults used by
/// `BotService`).
#[derive(Clone, Debug)]
pub struct DijkstraParams {
    pub target_pellets: i32,
    pub last_pos: (i32, i32),
    pub second_last_pos: (i32, i32),
    pub respect_dead_ends: bool,
    pub use_cluster_boost3: bool,
    pub min_steps: i32,
    pub is_backtracking: bool,
    pub max_pellets: i32,
    pub max_search_steps: i32,
    pub penalize_missed_pellets: bool,
    pub moves_from_nearest_zookeeper: i32,
}

/// `DijkstraMain.DijkstraSearch` with `useClusterCost`, `useClusterBoostSimple`,
/// `useClusterBoost2` and `densestDirectionBoost` false (as `BotService` calls it).
#[allow(clippy::too_many_arguments)]
pub fn dijkstra(
    g: &Grid,
    my_pos: (i32, i32),
    p: &DijkstraParams,
    animals: &[AnimalView],
    zookeepers: &[(i32, i32)],
    dead: Option<&DeadEnds>,
    ties: &mut Ties,
    s: &mut Scratch,
) -> Result<SearchResult, Exc> {
    let rows = g.rows;
    let cols = g.cols;
    if !g.in_bounds(my_pos.0, my_pos.1) {
        return Err(Exc::NotFound);
    }
    s.prepare(g.cells.len());
    let zk_gen = s.mark_zk_area(g, zookeepers);
    let zookeepers_within5 = zookeepers.iter().filter(|&&z| grid::manhattan(z, my_pos) <= 10).count();
    if zookeepers_within5 > 0 {
        s.mark_zk_area2(g, zookeepers);
    }
    // Other animals (by position: an animal on my cell is excluded too), the closest one by
    // Manhattan distance (first in wire order on ties; (0, 0) if none) and its area.
    let mut animal_positions: [(i32, i32); 8] = [(i32::MIN, i32::MIN); 8];
    let mut n_animals = 0;
    for a in animals {
        let ap = (a.y, a.x);
        if ap != my_pos && n_animals < 8 {
            animal_positions[n_animals] = ap;
            n_animals += 1;
        }
    }
    let animal_positions = &animal_positions[..n_animals];
    let mut closest_animal = (0, 0);
    let mut best_d = i32::MAX;
    for &ap in animal_positions {
        let d = grid::manhattan(ap, my_pos);
        if d < best_d {
            best_d = d;
            closest_animal = ap;
        }
    }
    let mut animal_area: [(i32, i32); 5] = [(i32::MIN, i32::MIN); 5];
    animal_area[0] = closest_animal;
    let mut n_area = 1;
    for (y, x) in [
        (closest_animal.0 - 1, closest_animal.1),
        (closest_animal.0 + 1, closest_animal.1),
        (closest_animal.0, closest_animal.1 - 1),
        (closest_animal.0, closest_animal.1 + 1),
    ] {
        if g.in_bounds(y, x) {
            let c = g.at(y, x);
            if c == content::EMPTY || c == content::PELLET {
                animal_area[n_area] = (y, x);
                n_area += 1;
            }
        }
    }
    let animal_area = &animal_area[..n_area];

    let start_cell = g.idx(my_pos.0, my_pos.1) as u32;
    let start_is_pellet = g.cells[start_cell as usize] == content::PELLET;
    let root_fnv = ties.root(my_pos.0, my_pos.1);
    s.nodes.push(Node {
        parent: NO_PARENT,
        cell: start_cell,
        distance: 0,
        pellets: start_is_pellet as i32,
        cost: 0,
        key4: 0xFFFF_FFFF_FFFF_0000 | start_cell as u64,
        fnv: root_fnv,
    });
    s.heap.push(Entry { prio: 0.0, tie: 0, node: 0 });

    let mut target = p.target_pellets;
    let mut steps: i32 = 0;
    // bestResult = (-1, 0, [], int.MaxValue)
    let mut best: Option<u32> = None;
    let mut best_pellets = 0;
    let mut best_cost = i32::MAX;

    let finish = |s: &Scratch, n: Option<u32>, steps: i32| -> SearchResult {
        match n {
            Some(n) => {
                let node = s.nodes[n as usize];
                SearchResult { cost: node.cost, distance: node.distance, pellets: node.pellets, path: s.path_of(g, n), steps }
            }
            None => SearchResult { cost: i32::MAX, distance: -1, pellets: 0, path: Vec::new(), steps },
        }
    };

    while let Some(&top) = s.heap.peek() {
        let st = steps;
        steps += 1;
        if st >= p.max_search_steps {
            // The C# logs `string.Join(" -> ", deadEnds)` here, which throws on null.
            if dead.is_none() {
                return Err(Exc::JoinNullDeadEnds);
            }
            return Ok(finish(s, best, steps));
        }
        s.heap.pop();
        let ni = top.node;
        let node = s.nodes[ni as usize];
        if node.pellets >= target {
            if p.min_steps > steps && target < p.max_pellets {
                target += 1;
            } else {
                return Ok(finish(s, Some(ni), steps));
            }
        }
        if !s.visited.insert(node.key4) {
            continue;
        }
        if node.pellets > best_pellets || (node.pellets == best_pellets && node.cost < best_cost) {
            best = Some(ni);
            best_pellets = node.pellets;
            best_cost = node.cost;
        }
        let cgen = s.mark_collected(g, ni, start_cell, start_is_pellet);
        let (py, px) = g.yx(node.cell as usize);
        let parent_cell = if node.parent == NO_PARENT { u32::MAX } else { s.nodes[node.parent as usize].cell };
        let distance = node.distance;
        for (dy, dx) in [(0, 1), (1, 0), (0, -1), (-1, 0)] {
            let ny = (py + dy + rows) % rows;
            let nx = (px + dx + cols) % cols;
            let c_idx = g.idx(ny, nx);
            let c = g.cells[c_idx];
            if NOT_ALLOWED.contains(c) || zookeepers.contains(&(ny, nx)) {
                continue;
            }
            let collected = s.collected[c_idx] == cgen;
            let mut new_pellets = node.pellets;
            let mut special = false;
            if !collected {
                match c {
                    content::PELLET => new_pellets += 1,
                    content::POWER_PELLET => {
                        new_pellets += 10;
                        special = true;
                    }
                    content::CHAMELEON_CLOAK => {
                        new_pellets += 1;
                        special = true;
                    }
                    content::SCAVENGER => {
                        new_pellets += 8 * 5;
                        special = true;
                    }
                    content::BIG_MOOSE_JUICE => {
                        new_pellets += 3 * 5 * 2;
                        special = true;
                    }
                    _ => {}
                }
            }
            let mut new_cost = distance * 2 + 1;
            if p.penalize_missed_pellets {
                new_cost -= new_pellets;
            } else {
                new_cost -= 3 * new_pellets;
            }
            if zookeepers_within5 > 1 {
                let wraps = (ny == 0 && py == rows - 1)
                    || (ny == rows - 1 && py == 0)
                    || (nx == 0 && px == cols - 1)
                    || (nx == cols - 1 && px == 0);
                if wraps {
                    new_cost += -3;
                }
            }
            let child_key4 = (node.key4 << 16) | c_idx as u64;
            if s.visited.contains(child_key4) {
                new_cost += 2;
            }
            if p.penalize_missed_pellets && c != content::PELLET && zookeepers_within5 <= 1 {
                new_cost += (15.0 / (1.0 + distance as f64 * 0.5)) as i32;
            }
            if p.respect_dead_ends && dead_contains(dead, g, (ny, nx))? {
                new_cost += 500;
            }
            let mut backtrack = 0;
            if p.last_pos == (ny, nx) && !dead_contains(dead, g, (ny, nx))? {
                backtrack = if p.is_backtracking {
                    397
                } else if distance < 2 {
                    23
                } else {
                    7
                };
            }
            if parent_cell == c_idx as u32 {
                if !dead_contains(dead, g, (ny, nx))? {
                    backtrack += 399;
                }
                if zookeepers_within5 > 0 {
                    backtrack += 20000;
                }
            }
            new_cost += backtrack;
            if p.second_last_pos == (ny, nx) && p.last_pos != (ny, nx) {
                let mut double_back = 0;
                if !dead_contains(dead, g, (ny, nx))? {
                    double_back = if distance <= 2 { 1000 } else { 1 };
                }
                new_cost += double_back;
            }
            if p.moves_from_nearest_zookeeper > 3 {
                for &z in zookeepers {
                    let d = grid::manhattan(z, (ny, nx));
                    if d <= 2 {
                        new_cost += 2 + 4 - d;
                    }
                }
            }
            if s.zk_area[c_idx] == zk_gen {
                new_pellets = 0;
                new_cost += 10000 / (distance + 1);
            }
            if zookeepers_within5 > 0 {
                let bits = s.zk2[c_idx];
                if bits != 0 {
                    const W: [i32; 7] = [40, 30, 20, 20, 20, 10, 10];
                    let mut pen = 0;
                    for (d, w) in W.iter().enumerate() {
                        if bits & (1 << d) != 0 {
                            pen += w;
                        }
                    }
                    new_pellets = 0;
                    new_cost += pen;
                }
            }
            if distance < 2 {
                if animal_positions.contains(&(ny, nx)) {
                    new_cost += 5;
                }
                if animal_area.contains(&(ny, nx)) {
                    new_cost += 3;
                }
            }
            if p.use_cluster_boost3 {
                let coll = &s.collected;
                new_cost -= grid::max_pellets3(g, ny, nx, |i| coll[i] == cgen);
            }
            if special {
                new_cost -= 100;
                match c {
                    content::BIG_MOOSE_JUICE | content::SCAVENGER | content::POWER_PELLET => {
                        new_cost -= if c == content::POWER_PELLET { 100 } else { 200 }
                    }
                    _ => {}
                }
            }
            let (tie, fnv) = ties.child(node.fnv, ny, nx);
            let idx = s.nodes.len() as u32;
            s.nodes.push(Node {
                parent: ni,
                cell: c_idx as u32,
                distance: distance + 1,
                pellets: new_pellets,
                cost: new_cost,
                key4: child_key4,
                fnv,
            });
            s.heap.push(Entry { prio: new_cost as f64, tie, node: idx });
        }
    }
    Ok(finish(s, best, steps))
}

/// Parameters of `AStarSearchPellet` as `BotService` calls it (`pelletBias: 0.0`,
/// `densestCluster: false`).
#[derive(Clone, Debug)]
pub struct AStarParams {
    pub end_states: States,
    pub last_pos: (i32, i32),
    pub second_last_pos: (i32, i32),
    pub respect_dead_ends: bool,
    pub is_backtracking: bool,
    pub max_steps: i32,
}

/// `AStarMain.AStarSearchPellet`.
#[allow(clippy::too_many_arguments)]
pub fn astar(
    g: &Grid,
    start: (i32, i32),
    p: &AStarParams,
    zookeepers: &[(i32, i32)],
    dead: Option<&DeadEnds>,
    warps: Option<&Warps>,
    ties: &mut Ties,
    s: &mut Scratch,
) -> Result<SearchResult, Exc> {
    let rows = g.rows;
    let cols = g.cols;
    if !g.in_bounds(start.0, start.1) {
        return Err(Exc::NotFound);
    }
    s.prepare(g.cells.len());
    let zk_gen = s.mark_zk_area(g, zookeepers);
    // zookeeperAreaPositions2 and the animal sets are computed by the C# but never used here.
    let start_cell = g.idx(start.0, start.1) as u32;
    s.nodes.push(Node {
        parent: NO_PARENT,
        cell: start_cell,
        distance: 0,
        pellets: 0,
        cost: 0,
        key4: 0xFFFF_FFFF_FFFF_0000 | start_cell as u64,
        fnv: ties.root(start.0, start.1),
    });
    s.heap.push(Entry { prio: 1_000_000.0, tie: 0, node: 0 });
    let (end_pos, is_warp) = grid::find_closest_end_state_warp_old(g, start, p.end_states, warps);
    let result_of = |s: &Scratch, e: Entry, steps: i32| -> SearchResult {
        let node = s.nodes[e.node as usize];
        SearchResult { cost: e.prio as i32, distance: node.distance, pellets: node.pellets, path: s.path_of(g, e.node), steps }
    };
    let mut steps = 0;
    while let Some(&top) = s.heap.peek() {
        steps += 1;
        if steps > p.max_steps {
            if dead.is_none() {
                return Err(Exc::JoinNullDeadEnds);
            }
            return Ok(result_of(s, top, steps));
        }
        s.heap.pop();
        let node = s.nodes[top.node as usize];
        let (py, px) = g.yx(node.cell as usize);
        if p.end_states.contains(g.cells[node.cell as usize]) {
            return Ok(result_of(s, top, steps));
        }
        for (dy, dx) in [(0, 1), (1, 0), (0, -1), (-1, 0)] {
            let ny = (py + dy + rows) % rows;
            let nx = (px + dx + cols) % cols;
            let c_idx = g.idx(ny, nx);
            let c = g.cells[c_idx];
            if NOT_ALLOWED.contains(c) || zookeepers.contains(&(ny, nx)) {
                continue;
            }
            let mut new_pellets = node.pellets + (c == content::PELLET) as i32;
            let key4 = (node.key4 << 16) | c_idx as u64;
            if s.visited.contains(key4) {
                continue;
            }
            let new_distance = node.distance + 10;
            let heuristic = if !is_warp {
                (end_pos.0 - ny).abs() + (end_pos.1 - nx).abs()
            } else {
                ((end_pos.0 - ny).abs() + (end_pos.1 - nx).abs())
                    .min(((rows - end_pos.0) - ny).abs() + ((cols - end_pos.1) - nx).abs())
            };
            let mut backtrack = 0;
            if p.last_pos == (ny, nx) {
                backtrack = if p.is_backtracking { 397 } else { 7 };
            }
            let mut double_back = 0;
            if p.second_last_pos == (ny, nx) && p.last_pos != (ny, nx) && !dead_contains(dead, g, (ny, nx))? {
                double_back = 12;
            }
            // newDistance + 10 * heuristic - pelletBias * newPellets (pelletBias = 0.0)
            let mut prio = (new_distance + 10 * heuristic) as f64 - 0.0 * new_pellets as f64 + backtrack as f64 + double_back as f64;
            if s.zk_area[c_idx] == zk_gen {
                prio += (10000 / (node.distance + 1)) as f64;
                new_pellets = 0;
            }
            if p.respect_dead_ends && dead_contains(dead, g, (ny, nx))? {
                prio += 800.0;
            }
            let (tie, fnv) = ties.child(node.fnv, ny, nx);
            let idx = s.nodes.len() as u32;
            s.nodes.push(Node {
                parent: top.node,
                cell: c_idx as u32,
                distance: new_distance,
                pellets: new_pellets,
                cost: 0,
                key4,
                fnv,
            });
            s.heap.push(Entry { prio: prio + 0.0, tie, node: idx });
            s.visited.insert(key4);
        }
    }
    Ok(SearchResult { cost: -1, distance: -1, pellets: 0, path: Vec::new(), steps })
}

/// `BotSearch.EscapeZookeeper`: best-first away from `zk` until 6 (Manhattan) away.
pub fn escape(g: &Grid, start: (i32, i32), zk: (i32, i32), ties: &mut Ties, s: &mut Scratch) -> Result<SearchResult, Exc> {
    let rows = g.rows;
    let cols = g.cols;
    if !g.in_bounds(start.0, start.1) {
        return Err(Exc::NotFound);
    }
    s.prepare(g.cells.len());
    let seen_gen = Scratch::next_gen(&mut s.bfs_seen, &mut s.bfs_gen);
    let start_cell = g.idx(start.0, start.1) as u32;
    s.nodes.push(Node {
        parent: NO_PARENT,
        cell: start_cell,
        distance: 0,
        pellets: (g.cells[start_cell as usize] == content::PELLET) as i32,
        cost: 0,
        key4: 0,
        fnv: ties.root(start.0, start.1),
    });
    s.heap.push(Entry { prio: 0.0, tie: 0, node: 0 });
    let result_of = |s: &Scratch, n: u32, steps: i32| -> SearchResult {
        let node = s.nodes[n as usize];
        SearchResult { cost: 0, distance: node.distance, pellets: node.pellets, path: s.path_of(g, n), steps }
    };
    let mut steps = 0;
    while !s.heap.is_empty() && steps < 1000 {
        steps += 1;
        let top = s.heap.pop().expect("non-empty");
        let node = s.nodes[top.node as usize];
        let (py, px) = g.yx(node.cell as usize);
        if (py - zk.0).abs() + (px - zk.1).abs() >= 6 {
            return Ok(result_of(s, top.node, steps));
        }
        if s.bfs_seen[node.cell as usize] == seen_gen {
            continue;
        }
        s.bfs_seen[node.cell as usize] = seen_gen;
        for (dy, dx) in [(0, 1), (1, 0), (0, -1), (-1, 0)] {
            let ny = (py + dy + rows) % rows;
            let nx = (px + dx + cols) % cols;
            let c_idx = g.idx(ny, nx);
            let c = g.cells[c_idx];
            if NOT_ALLOWED.contains(c) || s.bfs_seen[c_idx] == seen_gen {
                continue;
            }
            let new_pellets = node.pellets + (c == content::PELLET) as i32;
            let dz = (ny - zk.0).abs() + (nx - zk.1).abs();
            let prio = -(dz as f64) + node.distance as f64 * 0.1;
            let (tie, fnv) = ties.child(node.fnv, ny, nx);
            let idx = s.nodes.len() as u32;
            s.nodes.push(Node {
                parent: top.node,
                cell: c_idx as u32,
                distance: node.distance + 1,
                pellets: new_pellets,
                cost: 0,
                key4: 0,
                fnv,
            });
            s.heap.push(Entry { prio: prio + 0.0, tie, node: idx });
        }
    }
    if let Some(&top) = s.heap.peek() {
        return Ok(result_of(s, top.node, steps));
    }
    Ok(SearchResult { cost: 0, distance: -1, pellets: 0, path: Vec::new(), steps })
}
