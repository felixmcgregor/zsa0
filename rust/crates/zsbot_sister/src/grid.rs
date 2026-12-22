//! Literal ports of sisterbottina's small helpers: `Utils.ToGrid`, the zookeeper/animal "area"
//! sets of `Utils`, `Search.GetClosestZookeeper`, `Search.GetMovesFromNearestZookeeper`,
//! `Search.FindDeadEnds`, `Search.CheckWarp`, the warp-distance functions of `ASearch` and
//! `BotSearch.CalculateMaxPellets3`. Coordinates are `(y, x)` like the C# tuples; the grid is
//! `grid[y * cols + x]` (`int[rows, cols]` in C#).

/// Cell contents (`Enums/CellContent.cs`).
pub mod content {
    pub const EMPTY: u8 = 0;
    pub const WALL: u8 = 1;
    pub const PELLET: u8 = 2;
    pub const ZOOKEEPER_SPAWN: u8 = 3;
    pub const ANIMAL_SPAWN: u8 = 4;
    pub const POWER_PELLET: u8 = 5;
    pub const CHAMELEON_CLOAK: u8 = 6;
    pub const SCAVENGER: u8 = 7;
    pub const BIG_MOOSE_JUICE: u8 = 8;
}

/// `PowerUpType` (`Enums/PowerUpType.cs`).
pub mod power {
    pub const POWER_PELLET: u8 = 0;
    pub const CHAMELEON_CLOAK: u8 = 1;
    pub const SCAVENGER: u8 = 2;
    pub const BIG_MOOSE_JUICE: u8 = 3;
}

/// A `HashSet<int>` of cell contents as a bit mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct States(pub u32);

impl States {
    #[inline]
    pub fn contains(self, c: u8) -> bool {
        c < 32 && (self.0 >> c) & 1 == 1
    }
}

const fn states(list: &[u8]) -> States {
    let mut m = 0u32;
    let mut i = 0;
    while i < list.len() {
        m |= 1 << list[i];
        i += 1;
    }
    States(m)
}

/// `_notAllowedStates`: Wall, AnimalSpawn.
pub const NOT_ALLOWED: States = states(&[1, 4]);
/// `_endStates`: Pellet, PowerPellet, ChameleonCloak, Scavenger, BigMooseJuice.
pub const END_STATES: States = states(&[2, 5, 6, 7, 8]);
/// `_pelletStates`: Pellet, PowerPellet.
pub const PELLET_STATES: States = states(&[2, 5]);
/// `_powerStates`: PowerPellet, Scavenger, BigMooseJuice.
pub const POWER_STATES: States = states(&[5, 7, 8]);
/// `_powerStatesChased`: PowerPellet, ChameleonCloak, Scavenger, BigMooseJuice.
pub const POWER_STATES_CHASED: States = states(&[5, 6, 7, 8]);

/// `int[,] grid` plus the other outputs of `Utils.ToGrid`.
#[derive(Clone, Debug, Default)]
pub struct Grid {
    pub rows: i32,
    pub cols: i32,
    pub cells: Vec<u8>,
}

impl Grid {
    #[inline]
    pub fn at(&self, y: i32, x: i32) -> u8 {
        self.cells[(y * self.cols + x) as usize]
    }

    #[inline]
    pub fn idx(&self, y: i32, x: i32) -> usize {
        (y * self.cols + x) as usize
    }

    #[inline]
    pub fn yx(&self, idx: usize) -> (i32, i32) {
        ((idx as i32) / self.cols, (idx as i32) % self.cols)
    }

    #[inline]
    pub fn in_bounds(&self, y: i32, x: i32) -> bool {
        y >= 0 && y < self.rows && x >= 0 && x < self.cols
    }

    /// Fills the grid from a view's cells (`Utils.ToGrid`) and returns `(pelletCount,
    /// powerUpPositions)`. `powerUpPositions` lists PowerPellet/Scavenger/BigMooseJuice cells in
    /// the order of the engine's `Cells` list, which is x-major (x outer, y inner).
    pub fn load(&mut self, width: i32, height: i32, cells: &[u8], power_ups: &mut Vec<(i32, i32)>) -> i32 {
        self.rows = height;
        self.cols = width;
        self.cells.clear();
        self.cells.extend_from_slice(cells);
        let mut pellets = 0;
        for &c in cells {
            if c == content::PELLET {
                pellets += 1;
            }
        }
        power_ups.clear();
        for x in 0..width {
            for y in 0..height {
                let c = cells[(y * width + x) as usize];
                if c == 5 || c == 7 || c == 8 {
                    power_ups.push((y, x));
                }
            }
        }
        pellets
    }
}

#[inline]
pub fn manhattan(a: (i32, i32), b: (i32, i32)) -> i32 {
    (a.0 - b.0).abs() + (a.1 - b.1).abs()
}

/// `Search.GetClosestZookeeper`: the first zookeeper (wire order) with the strictly smallest
/// Manhattan distance (no wrap). `((-1, -1), int.MaxValue)` when there is none.
pub fn closest_zookeeper(start: (i32, i32), zookeepers: &[(i32, i32)]) -> ((i32, i32), i32) {
    let mut closest = (-1, -1);
    let mut min = i32::MAX;
    for &z in zookeepers {
        let d = manhattan(start, z);
        if d < min {
            min = d;
            closest = z;
        }
    }
    (closest, min)
}

/// `Search.GetMovesFromNearestZookeeper`: A* with the Manhattan heuristic over every non-wall
/// cell, without wrapping. The heuristic is consistent, so the result is the shortest path
/// length whatever the priority queue's tie-breaking: a BFS gives the same number.
/// `int.MaxValue` if the zookeeper cannot be reached.
pub fn moves_from_nearest_zookeeper(g: &Grid, start: (i32, i32), zk: (i32, i32), dist: &mut Vec<i32>, queue: &mut Vec<u32>) -> i32 {
    if start == zk {
        return 0;
    }
    if !g.in_bounds(start.0, start.1) || !g.in_bounds(zk.0, zk.1) {
        // C#: the goal is never popped (out of bounds cells are never expanded): MaxValue.
        // An out-of-bounds start throws in the C# (grid index); cannot happen in practice.
        return i32::MAX;
    }
    let n = g.cells.len();
    dist.clear();
    dist.resize(n, -1);
    queue.clear();
    let s = g.idx(start.0, start.1);
    let goal = g.idx(zk.0, zk.1);
    dist[s] = 0;
    queue.push(s as u32);
    let mut head = 0;
    while head < queue.len() {
        let cur = queue[head] as usize;
        head += 1;
        let (y, x) = g.yx(cur);
        let d = dist[cur];
        for (dy, dx) in [(0, 1), (1, 0), (0, -1), (-1, 0)] {
            let ny = y + dy;
            let nx = x + dx;
            if !g.in_bounds(ny, nx) || g.at(ny, nx) == content::WALL {
                continue;
            }
            let ni = g.idx(ny, nx);
            if dist[ni] >= 0 {
                continue;
            }
            dist[ni] = d + 1;
            if ni == goal {
                return d + 1;
            }
            queue.push(ni as u32);
        }
    }
    i32::MAX
}

/// `Search.FindDeadEnds`: cells with a single non-wall neighbour (with wrap), grown by every
/// non-wall neighbour that has exactly one "safe" exit, until nothing changes. A set, so the
/// iteration order of the C# `HashSet` does not matter. Only walls matter: static per map.
#[derive(Clone, Debug, Default)]
pub struct DeadEnds {
    pub member: Vec<bool>,
    /// The cells, in grid order (only used for counting).
    pub cells: Vec<u32>,
}

impl DeadEnds {
    #[inline]
    pub fn contains(&self, g: &Grid, p: (i32, i32)) -> bool {
        // The C# HashSet simply answers false for coordinates off the grid.
        g.in_bounds(p.0, p.1) && self.member[g.idx(p.0, p.1)]
    }

    pub fn count(&self) -> usize {
        self.cells.len()
    }
}

pub fn find_dead_ends(g: &Grid) -> DeadEnds {
    let rows = g.rows;
    let cols = g.cols;
    let n = g.cells.len();
    let wall = |y: i32, x: i32| g.at(y, x) == content::WALL;
    let wrap = |y: i32, x: i32| ((y + rows) % rows, (x + cols) % cols);
    let dirs = [(0, 1), (1, 0), (0, -1), (-1, 0)];
    let mut member = vec![false; n];
    for r in 0..rows {
        for c in 0..cols {
            if wall(r, c) {
                continue;
            }
            let mut exits = 0;
            for (dy, dx) in dirs {
                let (ny, nx) = wrap(r + dy, c + dx);
                if !wall(ny, nx) {
                    exits += 1;
                }
            }
            if exits == 1 {
                member[g.idx(r, c)] = true;
            }
        }
    }
    loop {
        let mut new_points: Vec<usize> = Vec::new();
        for idx in 0..n {
            if !member[idx] {
                continue;
            }
            let (py, px) = g.yx(idx);
            for (dy, dx) in dirs {
                let (ny, nx) = wrap(py + dy, px + dx);
                if wall(ny, nx) || member[g.idx(ny, nx)] {
                    continue;
                }
                let mut safe = 0;
                for (dy2, dx2) in dirs {
                    let (ny2, nx2) = wrap(ny + dy2, nx + dx2);
                    if !wall(ny2, nx2) && !member[g.idx(ny2, nx2)] {
                        safe += 1;
                    }
                }
                if safe == 1 {
                    new_points.push(g.idx(ny, nx));
                }
            }
        }
        // `newPoints` may repeat cells and may contain cells already added in this pass's
        // union; both are no-ops in the C# HashSet.
        let mut changed = false;
        for idx in new_points {
            if !member[idx] {
                member[idx] = true;
                changed = true;
            }
        }
        // The C# loops while newPoints.Count > 0, i.e. as long as a pass found any point; a
        // pass whose points were all already members cannot happen (members are skipped
        // above), so `changed` is the same condition.
        if !changed {
            break;
        }
    }
    let cells = (0..n).filter(|&i| member[i]).map(|i| i as u32).collect();
    DeadEnds { member, cells }
}

/// `Search.CheckWarp`: every non-wall edge cell, in the C# order (top/bottom per column, then
/// left/right per row; corners appear twice).
pub fn check_warp(g: &Grid) -> Vec<(i32, i32)> {
    let rows = g.rows;
    let cols = g.cols;
    let mut w = Vec::new();
    for c in 0..cols {
        if g.at(0, c) != content::WALL {
            w.push((0, c));
        }
        if g.at(rows - 1, c) != content::WALL {
            w.push((rows - 1, c));
        }
    }
    for r in 0..rows {
        if g.at(r, 0) != content::WALL {
            w.push((r, 0));
        }
        if g.at(r, cols - 1) != content::WALL {
            w.push((r, cols - 1));
        }
    }
    w
}

/// Warp points with each point's `getWarpPair` precomputed (it only depends on the list).
#[derive(Clone, Debug, Default)]
pub struct Warps {
    pub points: Vec<(i32, i32)>,
    /// `getWarpPair(warps, grid, p.y, p.x)` for every point in `points`.
    pub pair_of_point: Vec<(i32, i32)>,
}

impl Warps {
    pub fn new(g: &Grid, points: Vec<(i32, i32)>) -> Warps {
        let pair_of_point = points.iter().map(|&(y, x)| warp_pair(&points, g.rows, g.cols, y, x)).collect();
        Warps { points, pair_of_point }
    }
}

/// `ASearch.getWarpPair`: the first warp point that is the strict wrap-around partner of
/// `(y, x)`, else `(-1, -1)`.
pub fn warp_pair(warps: &[(i32, i32)], rows: i32, cols: i32, y: i32, x: i32) -> (i32, i32) {
    for &w in warps {
        if w.0 == y && w.1 == x {
            continue;
        }
        if w.1 == x {
            if (y == 0 && w.0 == rows - 1) || (y == rows - 1 && w.0 == 0) {
                return w;
            }
        } else if w.0 == y && ((x == 0 && w.1 == cols - 1) || (x == cols - 1 && w.1 == 0)) {
            return w;
        }
    }
    (-1, -1)
}

/// `ASearch.FindClosestEndStateWarp`: `(closest, minDistance, usedWarp)`; `closest` is `None`
/// (C# `(-1, -1)` with `int.MaxValue`) when no cell has one of the `states`. Note the C# pairs
/// every warp point with the partner of the *target* cell (usually `(-1, -1)`), which this
/// reproduces.
pub fn find_closest_end_state_warp(g: &Grid, start: (i32, i32), states: States, warps: Option<&Warps>) -> (Option<(i32, i32)>, i32, bool) {
    let mut closest = None;
    let mut min = i32::MAX;
    let mut used = false;
    for r in 0..g.rows {
        for c in 0..g.cols {
            if !states.contains(g.at(r, c)) {
                continue;
            }
            let direct = manhattan(start, (r, c));
            let mut warp_dist = i32::MAX;
            if let Some(w) = warps {
                if !w.points.is_empty() {
                    let wb = warp_pair(&w.points, g.rows, g.cols, r, c);
                    let from_warp = manhattan(wb, (r, c));
                    for &wa in &w.points {
                        if wa != wb {
                            let d = manhattan(start, wa) + from_warp;
                            if d < warp_dist {
                                warp_dist = d;
                            }
                        }
                    }
                }
            }
            let (best, this_used) = if warp_dist < direct { (warp_dist, true) } else { (direct, false) };
            if best < min {
                min = best;
                closest = Some((r, c));
                used = this_used;
            }
        }
    }
    (closest, min, used)
}

/// `ASearch.FindClosestEndStateWarpOld` (the A* goal): `(closest, usedWarp)`, `(-1, -1)` if
/// none. Here the warp path is `toWarp + 1 + fromWarp` and pairs equal to the warp point are
/// not skipped.
pub fn find_closest_end_state_warp_old(g: &Grid, start: (i32, i32), states: States, warps: Option<&Warps>) -> ((i32, i32), bool) {
    let mut closest = (-1, -1);
    let mut min = i32::MAX;
    let mut used = false;
    for r in 0..g.rows {
        for c in 0..g.cols {
            if !states.contains(g.at(r, c)) {
                continue;
            }
            let direct = manhattan(start, (r, c));
            let mut warp_dist = i32::MAX;
            if let Some(w) = warps {
                if !w.points.is_empty() {
                    let wb = warp_pair(&w.points, g.rows, g.cols, r, c);
                    let from_warp = manhattan(wb, (r, c));
                    for &wa in &w.points {
                        let d = manhattan(start, wa) + 1 + from_warp;
                        if d < warp_dist {
                            warp_dist = d;
                        }
                    }
                }
            }
            let (best, this_used) = if warp_dist < direct { (warp_dist, true) } else { (direct, false) };
            if best < min {
                min = best;
                closest = (r, c);
                used = this_used;
            }
        }
    }
    (closest, used)
}

/// `ASearch.GetWarpDistance`: min of the direct Manhattan distance and, over warp points `a`
/// with partner `b != a`, `|start - a| + |b - end|` (the partner may be `(-1, -1)`).
pub fn warp_distance(start: (i32, i32), end: (i32, i32), warps: Option<&Warps>) -> i32 {
    let direct = manhattan(start, end);
    let mut warp_dist = i32::MAX;
    if let Some(w) = warps {
        for (k, &wa) in w.points.iter().enumerate() {
            let wb = w.pair_of_point[k];
            if wa != wb {
                let d = manhattan(start, wa) + manhattan(wb, end);
                if d < warp_dist {
                    warp_dist = d;
                }
            }
        }
    }
    direct.min(warp_dist)
}

/// `BotSearch.CalculateMaxPellets3`: best straight line of up to 3 steps (with wrap, stopped by
/// a not-allowed cell) from `(ny, nx)`; pellets count 1, power pellets/scavengers/moose juice
/// 10, cells in `collected` nothing; 3 as soon as any line reaches 3.
#[inline]
pub fn max_pellets3(g: &Grid, ny: i32, nx: i32, collected: impl Fn(usize) -> bool) -> i32 {
    let rows = g.rows;
    let cols = g.cols;
    let mut best = 0;
    for (dy, dx) in [(0, 1), (1, 0), (0, -1), (-1, 0)] {
        let mut count = 0;
        for step in 1..=3 {
            let cy = (ny + dy * step + rows) % rows;
            let cx = (nx + dx * step + cols) % cols;
            let i = g.idx(cy, cx);
            let c = g.cells[i];
            if NOT_ALLOWED.contains(c) {
                break;
            }
            match c {
                content::SCAVENGER | content::BIG_MOOSE_JUICE | content::POWER_PELLET => {
                    if !collected(i) {
                        count += 10;
                    }
                }
                content::PELLET => {
                    if !collected(i) {
                        count += 1;
                    }
                }
                _ => {}
            }
            if count >= 3 {
                return 3;
            }
        }
        best = best.max(count);
    }
    best
}
