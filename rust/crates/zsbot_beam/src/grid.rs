//! Static map helpers for the search: neighbour tables with the animals' wrap-around, bounded
//! breadth-first searches over a [`Game`]'s cells, and box counts for the Scavenger.
//!
//! Walkability never changes during a game (walls and cages are fixed; everything else a cell can
//! become is walkable), so the tables are built once per map from [`Shared::traversable`].

use zooscape::engine::game::{cell, Game, Shared};

/// Movement actions in table order (`UP, DOWN, LEFT, RIGHT`, the engine's values 1..=4).
pub const MOVES: [u8; 4] = [1, 2, 3, 4];
pub const NONE: u32 = u32::MAX;

/// Weight of a cell for "pellet density" purposes: a pellet counts 1, a power pellet 10 (its
/// score is 10 pellets), anything else 0.
#[inline]
pub fn pellet_weight(c: u8) -> u32 {
    match c {
        cell::PELLET => 1,
        cell::POWER_PELLET => 10,
        _ => 0,
    }
}

pub struct Grid {
    pub w: i32,
    pub h: i32,
    pub n: usize,
    pub trav: Vec<bool>,
    /// `nbr[c][k]`: the cell an animal reaches from `c` with `MOVES[k]` (wrapping at the edges),
    /// or [`NONE`] if that cell is a wall or a cage (the move is blocked).
    pub nbr: Vec<[u32; 4]>,
    stamp: Vec<u32>,
    cur: u32,
    queue: Vec<u32>,
    dist: Vec<u16>,
    first: Vec<u8>,
}

impl Grid {
    pub fn new(shared: &Shared) -> Grid {
        let (w, h) = (shared.width, shared.height);
        let n = (w * h) as usize;
        let trav = shared.traversable.clone();
        let mut nbr = vec![[NONE; 4]; n];
        for y in 0..h {
            for x in 0..w {
                let c = (y * w + x) as usize;
                for (k, &(dx, dy)) in [(0, -1), (0, 1), (-1, 0), (1, 0)].iter().enumerate() {
                    let nx = (x + dx + w) % w;
                    let ny = (y + dy + h) % h;
                    let t = (ny * w + nx) as usize;
                    if trav[t] {
                        nbr[c][k] = t as u32;
                    }
                }
            }
        }
        Grid {
            w,
            h,
            n,
            trav,
            nbr,
            stamp: vec![0; n],
            cur: 0,
            queue: Vec::with_capacity(n),
            dist: vec![0; n],
            first: vec![0; n],
        }
    }

    /// Whether this grid was built for `shared`'s map.
    pub fn matches(&self, shared: &Shared) -> bool {
        self.w == shared.width && self.h == shared.height && self.trav == shared.traversable
    }

    #[inline]
    pub fn idx(&self, x: i32, y: i32) -> usize {
        (y * self.w + x) as usize
    }

    #[inline]
    pub fn xy(&self, c: usize) -> (i32, i32) {
        (c as i32 % self.w, c as i32 / self.w)
    }

    fn next_stamp(&mut self) -> u32 {
        self.cur = self.cur.wrapping_add(1);
        if self.cur == 0 {
            self.stamp.iter_mut().for_each(|s| *s = 0);
            self.cur = 1;
        }
        self.cur
    }

    /// Sum of `weights[d] * pellet_weight` over the cells within BFS distance `weights.len() - 1`
    /// of `start` (start included at distance 0), walking like an animal.
    pub fn potential(&mut self, cells: &[u8], start: usize, weights: &[f64]) -> f64 {
        if weights.is_empty() {
            return 0.0;
        }
        let s = self.next_stamp();
        let radius = (weights.len() - 1) as u16;
        self.queue.clear();
        self.queue.push(start as u32);
        self.stamp[start] = s;
        self.dist[start] = 0;
        let mut head = 0;
        let mut sum = 0.0;
        while head < self.queue.len() {
            let c = self.queue[head] as usize;
            head += 1;
            let d = self.dist[c];
            let pw = pellet_weight(cells[c]);
            if pw > 0 {
                sum += weights[d as usize] * pw as f64;
            }
            if d == radius {
                continue;
            }
            for &t in &self.nbr[c] {
                if t != NONE && self.stamp[t as usize] != s {
                    self.stamp[t as usize] = s;
                    self.dist[t as usize] = d + 1;
                    self.queue.push(t);
                }
            }
        }
        sum
    }

    /// Full BFS distances (animal moves) from `start`; `u16::MAX` where unreachable.
    pub fn distances(&mut self, start: usize, out: &mut Vec<u16>) {
        out.clear();
        out.resize(self.n, u16::MAX);
        self.queue.clear();
        self.queue.push(start as u32);
        out[start] = 0;
        let mut head = 0;
        while head < self.queue.len() {
            let c = self.queue[head] as usize;
            head += 1;
            let d = out[c];
            for &t in &self.nbr[c] {
                if t != NONE && out[t as usize] == u16::MAX {
                    out[t as usize] = d + 1;
                    self.queue.push(t);
                }
            }
        }
    }

    /// First move (`MOVES` value) of a shortest walk from `start` to the nearest cell for which
    /// `target` holds, skipping cells for which `blocked` holds (the start is never blocked).
    /// Ties between equally short walks go to the move tried first: `prefer` (if it is a move),
    /// then `UP, DOWN, LEFT, RIGHT`. Gives up after `limit` cells.
    pub fn first_step_to<T, B>(
        &mut self,
        start: usize,
        prefer: u8,
        limit: usize,
        target: T,
        blocked: B,
    ) -> Option<(u8, u16)>
    where
        T: Fn(usize) -> bool,
        B: Fn(usize) -> bool,
    {
        let s = self.next_stamp();
        self.queue.clear();
        self.stamp[start] = s;
        let mut order = [0usize; 4];
        let mut m = 0;
        if (1..=4).contains(&prefer) {
            order[0] = (prefer - 1) as usize;
            m = 1;
        }
        for k in 0..4 {
            if m < 4 && !order[..m].contains(&k) {
                order[m] = k;
                m += 1;
            }
        }
        for &k in &order {
            let t = self.nbr[start][k];
            if t == NONE || self.stamp[t as usize] == s || blocked(t as usize) {
                continue;
            }
            self.stamp[t as usize] = s;
            self.first[t as usize] = MOVES[k];
            self.dist[t as usize] = 1;
            self.queue.push(t);
        }
        let mut head = 0;
        while head < self.queue.len() {
            let c = self.queue[head] as usize;
            head += 1;
            if target(c) {
                return Some((self.first[c], self.dist[c]));
            }
            if head > limit {
                break;
            }
            let (f, d) = (self.first[c], self.dist[c]);
            for k in 0..4 {
                let t = self.nbr[c][k];
                if t != NONE && self.stamp[t as usize] != s && !blocked(t as usize) {
                    self.stamp[t as usize] = s;
                    self.first[t as usize] = f;
                    self.dist[t as usize] = d + 1;
                    self.queue.push(t);
                }
            }
        }
        None
    }
}

/// Pellet weight in the Scavenger box (`[x-r, x+r] x [y-r, y+r]` clamped to the map, no wrap,
/// like `ProcessScavenger`): pellets count 1, power pellets 10.
pub fn box_weight(g: &Game, x: i32, y: i32, r: i32) -> u32 {
    let (w, h) = (g.width(), g.height());
    let (x0, x1) = ((x - r).max(0), (x + r).min(w - 1));
    let (y0, y1) = ((y - r).max(0), (y + r).min(h - 1));
    let mut sum = 0;
    for cy in y0..=y1 {
        let row = &g.cells[(cy * w + x0) as usize..=(cy * w + x1) as usize];
        for &c in row {
            sum += pellet_weight(c);
        }
    }
    sum
}

/// 2-D prefix sums of [`pellet_weight`] over a map, for O(1) box weights.
pub struct BoxSums {
    w: usize,
    h: usize,
    p: Vec<u32>,
}

impl BoxSums {
    pub fn new(cells: &[u8], w: i32, h: i32) -> BoxSums {
        let (w, h) = (w as usize, h as usize);
        let stride = w + 1;
        let mut p = vec![0u32; stride * (h + 1)];
        for y in 0..h {
            let mut row = 0;
            for x in 0..w {
                row += pellet_weight(cells[y * w + x]);
                p[(y + 1) * stride + x + 1] = p[y * stride + x + 1] + row;
            }
        }
        BoxSums { w, h, p }
    }

    pub fn weight(&self, x: i32, y: i32, r: i32) -> u32 {
        let x0 = (x - r).max(0) as usize;
        let x1 = ((x + r).min(self.w as i32 - 1) + 1) as usize;
        let y0 = (y - r).max(0) as usize;
        let y1 = ((y + r).min(self.h as i32 - 1) + 1) as usize;
        let s = self.w + 1;
        self.p[y1 * s + x1] + self.p[y0 * s + x0] - self.p[y0 * s + x1] - self.p[y1 * s + x0]
    }
}

/// All-pairs shortest walking distances between walkable cells (animal moves, with wrap),
/// filled in row by row ([`AllPairs::advance`]) so the work can be spread over several ticks.
pub struct AllPairs {
    /// cell -> compact index, or `NONE` for walls/cages.
    pub compact: Vec<u32>,
    /// compact index -> cell.
    pub cells: Vec<u32>,
    /// `cells.len()` rows of `cells.len()` distances (`u16::MAX` = unreachable).
    dist: Vec<u16>,
    rows_done: usize,
    queue: Vec<u32>,
}

impl AllPairs {
    pub fn new(grid: &Grid) -> AllPairs {
        let mut compact = vec![NONE; grid.n];
        let mut cells = Vec::new();
        for c in 0..grid.n {
            if grid.trav[c] {
                compact[c] = cells.len() as u32;
                cells.push(c as u32);
            }
        }
        let m = cells.len();
        AllPairs {
            compact,
            cells,
            dist: vec![u16::MAX; m * m],
            rows_done: 0,
            queue: Vec::with_capacity(m),
        }
    }

    pub fn ready(&self) -> bool {
        self.rows_done >= self.cells.len()
    }

    pub fn len(&self) -> usize {
        self.cells.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Computes up to `rows` more rows (one BFS each). Returns the rows computed.
    pub fn advance(&mut self, grid: &Grid, rows: usize) -> usize {
        let m = self.cells.len();
        let mut done = 0;
        while done < rows && self.rows_done < m {
            let r = self.rows_done;
            let row = &mut self.dist[r * m..(r + 1) * m];
            self.queue.clear();
            self.queue.push(self.cells[r]);
            row[r] = 0;
            let mut head = 0;
            while head < self.queue.len() {
                let c = self.queue[head] as usize;
                head += 1;
                let d = row[self.compact[c] as usize];
                for &t in &grid.nbr[c] {
                    if t != NONE {
                        let k = self.compact[t as usize] as usize;
                        if row[k] == u16::MAX {
                            row[k] = d + 1;
                            self.queue.push(t);
                        }
                    }
                }
            }
            self.rows_done += 1;
            done += 1;
        }
        done
    }

    /// The row of distances from compact index `a` (valid once [`ready`](Self::ready)).
    #[inline]
    pub fn row(&self, a: usize) -> &[u16] {
        let m = self.cells.len();
        &self.dist[a * m..(a + 1) * m]
    }

    /// Distance between two cells (`u16::MAX` if either is not walkable or unreachable).
    #[inline]
    pub fn d(&self, a: usize, b: usize) -> u16 {
        let (ca, cb) = (self.compact[a], self.compact[b]);
        if ca == NONE || cb == NONE {
            return u16::MAX;
        }
        self.dist[ca as usize * self.cells.len() + cb as usize]
    }
}
