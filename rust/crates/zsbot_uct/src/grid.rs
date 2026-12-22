//! Static map helpers for the search: animal moves (with the edge wrap), breadth-first distance
//! fields and a bounded "nearest food" search on live cells.
//!
//! Walkability never changes during a game (`Shared::traversable`), so the move table is built
//! once per map. Distances are animal distances: four-neighbour moves that wrap around the map
//! edges, never into walls or cages.

use zooscape::engine::game::{cell, Game, Shared};

/// Action index (0..4) -> engine direction/action value (1..4).
#[inline]
pub fn dir_of(k: usize) -> u8 {
    k as u8 + 1
}

/// The opposite engine direction (`dir::IDLE` stays idle).
#[inline]
pub fn reverse(d: u8) -> u8 {
    match d {
        1 => 2,
        2 => 1,
        3 => 4,
        4 => 3,
        _ => 0,
    }
}

/// Unreachable in a distance field.
pub const FAR: u16 = u16::MAX;

pub struct Grid {
    pub w: i32,
    pub h: i32,
    pub n: usize,
    pub trav: Vec<bool>,
    /// `nbr[c][k]`: the cell an animal on `c` reaches with direction `k + 1` (itself if the
    /// move is blocked).
    pub nbr: Vec<[u32; 4]>,
    queue: Vec<u32>,
    /// Scratch for [`Grid::nearest_food_dir`]: generation-stamped marks and first steps.
    mark: Vec<u32>,
    first: Vec<u8>,
    gen: u32,
}

impl Grid {
    pub fn new(shared: &Shared) -> Grid {
        let (w, h) = (shared.width, shared.height);
        let n = (w * h) as usize;
        let trav = shared.traversable.clone();
        let mut nbr = vec![[0u32; 4]; n];
        for y in 0..h {
            for x in 0..w {
                let c = (y * w + x) as usize;
                for k in 0..4 {
                    let (dx, dy) = match k {
                        0 => (0, -1),
                        1 => (0, 1),
                        2 => (-1, 0),
                        _ => (1, 0),
                    };
                    let nx = (x + dx + w) % w;
                    let ny = (y + dy + h) % h;
                    let d = (ny * w + nx) as usize;
                    nbr[c][k] = if trav[d] { d as u32 } else { c as u32 };
                }
            }
        }
        Grid {
            w,
            h,
            n,
            trav,
            nbr,
            queue: Vec::with_capacity(n),
            mark: vec![0; n],
            first: vec![0; n],
            gen: 0,
        }
    }

    #[inline]
    pub fn idx(&self, x: i32, y: i32) -> usize {
        (y * self.w + x) as usize
    }

    #[inline]
    pub fn xy(&self, c: usize) -> (i32, i32) {
        (c as i32 % self.w, c as i32 / self.w)
    }

    /// Multi-source BFS distances (animal moves) into `dist` (resized to the map).
    pub fn bfs(&mut self, sources: &[usize], dist: &mut Vec<u16>) {
        dist.clear();
        dist.resize(self.n, FAR);
        self.queue.clear();
        for &s in sources {
            if dist[s] != 0 {
                dist[s] = 0;
                self.queue.push(s as u32);
            }
        }
        let mut head = 0;
        while head < self.queue.len() {
            let c = self.queue[head] as usize;
            head += 1;
            let dc = dist[c];
            for k in 0..4 {
                let d = self.nbr[c][k] as usize;
                if dist[d] == FAR {
                    dist[d] = dc + 1;
                    self.queue.push(d as u32);
                }
            }
        }
    }

    /// First step (action index 0..4) of a shortest path from `from` to the nearest cell for
    /// which `is_food(cell index)` holds, searching at most `max_nodes` cells. `None` if no
    /// food is found within that budget.
    pub fn nearest_food_dir<F: Fn(usize) -> bool>(
        &mut self,
        from: usize,
        max_nodes: usize,
        is_food: F,
    ) -> Option<(usize, u32)> {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.mark.iter_mut().for_each(|m| *m = 0);
            self.gen = 1;
        }
        let gen = self.gen;
        self.queue.clear();
        self.mark[from] = gen;
        for k in 0..4 {
            let d = self.nbr[from][k] as usize;
            if self.mark[d] != gen {
                self.mark[d] = gen;
                self.first[d] = k as u8;
                self.queue.push(d as u32);
            }
        }
        let mut head = 0;
        while head < self.queue.len() && head < max_nodes {
            let c = self.queue[head] as usize;
            head += 1;
            if is_food(c) {
                return Some((self.first[c] as usize, c as u32));
            }
            let f = self.first[c];
            for k in 0..4 {
                let d = self.nbr[c][k] as usize;
                if self.mark[d] != gen {
                    self.mark[d] = gen;
                    self.first[d] = f;
                    self.queue.push(d as u32);
                }
            }
        }
        None
    }
}

impl Grid {
    /// Distance from `from` to the nearest cell for which `is_food` holds (not `from` itself),
    /// searching at most `max_nodes` cells.
    pub fn nearest_food_dist<F: Fn(usize) -> bool>(
        &mut self,
        from: usize,
        max_nodes: usize,
        is_food: F,
    ) -> Option<u32> {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.mark.iter_mut().for_each(|m| *m = 0);
            self.gen = 1;
        }
        let gen = self.gen;
        self.queue.clear();
        self.mark[from] = gen;
        self.queue.push(from as u32);
        self.first[from] = 0;
        // `first` doubles as the distance (capped at 255) here.
        let mut head = 0;
        while head < self.queue.len() && head < max_nodes {
            let c = self.queue[head] as usize;
            head += 1;
            if c != from && is_food(c) {
                return Some(self.first[c] as u32);
            }
            let dc = self.first[c];
            for k in 0..4 {
                let d = self.nbr[c][k] as usize;
                if self.mark[d] != gen {
                    self.mark[d] = gen;
                    self.first[d] = dc.saturating_add(1);
                    self.queue.push(d as u32);
                }
            }
        }
        None
    }
}

impl Grid {
    /// `out[c] = max over cells d of value[d] * decay^(moves from c to d)` for walkable cells.
    pub fn decayed_max(&self, value: &[i32], decay: f32) -> Vec<f32> {
        let mut out: Vec<f32> =
            (0..self.n).map(|c| if self.trav[c] { value[c] as f32 } else { 0.0 }).collect();
        // Relaxation in alternating sweeps; a map needs only a few.
        for round in 0..200 {
            let mut changed = false;
            for i in 0..self.n {
                let c = if round % 2 == 0 { i } else { self.n - 1 - i };
                let mut best = out[c];
                for &d in &self.nbr[c] {
                    if self.trav[d as usize] {
                        best = best.max(out[d as usize] * decay);
                    }
                }
                if best > out[c] {
                    out[c] = best;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        out
    }
}

/// Something an animal wants to walk onto: a pellet, a power pellet, or (if it can pick one
/// up) a held power-up.
#[inline]
pub fn is_food(contents: u8, holding: bool) -> bool {
    match contents {
        cell::PELLET | cell::POWER_PELLET => true,
        cell::CHAMELEON_CLOAK | cell::SCAVENGER | cell::BIG_MOOSE_JUICE => !holding,
        _ => false,
    }
}

/// Pellets (power pellets count `pp_weight`) in the box `[x - r, x + r] x [y - r, y + r]`
/// clamped to the map (no wrap), on the live cells of `g`. This is the box a Scavenger with
/// value `r` scores.
pub fn box_pellets(g: &Game, x: i32, y: i32, r: i32, pp_weight: i32) -> i32 {
    let (w, h) = (g.width(), g.height());
    let (x0, x1) = ((x - r).max(0), (x + r).min(w - 1));
    let (y0, y1) = ((y - r).max(0), (y + r).min(h - 1));
    let mut count = 0;
    for cy in y0..=y1 {
        let row = (cy * w) as usize;
        for cx in x0..=x1 {
            match g.cells[row + cx as usize] {
                cell::PELLET => count += 1,
                cell::POWER_PELLET => count += pp_weight,
                _ => {}
            }
        }
    }
    count
}

/// `box_pellets` for every cell at once (2-D prefix sums over `cells`).
pub fn box_pellets_all(cells: &[u8], w: i32, h: i32, r: i32, pp_weight: i32, out: &mut Vec<i32>) {
    let stride = (w + 1) as usize;
    let mut prefix = vec![0i32; stride * (h + 1) as usize];
    for y in 0..h {
        let mut row = 0;
        for x in 0..w {
            row += match cells[(y * w + x) as usize] {
                cell::PELLET => 1,
                cell::POWER_PELLET => pp_weight,
                _ => 0,
            };
            prefix[(y + 1) as usize * stride + (x + 1) as usize] =
                prefix[y as usize * stride + (x + 1) as usize] + row;
        }
    }
    out.clear();
    out.resize((w * h) as usize, 0);
    for y in 0..h {
        for x in 0..w {
            let (x0, x1) = ((x - r).max(0) as usize, ((x + r).min(w - 1) + 1) as usize);
            let (y0, y1) = ((y - r).max(0) as usize, ((y + r).min(h - 1) + 1) as usize);
            out[(y * w + x) as usize] = prefix[y1 * stride + x1] - prefix[y0 * stride + x1]
                - prefix[y1 * stride + x0]
                + prefix[y0 * stride + x0];
        }
    }
}
