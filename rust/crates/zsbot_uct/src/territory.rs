//! Positioning for the next power-up spawn (the model of `zsbot_beam`, copied so that this crate
//! does not depend on it).
//!
//! The animal that is closest (walking distance) to a power-up when it appears almost always
//! gets it: sisterbottina heads for power pellets, Scavengers and juices whenever no other
//! animal is clearly closer, and so does this bot. Where the next power-up appears is not
//! random in an unpredictable way: the engine draws uniformly among the cells that were empty or
//! held a pellet at start-up, are empty or hold a pellet now, are more than 10 (Euclidean) from
//! *every* animal, and have no power-up within the 41x41 box around them
//! (`GameStateService.IsValidPowerUpSpawnPoint`). So for every cell `p` this module computes
//! the probability that an animal standing on `p` when the power-up appears would be strictly
//! closer to it than every opponent (ties count half), given where the opponents are expected
//! to be. The search adds `value x race(p)` at the depth the spawn is expected.

use crate::grid::Grid;
use zooscape::engine::game::{cell, Game};

/// No cell / no compact index.
pub const NONE: u32 = u32::MAX;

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

/// Fills `out` (indexed by cell) with the race-win probability of each walkable cell.
/// `opp` are the opponents' expected positions when the power-up spawns.
pub fn race_map(ap: &AllPairs, grid: &Grid, g: &Game, opp: &[(i32, i32)], out: &mut Vec<f32>) {
    out.clear();
    out.resize(grid.n, 0.0);
    if !ap.ready() {
        return;
    }
    let w = grid.w;
    // Power-up cells: a 41x41 box (clamped, no wrap) around each one is excluded.
    let r = g.settings().power_ups.distance_from_other_power_ups;
    let pr2 = {
        let d = g.settings().power_ups.distance_from_players;
        d * d
    };
    let mut pu: Vec<(i32, i32)> = Vec::new();
    for (c, &v) in g.cells.iter().enumerate() {
        if (cell::POWER_PELLET..=cell::BIG_MOOSE_JUICE).contains(&v) {
            pu.push(((c as i32) % w, (c as i32) / w));
        }
    }
    let opp_compact: Vec<usize> = opp
        .iter()
        .filter_map(|&(x, y)| {
            let k = ap.compact[(y * w + x) as usize];
            (k != NONE).then_some(k as usize)
        })
        .collect();
    // Candidate spawn cells (everything but our own distance rule).
    let mut cand: Vec<(u32, i32, i32, u16)> = Vec::new();
    for (k, &c) in g.shared.spawn_cells.iter().enumerate() {
        let c = c as usize;
        if !matches!(g.cells[c], cell::EMPTY | cell::PELLET) {
            continue;
        }
        let (x, y) = g.shared.spawn_xy[k];
        if pu.iter().any(|&(px, py)| (px - x).abs() <= r && (py - y).abs() <= r) {
            continue;
        }
        if opp.iter().any(|&(ox, oy)| (ox - x) * (ox - x) + (oy - y) * (oy - y) <= pr2) {
            continue;
        }
        let ck = ap.compact[c];
        if ck == NONE {
            continue;
        }
        let m = opp_compact
            .iter()
            .map(|&o| ap.row(o)[ck as usize])
            .min()
            .unwrap_or(u16::MAX);
        cand.push((ck, x, y, m));
    }
    if cand.is_empty() {
        return;
    }
    cand.sort_unstable_by_key(|c| c.0);
    for (a, &pc) in ap.cells.iter().enumerate() {
        let (px, py) = ((pc as i32) % w, (pc as i32) / w);
        let row = ap.row(a);
        let mut total = 0u32;
        let mut win2 = 0u32;
        for &(ck, x, y, m) in &cand {
            let (dx, dy) = (x - px, y - py);
            if dx * dx + dy * dy <= pr2 {
                continue;
            }
            total += 1;
            let d = row[ck as usize];
            if d < m {
                win2 += 2;
            } else if d == m {
                win2 += 1;
            }
        }
        if total > 0 {
            out[pc as usize] = win2 as f32 / (2 * total) as f32;
        }
    }
}
