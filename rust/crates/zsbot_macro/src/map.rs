//! Static map data for planning: the walkable cells (walls and cages never change), animal
//! moves with the map's wrap-around, and shortest-path distances. Distances are BFS rows
//! computed lazily per target node and kept for the game (the graph is undirected, so a row
//! serves both directions): a full all-pairs table would cost ~80-140 ms on the first tick.

use std::cell::OnceCell;
use zooscape::engine::game::cell;

/// No node / no neighbour.
pub const NONE: u32 = u32::MAX;
/// Distance of unreachable pairs.
pub const FAR: u16 = u16::MAX;

/// Movement actions in table order (`dir - 1` indexes [`MapInfo::nbr`]).
pub const DIRS: [u8; 4] = [1, 2, 3, 4];

/// `(dx, dy)` of an engine direction / movement action.
#[inline]
pub fn delta(dir: u8) -> (i32, i32) {
    match dir {
        1 => (0, -1),
        2 => (0, 1),
        3 => (-1, 0),
        4 => (1, 0),
        _ => (0, 0),
    }
}

/// The opposite direction (0 for idle).
#[inline]
pub fn reverse(dir: u8) -> u8 {
    match dir {
        1 => 2,
        2 => 1,
        3 => 4,
        4 => 3,
        _ => 0,
    }
}

pub struct MapInfo {
    pub w: i32,
    pub h: i32,
    /// Number of walkable cells (nodes).
    pub n: usize,
    /// Cell index (`y * w + x`) -> node, or [`NONE`].
    pub node_of: Vec<u32>,
    /// Node -> cell index.
    pub cell_of: Vec<u32>,
    /// Node -> neighbour node per direction (UP, DOWN, LEFT, RIGHT), [`NONE`] if blocked.
    pub nbr: Vec<[u32; 4]>,
    /// Node -> `(x, y)`.
    pub pos: Vec<(i16, i16)>,
    /// Per target node: shortest-path lengths from every node (with wrap-around), built on
    /// first use.
    rows: Vec<OnceCell<Box<[u16]>>>,
}

impl MapInfo {
    /// Builds the tables from a cell grid (`cells[y * w + x]`, engine `CellContents`).
    pub fn new(w: i32, h: i32, cells: &[u8]) -> MapInfo {
        let total = (w * h) as usize;
        let mut node_of = vec![NONE; total];
        let mut cell_of = Vec::new();
        for (i, &c) in cells.iter().enumerate().take(total) {
            if cell::is_traversable(c) {
                node_of[i] = cell_of.len() as u32;
                cell_of.push(i as u32);
            }
        }
        let n = cell_of.len();
        let mut nbr = vec![[NONE; 4]; n];
        for (k, &ci) in cell_of.iter().enumerate() {
            let (x, y) = (ci as i32 % w, ci as i32 / w);
            for (d, slot) in nbr[k].iter_mut().enumerate() {
                let (dx, dy) = delta(d as u8 + 1);
                let nx = (x + dx + w) % w;
                let ny = (y + dy + h) % h;
                *slot = node_of[(ny * w + nx) as usize];
            }
        }
        let pos = cell_of
            .iter()
            .map(|&c| ((c as i32 % w) as i16, (c as i32 / w) as i16))
            .collect();
        let rows = (0..n).map(|_| OnceCell::new()).collect();
        MapInfo { w, h, n, node_of, cell_of, nbr, pos, rows }
    }

    fn bfs(&self, s: u32) -> Box<[u16]> {
        let mut row = vec![FAR; self.n].into_boxed_slice();
        let mut queue: Vec<u32> = Vec::with_capacity(self.n);
        row[s as usize] = 0;
        queue.push(s);
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head] as usize;
            head += 1;
            let du = row[u] + 1;
            for &v in &self.nbr[u] {
                if v != NONE && row[v as usize] == FAR {
                    row[v as usize] = du;
                    queue.push(v);
                }
            }
        }
        row
    }

    /// Distances from every node to `t` (built on first use).
    #[inline]
    pub fn row(&self, t: u32) -> &[u16] {
        self.rows[t as usize].get_or_init(|| self.bfs(t))
    }

    /// Builds up to `k` missing rows, scanning from `*from` (which it advances); `true` once
    /// every row exists.
    pub fn advance_rows(&self, from: &mut usize, k: usize) -> bool {
        let mut left = k;
        while *from < self.n {
            if self.rows[*from].get().is_none() {
                if left == 0 {
                    return false;
                }
                left -= 1;
                self.row(*from as u32);
            }
            *from += 1;
        }
        true
    }

    /// Number of distance rows built so far.
    pub fn rows_built(&self) -> usize {
        self.rows.iter().filter(|r| r.get().is_some()).count()
    }

    /// Shortest-path length between two nodes ([`FAR`] if unreachable or either is [`NONE`]).
    /// Uses (and builds) the row of `b`: pass the fixed target second.
    #[inline]
    pub fn d(&self, a: u32, b: u32) -> u16 {
        if a == NONE || b == NONE {
            return FAR;
        }
        self.row(b)[a as usize]
    }

    /// Distances from `(x, y)` (a cell or a cage) to every node.
    pub fn dists_from_xy(&self, x: i32, y: i32) -> std::borrow::Cow<'_, [u16]> {
        let here = self.node(x, y);
        if here != NONE {
            return std::borrow::Cow::Borrowed(self.row(here));
        }
        let mut out = vec![FAR; self.n];
        for d in DIRS {
            let nb = self.step_from(x, y, d);
            if nb == NONE {
                continue;
            }
            for (o, &v) in out.iter_mut().zip(self.row(nb).iter()) {
                *o = (*o).min(v.saturating_add(1));
            }
        }
        std::borrow::Cow::Owned(out)
    }

    #[inline]
    pub fn node(&self, x: i32, y: i32) -> u32 {
        self.node_of[(y * self.w + x) as usize]
    }

    #[inline]
    pub fn xy(&self, node: u32) -> (i32, i32) {
        let (x, y) = self.pos[node as usize];
        (x as i32, y as i32)
    }

    /// Where an animal at `(x, y)` (possibly in its cage, which is not a node) ends up when
    /// moving in `dir`: the neighbour node, or [`NONE`] if the move is blocked.
    #[inline]
    pub fn step_from(&self, x: i32, y: i32, dir: u8) -> u32 {
        let (dx, dy) = delta(dir);
        let nx = (x + dx + self.w) % self.w;
        let ny = (y + dy + self.h) % self.h;
        self.node_of[(ny * self.w + nx) as usize]
    }

    /// Distance from an animal position (node or cage cell) to a node: through the best
    /// neighbour when the animal stands in its cage.
    #[inline]
    pub fn d_from_xy(&self, x: i32, y: i32, target: u32) -> u16 {
        let here = self.node(x, y);
        if here != NONE {
            return self.d(here, target);
        }
        let mut best = FAR;
        for dir in DIRS {
            let nb = self.step_from(x, y, dir);
            if nb != NONE {
                let d = self.d(nb, target);
                if d != FAR {
                    best = best.min(d + 1);
                }
            }
        }
        best
    }

    /// Plain Manhattan distance (zookeepers do not wrap).
    #[inline]
    pub fn manhattan(a: (i32, i32), b: (i32, i32)) -> i32 {
        (a.0 - b.0).abs() + (a.1 - b.1).abs()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zooscape::engine::game::Game;
    use zooscape::engine::settings::Settings;

    #[test]
    fn distances_are_symmetric_and_local() {
        let game = Game::new(&Settings::competition(), 7);
        let t = std::time::Instant::now();
        let m = MapInfo::new(game.width(), game.height(), &game.cells);
        eprintln!("nodes {} built in {:?}", m.n, t.elapsed());
        for a in (0..m.n as u32).step_by(37) {
            for b in (0..m.n as u32).step_by(53) {
                assert_eq!(m.d(a, b), m.d(b, a));
            }
            for &nb in &m.nbr[a as usize] {
                if nb != NONE {
                    assert_eq!(m.d(a, nb), 1);
                }
            }
        }
    }
}
