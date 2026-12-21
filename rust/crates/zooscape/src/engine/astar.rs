//! Exact port of the engine's zookeeper pathfinder
//! (`EC2025/Domain/Algorithms/Pathfinding/AStar.cs`), **including which of several equally
//! short paths is returned**.
//!
//! # Why the tie-breaking is subtle
//!
//! The C# keeps the open set in a `HashSet<Node>` and, every iteration, does
//!
//! ```text
//! currentNode = openSet.First();            // goal test on it
//! openSet.Remove(currentNode); closedSet.Add(currentNode);
//! foreach neighbour in [left, right, up, down] (in bounds && traversable, no wrap-around):
//!     skip if closed; openSet.Add(neighbour), or lower G/Parent of the equal open node
//! openSet = openSet.OrderBy(node => node.FCost).ToHashSet();
//! ```
//!
//! so "which node is first" is decided by .NET collection internals:
//!
//! * `HashSet<T>` enumerates its entry slots in index order, skipping freed slots. Hash codes
//!   (which are randomised per process for these types) only affect bucket chains, never the
//!   enumeration order.
//! * `ToHashSet()` of the ordered sequence fills slots `0..n` in sequence order, and LINQ's
//!   `OrderBy` is a stable sort. So at the top of every iteration the open set *is* a sequence
//!   sorted by F, ties in the order of the previous sequence.
//! * `Remove(First())` frees slot 0 and pushes it on the free list; the next `Add` of a new
//!   element reuses the most recently freed slot, later ones append. So the **first** newly
//!   opened neighbour of an iteration lands in slot 0 — in front of every older node — and the
//!   remaining new neighbours go to the back.
//!
//! Net effect: among nodes with equal F, the first new neighbour of the node just expanded is
//! preferred over everything older (a depth-first flavour), while the other new neighbours queue
//! up behind all older nodes of the same F. A node whose G is lowered keeps its place in the
//! pre-sort sequence and is then stably re-sorted under its new, smaller F.
//!
//! [`literal::astar_path_literal`] models those collections directly (slot array, free list,
//! stable sort every iteration). [`AStarSearcher`] / [`astar_path`] produce the same result with
//! one FIFO list per F value. Both are checked against paths produced by the real C#
//! (`tests/primitives_astar.rs`), and against each other.

use std::cell::RefCell;

/// The engine's `AStar.PerformAStarSearch(world, start, end)`.
///
/// * `width`, `height`: `IWorld.Width` / `IWorld.Height`; a coordinate is in bounds iff
///   `0 <= x < width && 0 <= y < height`. Zookeeper paths do **not** wrap around the map edges.
///   (`World` derives the two from swapped array dimensions; harmless, since maps are square.)
/// * `walkable(x, y)`: `world.GetCellContents(x, y).IsTraversable()` (everything except `Wall`
///   and `AnimalSpawn`). Only called for in-bounds coordinates; must be a pure function for the
///   duration of the call.
///
/// Returns the full path, `start` first and `end` last (`Path.Nodes` in order), or `None`
/// exactly when the C# returns `null`: `end` is out of bounds or not walkable, or it cannot be
/// reached. `start` itself does not have to be walkable. `start == end` gives a one-node path.
///
/// The scratch space is kept per thread and reused between calls with the same map size, so
/// calling this in a loop does not allocate per query. [`AStarSearcher`] is the same search
/// with explicitly owned scratch space (and a `first_step` that skips building the path).
pub fn astar_path(
    width: i32,
    height: i32,
    walkable: &dyn Fn(i32, i32) -> bool,
    start: (i32, i32),
    end: (i32, i32),
) -> Option<Vec<(i32, i32)>> {
    thread_local! {
        static SCRATCH: RefCell<Option<AStarSearcher>> = const { RefCell::new(None) };
    }
    SCRATCH.with(|slot| match slot.try_borrow_mut() {
        Ok(mut slot) => {
            if !matches!(&*slot, Some(s) if s.width == width && s.height == height) {
                *slot = Some(AStarSearcher::new(width, height));
            }
            slot.as_mut().expect("just set").path(walkable, start, end)
        }
        // `walkable` itself called `astar_path`: the shared scratch is busy.
        Err(_) => AStarSearcher::new(width, height).path(walkable, start, end),
    })
}

/// What `ZookeeperService` needs from a path: where to go next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirstStep {
    /// The path has a single node (`start == end`); the zookeeper's direction is `Idle`.
    Arrived,
    /// The second node of the path (always a 4-neighbour of `start`).
    Next((i32, i32)),
}

const NONE: u32 = u32::MAX;

const STATE_OPEN: u8 = 0;
const STATE_CLOSED: u8 = 1;
/// In bounds but not walkable (cached so `walkable` runs at most once per cell and query).
const STATE_BLOCKED: u8 = 2;

#[derive(Clone, Copy)]
struct Cell {
    /// Search generation this record belongs to; anything else means "not seen yet".
    stamp: u32,
    state: u8,
    g: i32,
    /// Cell index of the parent node, `NONE` for the start node.
    parent: u32,
    /// Neighbours in the F list this node is in while open.
    next: u32,
    prev: u32,
}

const UNSEEN: Cell = Cell {
    stamp: 0,
    state: STATE_OPEN,
    g: 0,
    parent: NONE,
    next: NONE,
    prev: NONE,
};

/// The open nodes sharing one F value, in open-set order, as a doubly linked list through
/// `Cell::next` / `Cell::prev`.
#[derive(Clone, Copy)]
struct Bucket {
    head: u32,
    tail: u32,
}

const EMPTY_BUCKET: Bucket = Bucket {
    head: NONE,
    tail: NONE,
};

/// Reusable scratch space for many exact A* queries on maps of one size.
///
/// Semantics are identical to [`astar_path`]. A query costs roughly 50-100 ns per expanded node
/// (about 10 us on average for random pairs on a 51x51 competition map), so callers that need
/// zookeeper moves in bulk should cache the [`FirstStep`] per `(start, end)`: walls and animal
/// spawns never change during a game, so neither does the answer.
#[derive(Clone)]
pub struct AStarSearcher {
    width: i32,
    height: i32,
    generation: u32,
    cells: Vec<Cell>,
    /// Open lists indexed by `F - F(start)`. Manhattan distance is a consistent heuristic on a
    /// 4-connected grid without wrap-around, so no F is ever below F(start).
    buckets: Vec<Bucket>,
}

impl AStarSearcher {
    /// Scratch space for `width` x `height` maps (see [`astar_path`] for their meaning).
    pub fn new(width: i32, height: i32) -> Self {
        let n = if width > 0 && height > 0 {
            (width as usize)
                .checked_mul(height as usize)
                .filter(|&n| n <= i32::MAX as usize)
                .expect("map too large")
        } else {
            0
        };
        AStarSearcher {
            width,
            height,
            generation: 0,
            cells: vec![UNSEEN; n],
            buckets: Vec::new(),
        }
    }

    pub fn width(&self) -> i32 {
        self.width
    }

    pub fn height(&self) -> i32 {
        self.height
    }

    /// Same as [`astar_path`].
    pub fn path<F>(
        &mut self,
        walkable: &F,
        start: (i32, i32),
        end: (i32, i32),
    ) -> Option<Vec<(i32, i32)>>
    where
        F: Fn(i32, i32) -> bool + ?Sized,
    {
        if !self.in_bounds(start) {
            // Never happens in the engine (zookeepers stay on the map); kept exact anyway.
            return literal::astar_path_literal(
                self.width,
                self.height,
                &|x, y| walkable(x, y),
                start,
                end,
            );
        }
        if !self.search(walkable, start, end) {
            return None;
        }
        // ConstructPath: follow Parent links back from the end node.
        let w = self.width as u32;
        let mut path = Vec::new();
        let mut idx = self.index(end);
        loop {
            path.push(((idx % w) as i32, (idx / w) as i32));
            idx = self.cells[idx as usize].parent;
            if idx == NONE {
                break;
            }
        }
        path.reverse();
        Some(path)
    }

    /// The second node of the path [`astar_path`] would return, without building the path.
    /// `None` exactly when [`astar_path`] returns `None`.
    pub fn first_step<F>(
        &mut self,
        walkable: &F,
        start: (i32, i32),
        end: (i32, i32),
    ) -> Option<FirstStep>
    where
        F: Fn(i32, i32) -> bool + ?Sized,
    {
        if !self.in_bounds(start) {
            let path = literal::astar_path_literal(
                self.width,
                self.height,
                &|x, y| walkable(x, y),
                start,
                end,
            )?;
            return Some(match path.get(1) {
                Some(&next) => FirstStep::Next(next),
                None => FirstStep::Arrived,
            });
        }
        if !self.search(walkable, start, end) {
            return None;
        }
        let w = self.width as u32;
        let mut idx = self.index(end);
        let mut child = NONE;
        loop {
            let parent = self.cells[idx as usize].parent;
            if parent == NONE {
                break;
            }
            child = idx;
            idx = parent;
        }
        Some(if child == NONE {
            FirstStep::Arrived
        } else {
            FirstStep::Next(((child % w) as i32, (child / w) as i32))
        })
    }

    #[inline]
    fn in_bounds(&self, (x, y): (i32, i32)) -> bool {
        x >= 0 && x < self.width && y >= 0 && y < self.height
    }

    #[inline]
    fn index(&self, (x, y): (i32, i32)) -> u32 {
        (y * self.width + x) as u32
    }

    #[inline]
    fn push_back(&mut self, b: usize, idx: u32) {
        if b >= self.buckets.len() {
            self.buckets.resize(b + 1, EMPTY_BUCKET);
        }
        let tail = self.buckets[b].tail;
        self.cells[idx as usize].next = NONE;
        self.cells[idx as usize].prev = tail;
        if tail == NONE {
            self.buckets[b].head = idx;
        } else {
            self.cells[tail as usize].next = idx;
        }
        self.buckets[b].tail = idx;
    }

    #[inline]
    fn push_front(&mut self, b: usize, idx: u32) {
        if b >= self.buckets.len() {
            self.buckets.resize(b + 1, EMPTY_BUCKET);
        }
        let head = self.buckets[b].head;
        self.cells[idx as usize].next = head;
        self.cells[idx as usize].prev = NONE;
        if head == NONE {
            self.buckets[b].tail = idx;
        } else {
            self.cells[head as usize].prev = idx;
        }
        self.buckets[b].head = idx;
    }

    /// Unlink `idx` from list `b`.
    #[inline]
    fn unlink(&mut self, b: usize, idx: u32) {
        let Cell { next, prev, .. } = self.cells[idx as usize];
        if prev == NONE {
            self.buckets[b].head = next;
        } else {
            self.cells[prev as usize].next = next;
        }
        if next == NONE {
            self.buckets[b].tail = prev;
        } else {
            self.cells[next as usize].prev = prev;
        }
    }

    /// Position of `idx` in list `b`, counted from the head.
    fn position_in_bucket(&self, b: usize, idx: u32) -> usize {
        let mut pos = 0;
        let mut cur = self.buckets[b].head;
        while cur != idx {
            debug_assert!(cur != NONE, "open node missing from its F list");
            cur = self.cells[cur as usize].next;
            pos += 1;
        }
        pos
    }

    /// Runs the search. On `true` the parent links from `end` back to `start` are valid.
    /// Requires `start` in bounds.
    fn search<F>(&mut self, walkable: &F, start: (i32, i32), end: (i32, i32)) -> bool
    where
        F: Fn(i32, i32) -> bool + ?Sized,
    {
        // If the end point isn't even walkable, just skip.
        if !self.in_bounds(end) || !walkable(end.0, end.1) {
            return false;
        }

        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.cells.fill(UNSEEN);
            self.generation = 1;
        }
        let generation = self.generation;
        self.buckets.clear();

        let (w, h) = (self.width, self.height);
        let end_idx = self.index(end);
        let h_cost = |x: i32, y: i32| (x - end.0).abs() + (y - end.1).abs();
        let f_base = h_cost(start.0, start.1);

        let start_idx = self.index(start);
        self.cells[start_idx as usize] = Cell {
            stamp: generation,
            ..UNSEEN
        };
        self.push_back(0, start_idx);
        let mut open_count = 1usize;
        let mut min_bucket = 0usize;

        while open_count > 0 {
            // openSet.First(): head of the lowest non-empty F list.
            while self.buckets[min_bucket].head == NONE {
                min_bucket += 1;
            }
            let current = self.buckets[min_bucket].head;
            if current == end_idx {
                return true;
            }

            // openSet.Remove(currentNode); closedSet.Add(currentNode);
            self.unlink(min_bucket, current);
            open_count -= 1;
            self.cells[current as usize].state = STATE_CLOSED;

            let cx = (current % w as u32) as i32;
            let cy = (current / w as u32) as i32;
            let new_g = self.cells[current as usize].g + 1;

            // (cell, F list) of the nodes opened by this expansion, in neighbour order.
            let mut opened = [(0u32, 0usize); 4];
            let mut opened_count = 0usize;
            // (old F list, cell, new F list) of open nodes whose G was lowered.
            let mut lowered = [(0usize, 0u32, 0usize); 4];
            let mut lowered_count = 0usize;

            for (nx, ny) in [(cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)] {
                if nx < 0 || nx >= w || ny < 0 || ny >= h {
                    continue;
                }
                let n_idx = (ny * w + nx) as u32;
                let cell = &mut self.cells[n_idx as usize];
                if cell.stamp == generation {
                    if cell.state != STATE_OPEN {
                        continue; // closed, or known not to be walkable
                    }
                    if new_g < cell.g {
                        let h_n = h_cost(nx, ny);
                        lowered[lowered_count] = (
                            (cell.g + h_n - f_base) as usize,
                            n_idx,
                            (new_g + h_n - f_base) as usize,
                        );
                        lowered_count += 1;
                        cell.g = new_g;
                        cell.parent = current;
                    }
                } else if walkable(nx, ny) {
                    *cell = Cell {
                        stamp: generation,
                        g: new_g,
                        parent: current,
                        ..UNSEEN
                    };
                    opened[opened_count] = (n_idx, (new_g + h_cost(nx, ny) - f_base) as usize);
                    opened_count += 1;
                } else {
                    cell.stamp = generation;
                    cell.state = STATE_BLOCKED;
                }
            }

            // openSet = openSet.OrderBy(node => node.FCost).ToHashSet(), done incrementally.
            // The sequence being sorted is: the first new node (it reused the freed slot 0),
            // the old nodes in their previous (sorted) order, then the other new nodes.

            if lowered_count > 0 {
                // A lowered node is an old node, so the stable sort puts it behind the old nodes
                // that already had its new F (all of them preceded it) and in front of the
                // appended new nodes. Several lowered nodes keep their previous relative order,
                // i.e. by old F, then by position in the old F list.
                if lowered_count > 1 {
                    let unordered = lowered;
                    let mut keyed = [(0usize, 0usize, 0usize); 4];
                    for (i, &(old_b, n_idx, _)) in unordered[..lowered_count].iter().enumerate() {
                        keyed[i] = (old_b, self.position_in_bucket(old_b, n_idx), i);
                    }
                    keyed[..lowered_count].sort_unstable();
                    for (slot, &(_, _, i)) in keyed[..lowered_count].iter().enumerate() {
                        lowered[slot] = unordered[i];
                    }
                }
                let lowered = &lowered[..lowered_count];
                // Unlink all before re-inserting any (positions refer to the old lists).
                for &(old_b, n_idx, _) in lowered.iter() {
                    self.unlink(old_b, n_idx);
                }
                for &(_, n_idx, new_b) in lowered.iter() {
                    self.push_back(new_b, n_idx);
                    min_bucket = min_bucket.min(new_b);
                }
            }

            for (k, &(n_idx, b)) in opened[..opened_count].iter().enumerate() {
                if k == 0 {
                    self.push_front(b, n_idx);
                } else {
                    self.push_back(b, n_idx);
                }
                min_bucket = min_bucket.min(b);
            }
            open_count += opened_count;
        }

        false
    }
}

/// A slow, direct model of the C# implementation and of the .NET collections it relies on.
///
/// This is the specification the fast [`AStarSearcher`] is tested against (and the fallback for
/// an out-of-bounds `start`, which the fast version does not index).
pub mod literal {
    use std::collections::HashSet;

    /// Counters describing one literal search (to know what a test set actually exercised).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct LiteralStats {
        /// Nodes moved from the open to the closed set.
        pub expansions: usize,
        /// Times an open node's G/Parent was lowered.
        pub g_updates: usize,
        /// Iterations in which two or more open nodes were lowered.
        pub multi_update_iterations: usize,
        /// Largest open set seen.
        pub max_open: usize,
    }

    /// `Node`: equality and hash are by coordinates only.
    struct Node {
        x: i32,
        y: i32,
        parent: Option<usize>,
        g_cost: i32,
        h_cost: i32,
    }

    /// The enumeration-order-relevant part of .NET 8 `HashSet<T>`: entries live in slots,
    /// enumeration walks the slots in index order skipping freed ones, `Remove` pushes the slot
    /// on a LIFO free list, `Add` pops the free list before appending a new slot.
    struct SlotSet {
        slots: Vec<Option<usize>>,
        free_list: Vec<usize>,
    }

    impl SlotSet {
        fn new() -> Self {
            SlotSet {
                slots: Vec::new(),
                free_list: Vec::new(),
            }
        }

        fn count(&self) -> usize {
            self.slots.len() - self.free_list.len()
        }

        fn iter(&self) -> impl Iterator<Item = usize> + '_ {
            self.slots.iter().filter_map(|s| *s)
        }

        /// `Add` of an item known not to be present.
        fn add(&mut self, item: usize) {
            match self.free_list.pop() {
                Some(slot) => self.slots[slot] = Some(item),
                None => self.slots.push(Some(item)),
            }
        }

        fn remove(&mut self, item: usize) {
            let slot = self
                .slots
                .iter()
                .position(|s| *s == Some(item))
                .expect("item not in set");
            self.slots[slot] = None;
            self.free_list.push(slot);
        }

        /// `sequence.ToHashSet()` for a sequence of distinct items.
        fn from_sequence(sequence: Vec<usize>) -> Self {
            SlotSet {
                slots: sequence.into_iter().map(Some).collect(),
                free_list: Vec::new(),
            }
        }
    }

    /// Same contract as [`astar_path`](super::astar_path), any `start`.
    pub fn astar_path_literal(
        width: i32,
        height: i32,
        walkable: &dyn Fn(i32, i32) -> bool,
        start: (i32, i32),
        end: (i32, i32),
    ) -> Option<Vec<(i32, i32)>> {
        astar_path_literal_with_stats(width, height, walkable, start, end).0
    }

    /// [`astar_path_literal`] plus counters.
    pub fn astar_path_literal_with_stats(
        width: i32,
        height: i32,
        walkable: &dyn Fn(i32, i32) -> bool,
        start: (i32, i32),
        end: (i32, i32),
    ) -> (Option<Vec<(i32, i32)>>, LiteralStats) {
        let mut stats = LiteralStats::default();

        // IsPointWalkable
        let is_point_walkable =
            |x: i32, y: i32| x >= 0 && x < width && y >= 0 && y < height && walkable(x, y);
        // GridCoords.ManhattanDistance (C# int arithmetic is unchecked)
        let manhattan = |x: i32, y: i32| {
            x.wrapping_sub(end.0)
                .abs()
                .wrapping_add(y.wrapping_sub(end.1).abs())
        };

        // If the end point isn't even walkable, just skip.
        if !is_point_walkable(end.0, end.1) {
            return (None, stats);
        }

        let mut nodes: Vec<Node> = vec![Node {
            x: start.0,
            y: start.1,
            parent: None,
            g_cost: 0,
            h_cost: manhattan(start.0, start.1),
        }];

        let mut open_set = SlotSet::new();
        let mut closed_set: HashSet<(i32, i32)> = HashSet::new();

        open_set.add(0);

        while open_set.count() > 0 {
            stats.max_open = stats.max_open.max(open_set.count());

            let current = open_set.iter().next().expect("non-empty");
            let (cx, cy, cg) = (nodes[current].x, nodes[current].y, nodes[current].g_cost);
            if (cx, cy) == end {
                // endNode.Parent = currentNode.Parent; ConstructPath(endNode)
                let mut path = vec![end];
                let mut node = nodes[current].parent;
                while let Some(id) = node {
                    path.push((nodes[id].x, nodes[id].y));
                    node = nodes[id].parent;
                }
                path.reverse();
                return (Some(path), stats);
            }
            open_set.remove(current);
            closed_set.insert((cx, cy));
            stats.expansions += 1;

            let mut updates_this_iteration = 0;
            let all_neighbours = [
                (cx.wrapping_sub(1), cy),
                (cx.wrapping_add(1), cy),
                (cx, cy.wrapping_sub(1)),
                (cx, cy.wrapping_add(1)),
            ];
            for (nx, ny) in all_neighbours {
                if !is_point_walkable(nx, ny) {
                    continue;
                }
                // new Node(coords, node)
                let neighbour_g = cg + 1;
                if closed_set.contains(&(nx, ny)) {
                    continue;
                }
                let neighbour_h = manhattan(nx, ny);

                // openSet.Add(neighbour) fails iff an equal node is already in the set.
                let open_neighbour = open_set
                    .iter()
                    .find(|&id| nodes[id].x == nx && nodes[id].y == ny);
                match open_neighbour {
                    None => {
                        nodes.push(Node {
                            x: nx,
                            y: ny,
                            parent: Some(current),
                            g_cost: neighbour_g,
                            h_cost: neighbour_h,
                        });
                        open_set.add(nodes.len() - 1);
                    }
                    Some(id) => {
                        if neighbour_g < nodes[id].g_cost {
                            nodes[id].g_cost = neighbour_g;
                            nodes[id].parent = Some(current);
                            stats.g_updates += 1;
                            updates_this_iteration += 1;
                        }
                    }
                }
            }
            if updates_this_iteration >= 2 {
                stats.multi_update_iterations += 1;
            }

            // openSet = openSet.OrderBy((node) => node.FCost).ToHashSet();
            let mut ordered: Vec<usize> = open_set.iter().collect();
            ordered.sort_by_key(|&id| nodes[id].g_cost + nodes[id].h_cost); // stable
            open_set = SlotSet::from_sequence(ordered);
        }

        (None, stats)
    }
}

#[cfg(test)]
mod tests {
    use super::literal::astar_path_literal;
    use super::*;

    fn grid<'a>(rows: &'a [&'a str]) -> (i32, i32, impl Fn(i32, i32) -> bool + 'a) {
        let h = rows.len() as i32;
        let w = rows[0].len() as i32;
        (w, h, move |x: i32, y: i32| {
            rows[y as usize].as_bytes()[x as usize] != b'#'
        })
    }

    #[test]
    fn trivial_cases() {
        let rows = ["....", ".##.", "...."];
        let (w, h, walk) = grid(&rows);
        assert_eq!(astar_path(w, h, &walk, (0, 0), (0, 0)), Some(vec![(0, 0)]));
        assert_eq!(astar_path(w, h, &walk, (0, 0), (1, 1)), None); // end is a wall
        assert_eq!(astar_path(w, h, &walk, (0, 0), (4, 0)), None); // end out of bounds
        assert_eq!(astar_path(w, h, &walk, (1, 1), (1, 1)), None); // start == end on a wall
        let p = astar_path(w, h, &walk, (0, 1), (3, 1)).unwrap();
        assert_eq!(p.len(), 6);
        assert_eq!((p[0], p[5]), ((0, 1), (3, 1)));
    }

    #[test]
    fn unreachable_end_is_none() {
        let rows = ["..#.", "..#.", "..#."];
        let (w, h, walk) = grid(&rows);
        assert_eq!(astar_path(w, h, &walk, (0, 0), (3, 2)), None);
        assert_eq!(astar_path_literal(w, h, &walk, (0, 0), (3, 2)), None);
    }

    #[test]
    fn first_new_neighbour_jumps_the_queue() {
        // Open 3x3 room, corner to corner: every node has F = 4. The start opens Right (slot 0)
        // then Down (appended); Right is expanded next and its first new neighbour again takes
        // slot 0, so the search runs along the top edge and then down the right edge.
        let rows = ["...", "...", "..."];
        let (w, h, walk) = grid(&rows);
        let expected = vec![(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)];
        assert_eq!(
            astar_path(w, h, &walk, (0, 0), (2, 2)),
            Some(expected.clone())
        );
        assert_eq!(
            astar_path_literal(w, h, &walk, (0, 0), (2, 2)),
            Some(expected)
        );
    }

    #[test]
    fn first_step_matches_path() {
        let rows = [".....", ".#.#.", ".....", ".#.#.", "....."];
        let (w, h, walk) = grid(&rows);
        let mut searcher = AStarSearcher::new(w, h);
        for sy in 0..h {
            for sx in 0..w {
                for ey in 0..h {
                    for ex in 0..w {
                        let path = searcher.path(&walk, (sx, sy), (ex, ey));
                        assert_eq!(path, astar_path_literal(w, h, &walk, (sx, sy), (ex, ey)));
                        let step = searcher.first_step(&walk, (sx, sy), (ex, ey));
                        let expected = path.map(|p| match p.get(1) {
                            Some(&n) => FirstStep::Next(n),
                            None => FirstStep::Arrived,
                        });
                        assert_eq!(step, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn one_shot_scratch_survives_size_changes_and_reentrancy() {
        let small = ["...", ".#.", "..."];
        let big = [".....", ".###.", "....."];
        let (sw, sh, small_walk) = grid(&small);
        let (bw, bh, big_walk) = grid(&big);
        for _ in 0..3 {
            assert_eq!(
                astar_path(sw, sh, &small_walk, (0, 0), (2, 2)),
                astar_path_literal(sw, sh, &small_walk, (0, 0), (2, 2))
            );
            assert_eq!(
                astar_path(bw, bh, &big_walk, (0, 2), (4, 0)),
                astar_path_literal(bw, bh, &big_walk, (0, 2), (4, 0))
            );
        }
        // A `walkable` that itself runs a search must not trip over the shared scratch space.
        let nested = |x: i32, y: i32| {
            astar_path(sw, sh, &small_walk, (0, 0), (2, 2)).is_some() && big_walk(x, y)
        };
        assert_eq!(
            astar_path(bw, bh, &nested, (0, 2), (4, 0)),
            astar_path_literal(bw, bh, &big_walk, (0, 2), (4, 0))
        );
    }

    #[test]
    fn out_of_bounds_start_uses_the_literal_model() {
        let rows = ["...", "..."];
        let (w, h, walk) = grid(&rows);
        assert_eq!(
            astar_path(w, h, &walk, (-1, 0), (1, 0)),
            Some(vec![(-1, 0), (0, 0), (1, 0)])
        );
    }
}
