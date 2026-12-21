//! Literal port of the engine's map generator (`EC2025/MapGenerator`: `Map.cs`, `Maze.cs`,
//! `Stack.cs`, `ExtensionMethods.cs`, `Enums.cs`).
//!
//! The structure deliberately mirrors the C# statement by statement, oddities included, because
//! the output has to be byte-identical for every seed: the order of random draws, LINQ's
//! one-key-per-element stable `OrderBy`, the stale `Cell` snapshots in `AddForks`, and the order
//! in which `ToCharArray` overwrites cells all matter.
//!
//! Verified against the real generator by `tests/primitives_mapgen.rs` (golden maps).

use super::dotnet_random::DotNetRandom;
use std::fmt;

// `CellContents.ToChar()` for the cell kinds the generator emits.
const EMPTY: u8 = b'0';
const WALL: u8 = b'1';
const PELLET: u8 = b'2';
const ZOOKEEPER_SPAWN: u8 = b'3';
const ANIMAL_SPAWN: u8 = b'4';

// `Zooscape.MapGenerator.Direction` ([Flags] byte). A set bit in a maze cell means "open in
// that direction". NOTE: `Maze.AnalyzeCell` uses a *different* private encoding for its
// visited-direction mask (1 = W, 2 = E, 4 = N, 8 = S); see `analyze_cell`.
const DIR_N: u8 = 0b0001;
const DIR_S: u8 = 0b0010;
const DIR_E: u8 = 0b0100;
const DIR_W: u8 = 0b1000;

/// The inputs for which the C# generator throws (or, for seed 0, is not reproducible).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MapGenError {
    /// `Map` replaces seed 0 by a time-seeded random seed; the engine itself rejects it
    /// (`GameStateService.GenerateMap` throws "Invalid seed").
    ZeroSeed,
    /// The C# throws for this size (division by zero, index out of range, `Random.Next`
    /// min > max, ...; sizes below 7 always fail), or never returns (`smoothness * 0.99 >= 1`).
    Unsupported(&'static str),
}

impl fmt::Display for MapGenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MapGenError::ZeroSeed => {
                write!(f, "map seed 0 means 'random seed' in the C# generator")
            }
            MapGenError::Unsupported(why) => write!(f, "the C# map generator throws here: {why}"),
        }
    }
}

impl std::error::Error for MapGenError {}

/// `new Map(size, smoothness, openness, teleports, seed).ToString()`.
///
/// Rows are separated by `'\n'` with no trailing newline; row `y`, column `x` is the
/// `CellContents` digit of cell `(x, y)`. Note the parameter order follows the engine's
/// `generate:size|teleports|smoothness|openness` setting, not the C# constructor.
///
/// The seed is **not** `GameSettings.Seed`: the engine passes the first `Next()` of its
/// `GlobalSeededRandomizer(GameSettings.Seed)`.
///
/// The generator itself accepts more than the engine does: `GameStateService` rejects even
/// sizes before calling it, and a size-7 map has no animal spawns left (the zookeeper area
/// overwrites the only one), which `World` then rejects.
///
/// Panics where the C# throws or hangs (see [`MapGenError`]); use [`try_generate_map`] to get
/// an error instead.
pub fn generate_map(
    size: i32,
    teleports: i32,
    smoothness: f64,
    openness: f64,
    seed: i32,
) -> String {
    match try_generate_map(size, teleports, smoothness, openness, seed) {
        Ok(map) => map,
        Err(e) => {
            panic!("generate_map({size}, {teleports}, {smoothness}, {openness}, {seed}): {e}")
        }
    }
}

/// [`generate_map`] returning an error instead of panicking for inputs the C# cannot handle.
pub fn try_generate_map(
    size: i32,
    teleports: i32,
    smoothness: f64,
    openness: f64,
    seed: i32,
) -> Result<String, MapGenError> {
    // --- Map..ctor ---
    let quadrant_size = size.wrapping_add(1) / 2;
    let maze_size = quadrant_size.wrapping_add(1) / 2;

    if seed == 0 {
        return Err(MapGenError::ZeroSeed);
    }
    // `rng.Next() % _width` divides by zero for 0; negative sizes fail allocating the arrays.
    if maze_size <= 0 {
        return Err(MapGenError::Unsupported("maze size <= 0"));
    }
    // `Maze.AnalyzeCell` then always re-picks its initial "no direction" and spins forever.
    if smoothness * 0.99 >= 1.0 {
        return Err(MapGenError::Unsupported(
            "smoothness * 0.99 >= 1 (endless loop)",
        ));
    }
    let q = quadrant_size as usize;

    let mut rng = DotNetRandom::new(seed);
    let mut maze = Maze::new(maze_size, maze_size, &mut rng, smoothness);
    maze.remove_dead_ends()?;
    maze.add_forks(openness);
    maze.add_teleports(teleports);

    let mut quad_map = truncate_map(&maze.to_char_array(WALL, PELLET), q);

    // Add animal spawn on diagonal in top left quadrant
    let corner_max = (quad_map.len0 / 2) as i32;
    if corner_max < 1 {
        return Err(MapGenError::Unsupported(
            "Random.Next(1, quadrant/2) with quadrant/2 < 1",
        ));
    }
    let corner_dist = maze.rng.next_range(1, corner_max) as usize;
    if corner_dist + 2 >= q {
        return Err(MapGenError::Unsupported(
            "animal spawn area does not fit in the quadrant",
        ));
    }
    for y in corner_dist..corner_dist + 3 {
        for x in corner_dist..corner_dist + 3 {
            quad_map.set(x, y, EMPTY);
        }
    }
    quad_map.set(corner_dist + 1, corner_dist + 1, ANIMAL_SPAWN);

    // Add zookeeper spawn in bottom right corner
    quad_map.set(q - 1, q - 1, ZOOKEEPER_SPAWN);
    quad_map.set(q - 1, q - 2, EMPTY);
    quad_map.set(q - 2, q - 1, EMPTY);
    quad_map.set(q - 2, q - 2, EMPTY);

    // Mirror map horizontally and vertically
    let map = mirror(&mirror(&quad_map, Axis::Horizontal), Axis::Vertical);

    // --- Map.ToString() ---
    Ok(to_map_string(&map))
}

/// A C# rectangular array `T[len0, len1]`, indexed `[i0, i1]` (the C# code uses `[x, y]`).
#[derive(Clone)]
struct Array2<T> {
    len0: usize,
    len1: usize,
    data: Vec<T>,
}

impl<T: Copy> Array2<T> {
    fn new(len0: usize, len1: usize, fill: T) -> Self {
        Array2 {
            len0,
            len1,
            data: vec![fill; len0 * len1],
        }
    }

    #[inline]
    fn get(&self, i0: usize, i1: usize) -> T {
        assert!(i0 < self.len0 && i1 < self.len1, "IndexOutOfRangeException");
        self.data[i0 * self.len1 + i1]
    }

    #[inline]
    fn set(&mut self, i0: usize, i1: usize, value: T) {
        assert!(i0 < self.len0 && i1 < self.len1, "IndexOutOfRangeException");
        self.data[i0 * self.len1 + i1] = value;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Axis {
    Vertical,
    Horizontal,
}

/// `ExtensionMethods.ToMapString`. The loop bounds are (deliberately) the C# ones:
/// `y < GetLength(0)`, `x < GetLength(1)` while indexing `[x, y]`; the map is always square.
fn to_map_string(input: &Array2<u8>) -> String {
    let mut sb = String::with_capacity(input.len0 * (input.len1 + 1));
    for y in 0..input.len0 {
        for x in 0..input.len1 {
            sb.push(input.get(x, y) as char);
        }
        sb.push('\n');
    }
    // `TrimEnd('\r', '\n')`
    let trimmed = sb.trim_end_matches(['\r', '\n']).len();
    sb.truncate(trimmed);
    sb
}

/// `ExtensionMethods.Mirror`.
fn mirror(input: &Array2<u8>, axis: Axis) -> Array2<u8> {
    let base_height = input.len1;
    let base_width = input.len0;
    let x_range = if axis == Axis::Horizontal {
        2 * base_width - 1
    } else {
        base_width
    };
    let y_range = if axis == Axis::Vertical {
        2 * base_height - 1
    } else {
        base_height
    };
    let mut output = Array2::new(x_range, y_range, 0u8);

    for y in 0..y_range {
        for x in 0..x_range {
            let src_x = if x < base_width {
                x
            } else {
                2 * (base_width - 1) - x
            };
            let src_y = if y < base_height {
                y
            } else {
                2 * (base_height - 1) - y
            };
            output.set(x, y, input.get(src_x, src_y));
        }
    }
    output
}

/// `ExtensionMethods.TruncateMap`. `new_size` never exceeds the maze's char array here
/// (`quadrantSize <= 2 * mazeSize`), so the C# argument check cannot fire.
fn truncate_map(original: &Array2<u8>, new_size: usize) -> Array2<u8> {
    assert!(new_size <= original.len1 && new_size <= original.len0);
    let mut result = Array2::new(new_size, new_size, 0u8);
    for y in 0..new_size {
        for x in 0..new_size {
            result.set(x, y, original.get(x, y));
        }
    }
    result
}

/// `Cell.CanTraverse`.
#[inline]
fn can_traverse(cell: u8, direction: u8) -> bool {
    (cell & direction) > 0
}

/// `Cell.Walls()`: the closed sides, always in the order N, S, E, W.
fn walls(cell: u8) -> Vec<u8> {
    let mut w = Vec::with_capacity(4);
    for d in [DIR_N, DIR_S, DIR_E, DIR_W] {
        if !can_traverse(cell, d) {
            w.push(d);
        }
    }
    w
}

/// `List<Direction>.Remove(item)`: removes the first occurrence, if any.
fn list_remove(list: &mut Vec<u8>, item: u8) {
    if let Some(pos) = list.iter().position(|&d| d == item) {
        list.remove(pos);
    }
}

/// `source.OrderBy(_ => rng.Next()).Take(count).ToList()`.
///
/// LINQ computes exactly one key per source element, in source order, the first time the
/// ordered sequence is enumerated, and sorts stably (ties keep source order). `Take(count)` with
/// `count <= 0` returns `Enumerable.Empty` without ever enumerating the source, i.e. **without
/// drawing any random numbers**; an empty source draws none either.
fn order_by_random_take<T>(rng: &mut DotNetRandom, source: Vec<T>, count: i32) -> Vec<T> {
    if count <= 0 {
        return Vec::new();
    }
    let mut keyed: Vec<(i32, T)> = source.into_iter().map(|item| (rng.next(), item)).collect();
    keyed.sort_by_key(|&(key, _)| key); // stable, like LINQ
    keyed.truncate(count as usize);
    keyed.into_iter().map(|(_, item)| item).collect()
}

/// `(int)someDouble` as the x64 CLR evaluates it (`cvttsd2si`): truncation toward zero, and the
/// "integer indefinite" value `int.MinValue` for NaN and out-of-range inputs (Rust's `as`
/// saturates instead).
fn double_to_int(value: f64) -> i32 {
    if value.is_nan() || value >= 2_147_483_648.0 || value <= -2_147_483_649.0 {
        i32::MIN
    } else {
        value as i32
    }
}

/// `MazeState`.
#[derive(Clone, Copy)]
struct MazeState {
    x: i32,
    y: i32,
    dir: i32,
}

/// `Maze`.
struct Maze<'a> {
    /// `Stack` (an `ArrayList` used as a LIFO).
    stack: Vec<MazeState>,
    rng: &'a mut DotNetRandom,
    width: i32,
    height: i32,
    smoothness: f64,
    /// Union-find parent links (`-1` = root).
    maze_base: Vec<i32>,
    /// `Cell[,] Cells` indexed `[x, y]`; each cell is the byte of open `Direction` flags.
    cells: Array2<u8>,
}

impl<'a> Maze<'a> {
    /// `Maze..ctor`. Requires `width, height >= 1`.
    fn new(width: i32, height: i32, rng: &'a mut DotNetRandom, smoothness: f64) -> Self {
        let mut maze = Maze {
            stack: Vec::new(),
            rng,
            smoothness: smoothness * 0.99, // Ensure that smoothness is never a perfect 1.0
            width,
            height,
            // MazeInit(): all cells closed, every cell its own set.
            maze_base: vec![-1; (width * height) as usize],
            cells: Array2::new(width as usize, height as usize, 0u8),
        };

        // C# evaluates constructor arguments left to right: x first, then y.
        let x = maze.rng.next() % maze.width;
        let y = maze.rng.next() % maze.height;
        maze.analyze_cell(MazeState { x, y, dir: 0 });
        maze
    }

    #[inline]
    fn cell(&self, x: i32, y: i32) -> u8 {
        self.cells.get(x as usize, y as usize)
    }

    /// `Cells[x, y] |= (byte)dir` (a new `Cell` replaces the old one).
    #[inline]
    fn or_cell(&mut self, x: i32, y: i32, dir: u8) {
        let v = self.cells.get(x as usize, y as usize) | dir;
        self.cells.set(x as usize, y as usize, v);
    }

    /// `Maze.RemoveDeadEnds`.
    fn remove_dead_ends(&mut self) -> Result<(), MapGenError> {
        for y in 0..self.height {
            for x in 0..self.width {
                let mut walls = walls(self.cell(x, y));
                if walls.len() == 3 {
                    if x == 0 {
                        list_remove(&mut walls, DIR_W);
                    }
                    if x == self.width - 1 {
                        list_remove(&mut walls, DIR_E);
                    }
                    if y == 0 {
                        list_remove(&mut walls, DIR_N);
                    }
                    if y == self.height - 1 {
                        list_remove(&mut walls, DIR_S);
                    }

                    let index = self.rng.next_max(walls.len() as i32) as usize;
                    if index >= walls.len() {
                        // Only possible for a 1-wide maze: `walls[0]` on an empty list throws.
                        return Err(MapGenError::Unsupported("dead end with no removable wall"));
                    }
                    let random_wall = walls[index];
                    self.break_wall(x, y, random_wall);
                }
            }
        }
        Ok(())
    }

    /// `Maze.AddForks`.
    fn add_forks(&mut self, openness: f64) {
        // Both LINQ queries iterate x in the outer loop and y in the inner loop.
        let mut one_walled_count = 0i32;
        // (X, Y, Cell): `Cell` is an immutable class, so the query captures the cell *value at
        // this point*. The loop below keeps reading that stale snapshot even after `BreakWall`
        // replaced `Cells[x, y]` (via a neighbour), so its `walls.Count == 2` test is always
        // true and it may "break" a wall that is already open.
        let mut two_walled_cells: Vec<(i32, i32, u8)> = Vec::new();
        for x in 0..self.cells.len0 as i32 {
            for y in 0..self.cells.len1 as i32 {
                let item = self.cell(x, y);
                match walls(item).len() {
                    1 => one_walled_count += 1,
                    2 => two_walled_cells.push((x, y, item)),
                    _ => {}
                }
            }
        }

        let target_number = double_to_int(self.width.wrapping_mul(self.height) as f64 * openness)
            .wrapping_sub(one_walled_count);

        if target_number <= 0 {
            return;
        }

        let target_cells = order_by_random_take(self.rng, two_walled_cells, target_number);

        for (target_x, target_y, target_cell) in target_cells {
            let mut walls = walls(target_cell);
            if walls.len() == 2 {
                if target_x == 0 {
                    list_remove(&mut walls, DIR_W);
                }
                if target_x == self.width - 1 {
                    list_remove(&mut walls, DIR_E);
                }
                if target_y == 0 {
                    list_remove(&mut walls, DIR_N);
                }
                if target_y == self.height - 1 {
                    list_remove(&mut walls, DIR_S);
                }

                if walls.is_empty() {
                    continue;
                }

                let random_wall = walls[self.rng.next_max(walls.len() as i32) as usize];
                self.break_wall(target_x, target_y, random_wall);
            }
        }
    }

    /// `Maze.AddTeleports`: opens outward-facing sides of border cells of the quadrant; after
    /// mirroring these become the wrap-around tunnels.
    fn add_teleports(&mut self, teleports: i32) {
        let teleports_on_wall = teleports / 2;
        let teleports_on_centre_line = teleports % 2;
        let centre_line_top = self.rng.next_max(2) == 1;

        if teleports_on_centre_line != 0 {
            if centre_line_top {
                self.or_cell(self.width - 1, 0, DIR_N);
            } else {
                self.or_cell(0, self.height - 1, DIR_W);
            }
        }

        let fewer_range = if centre_line_top {
            self.width - 1
        } else {
            self.height - 1
        };
        let fewer_teleports =
            order_by_random_take(self.rng, (0..fewer_range).collect(), teleports_on_wall / 2);

        let more_range = if centre_line_top {
            self.height - 1
        } else {
            self.width - 1
        };
        let more_teleports = order_by_random_take(
            self.rng,
            (0..more_range).collect(),
            teleports_on_wall - fewer_teleports.len() as i32,
        );

        for pos in fewer_teleports {
            if centre_line_top {
                self.or_cell(pos, 0, DIR_N);
            } else {
                self.or_cell(0, pos, DIR_W);
            }
        }

        for pos in more_teleports {
            if centre_line_top {
                self.or_cell(0, pos, DIR_W);
            } else {
                self.or_cell(pos, 0, DIR_N);
            }
        }
    }

    /// `Maze.AnalyzeCell`: randomised depth-first carving with an explicit stack.
    ///
    /// `state.dir` is a mask of directions already tried from the current cell, in this
    /// method's private encoding 1 = W, 2 = E, 4 = N, 8 = S (not the `Direction` enum). With
    /// probability `smoothness` the previous direction is reused — including the initial
    /// `prevDir == 0`, which is "no direction" and just burns random numbers.
    fn analyze_cell(&mut self, mut state: MazeState) {
        let mut dir: i32 = 0;

        loop {
            if state.dir == 15 {
                let mut end = false;
                while state.dir == 15 {
                    match self.stack.pop() {
                        Some(popped) => state = popped,
                        None => {
                            end = true;
                            break;
                        }
                    }
                }
                if end {
                    break;
                }
            } else {
                loop {
                    let prev_dir = dir;
                    // (int)Math.Pow(2, rng.Next() % 4)
                    dir = 1 << (self.rng.next() % 4);

                    if self.rng.next_double() < self.smoothness && (state.dir & prev_dir) == 0 {
                        dir = prev_dir;
                    }

                    let found = (state.dir & dir) != 0;
                    if !(found && state.dir != 15) {
                        break;
                    }
                }

                state.dir |= dir;

                let index_src = self.cell_index(state.x, state.y);

                // The four blocks are separate `if`s in the C#; `dir` selects at most one.

                // W
                if dir == 1 && state.x > 0 {
                    let index_dest = self.cell_index(state.x - 1, state.y);
                    if self.base_cell(index_src) != self.base_cell(index_dest) {
                        self.merge(index_src, index_dest);
                        self.break_wall(state.x, state.y, DIR_W);

                        self.stack.push(state);
                        state.x -= 1;
                        state.dir = 0;
                    }
                }

                // E
                if dir == 2 && state.x < self.width - 1 {
                    let index_dest = self.cell_index(state.x + 1, state.y);
                    if self.base_cell(index_src) != self.base_cell(index_dest) {
                        self.merge(index_src, index_dest);
                        self.break_wall(state.x, state.y, DIR_E);

                        self.stack.push(state);
                        state.x += 1;
                        state.dir = 0;
                    }
                }

                // N
                if dir == 4 && state.y > 0 {
                    let index_dest = self.cell_index(state.x, state.y - 1);
                    if self.base_cell(index_src) != self.base_cell(index_dest) {
                        self.merge(index_src, index_dest);
                        self.break_wall(state.x, state.y, DIR_N);

                        self.stack.push(state);
                        state.y -= 1;
                        state.dir = 0;
                    }
                }

                // S
                if dir == 8 && state.y < self.height - 1 {
                    let index_dest = self.cell_index(state.x, state.y + 1);
                    if self.base_cell(index_src) != self.base_cell(index_dest) {
                        self.merge(index_src, index_dest);
                        self.break_wall(state.x, state.y, DIR_S);

                        self.stack.push(state);
                        state.y += 1;
                        state.dir = 0;
                    }
                }
            }
        }
    }

    /// `Maze.BreakWall`: open `dir` in `(x, y)` and the opposite side in the neighbour.
    fn break_wall(&mut self, x: i32, y: i32, dir: u8) {
        self.or_cell(x, y, dir);
        match dir {
            DIR_N => self.or_cell(x, y - 1, DIR_S),
            DIR_S => self.or_cell(x, y + 1, DIR_N),
            DIR_E => self.or_cell(x + 1, y, DIR_W),
            DIR_W => self.or_cell(x - 1, y, DIR_E),
            _ => {}
        }
    }

    /// `Maze.CellIndex`.
    #[inline]
    fn cell_index(&self, x: i32, y: i32) -> i32 {
        self.width * y + x
    }

    /// `Maze.BaseCell`: union-find root, no path compression.
    fn base_cell(&self, index: i32) -> i32 {
        let mut index = index;
        while self.maze_base[index as usize] >= 0 {
            index = self.maze_base[index as usize];
        }
        index
    }

    /// `Maze.Merge`.
    fn merge(&mut self, index1: i32, index2: i32) {
        let base1 = self.base_cell(index1);
        let base2 = self.base_cell(index2);
        self.maze_base[base2 as usize] = base1;
    }

    /// `Maze.ToCharArray`. Statement order is kept: later writes overwrite earlier ones.
    fn to_char_array(&self, wall_char: u8, empty_char: u8) -> Array2<u8> {
        let width = self.width as usize;
        let height = self.height as usize;
        let mut retval = Array2::new(width * 2, height * 2, 0u8);

        for y in 0..height {
            // Upper margin
            for x in 0..width {
                // Above and left of cell
                retval.set(x * 2, y * 2, wall_char);

                // Above cell
                if can_traverse(self.cells.get(x, y), DIR_N) {
                    retval.set(x * 2 + 1, y * 2, empty_char);
                } else {
                    retval.set(x * 2 + 1, y * 2, wall_char);
                }
            }
            // Above and right of right most cell
            retval.set(width * 2 - 1, y * 2, empty_char);

            // Actual row
            for x in 0..width {
                // Left of cell
                if can_traverse(self.cells.get(x, y), DIR_W) {
                    retval.set(x * 2, y * 2 + 1, empty_char);
                } else {
                    retval.set(x * 2, y * 2 + 1, wall_char);
                }

                // Actual cell
                retval.set(x * 2 + 1, y * 2 + 1, empty_char);
            }
            // Right of right most cell
            retval.set(width * 2 - 1, y * 2 + 1, empty_char);
        }

        // Bottom margin
        for x in 0..width {
            // Below and left of cell
            retval.set(x * 2, height * 2 - 1, empty_char);

            // Below cell
            retval.set(x * 2 + 1, height * 2 - 1, empty_char);
        }

        // Top right and bottom left corners
        retval.set(width * 2 - 1, 0, wall_char);
        retval.set(0, height * 2 - 1, wall_char);

        retval
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn competition_map_shape() {
        let map = generate_map(51, 6, 0.0, 0.5, 123_456_789);
        let rows: Vec<&str> = map.split('\n').collect();
        assert_eq!(rows.len(), 51);
        assert!(rows.iter().all(|r| r.len() == 51));
        assert_eq!(map.bytes().filter(|&c| c == ANIMAL_SPAWN).count(), 4);
        assert_eq!(map.bytes().filter(|&c| c == ZOOKEEPER_SPAWN).count(), 1);
        assert_eq!(rows[25].as_bytes()[25], ZOOKEEPER_SPAWN);
    }

    #[test]
    fn rejects_what_the_engine_rejects() {
        assert_eq!(
            try_generate_map(51, 6, 0.0, 0.5, 0),
            Err(MapGenError::ZeroSeed)
        );
        for size in [-3, -1, 0, 1, 3, 5] {
            assert!(matches!(
                try_generate_map(size, 0, 0.0, 0.5, 7),
                Err(MapGenError::Unsupported(_))
            ));
        }
        assert!(try_generate_map(7, 0, 0.0, 0.5, 7).is_ok());
        assert!(try_generate_map(51, 6, 1.0, 0.5, 7).is_ok());
        assert!(matches!(
            try_generate_map(51, 6, 1.02, 0.5, 7),
            Err(MapGenError::Unsupported(_))
        ));
    }

    #[test]
    fn double_to_int_matches_x64_clr() {
        assert_eq!(double_to_int(84.9), 84);
        assert_eq!(double_to_int(-84.9), -84);
        assert_eq!(double_to_int(f64::NAN), i32::MIN);
        assert_eq!(double_to_int(1e10), i32::MIN);
        assert_eq!(double_to_int(-1e10), i32::MIN);
        assert_eq!(double_to_int(2_147_483_647.5), i32::MAX);
        assert_eq!(double_to_int(-2_147_483_648.5), i32::MIN);
    }
}
