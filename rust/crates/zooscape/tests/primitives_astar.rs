//! `astar::astar_path` against full paths produced by the real
//! `Zooscape.Domain.Algorithms.Pathfinding.AStar.PerformAStarSearch` running on a real `World`.
//!
//! `tests/golden/astar.jsonl` has one JSON object per map:
//! `{"name", "w", "h", "map", "queries": [[sx, sy, ex, ey, path], ...]}` where `path` is `null`
//! (C# returned `null`) or the moves from the start node as a string of `L` (x-1), `R` (x+1),
//! `U` (y-1), `D` (y+1); `""` is the one-node path. The generator verified that every path is
//! start..end in unit steps, so this encoding is lossless.
//!
//! Three implementations are compared with the C# result for every query:
//! the fast `AStarSearcher` (what `astar_path` uses), the slow `literal` model of the .NET
//! collections, and `first_step`.
//!
//! Large dev-time set:
//!
//! ```sh
//! ZOOSCAPE_GOLDEN_FULL=<dir written by "GoldenGen <dir> full"> \
//!     cargo test --release -p zooscape --test primitives_astar -- --ignored --nocapture
//! ```

use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use zooscape::engine::astar::literal::{astar_path_literal_with_stats, LiteralStats};
use zooscape::engine::astar::{astar_path, AStarSearcher, FirstStep};
use zooscape::engine::dotnet_random::DotNetRandom;

type Point = (i32, i32);

fn checked_in_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

fn full_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("ZOOSCAPE_GOLDEN_FULL")
            .expect("set ZOOSCAPE_GOLDEN_FULL to the directory written by `GoldenGen <dir> full`"),
    )
}

/// `CellContents.IsTraversable()`: everything but Wall (1) and AnimalSpawn (4).
fn traversable(cell: u8) -> bool {
    cell != b'1' && cell != b'4'
}

fn decode_path(start: Point, moves: &str) -> Vec<Point> {
    let mut path = vec![start];
    let (mut x, mut y) = start;
    for m in moves.bytes() {
        match m {
            b'L' => x -= 1,
            b'R' => x += 1,
            b'U' => y -= 1,
            b'D' => y += 1,
            _ => panic!("bad move {m}"),
        }
        path.push((x, y));
    }
    path
}

#[derive(Default)]
struct Summary {
    maps: usize,
    map_kinds: BTreeMap<String, usize>,
    queries: usize,
    with_path: usize,
    no_path: usize,
    // query categories
    start_equals_end: usize,
    end_not_walkable: usize,
    end_out_of_bounds: usize,
    start_not_walkable: usize,
    start_out_of_bounds: usize,
    unreachable: usize,
    // what the literal model saw
    literal_checked: usize,
    expansions: usize,
    g_updates: usize,
    queries_with_g_update: usize,
    multi_update_iterations: usize,
    max_open: usize,
    longest_path: usize,
    /// Time spent in `AStarSearcher::path` per map kind, in-bounds starts only (an out-of-bounds
    /// start falls back to the slow literal model and never occurs in the engine).
    fast_time: BTreeMap<String, (Duration, usize)>,
    mismatches: Vec<String>,
}

impl Summary {
    fn mismatch(
        &mut self,
        what: &str,
        map: &str,
        s: Point,
        e: Point,
        expected: &dyn std::fmt::Debug,
        actual: &dyn std::fmt::Debug,
    ) {
        if self.mismatches.len() < 10 {
            self.mismatches.push(format!(
                "{what}: map {map} {s:?} -> {e:?}\n   C#:   {expected:?}\n   Rust: {actual:?}"
            ));
        } else {
            self.mismatches.push(String::new());
        }
    }

    fn print(&self, path: &Path) {
        println!("{}:", path.display());
        println!("    {} maps {:?}", self.maps, self.map_kinds);
        println!(
            "    {} queries: {} with a path (longest {} nodes), {} null",
            self.queries, self.with_path, self.longest_path, self.no_path
        );
        println!(
            "    start==end {}, end not walkable {}, end out of bounds {}, start not walkable {}, start out of bounds {}, walkable-but-unreachable {}",
            self.start_equals_end,
            self.end_not_walkable,
            self.end_out_of_bounds,
            self.start_not_walkable,
            self.start_out_of_bounds,
            self.unreachable
        );
        println!(
            "    literal model on {} queries: {} expansions, {} G-updates in {} queries, {} iterations with >= 2 updates, max open set {}",
            self.literal_checked,
            self.expansions,
            self.g_updates,
            self.queries_with_g_update,
            self.multi_update_iterations,
            self.max_open
        );
        for (kind, (time, n)) in &self.fast_time {
            println!(
                "    fast searcher on {kind:>9}: {:6.2} us/query over {n} queries",
                time.as_secs_f64() * 1e6 / (*n).max(1) as f64
            );
        }
        println!("    mismatches: {}", self.mismatches.len());
    }
}

/// Replays one golden file. `literal_every`: run the slow literal model on every n-th query.
fn check_file(path: &Path, literal_every: usize) -> Summary {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut s = Summary::default();
    let mut counter = 0usize;

    for line in text.lines().filter(|l| !l.is_empty()) {
        let rec: Value = serde_json::from_str(line).expect("valid JSON line");
        let name = rec["name"].as_str().unwrap();
        let (w, h) = (
            rec["w"].as_i64().unwrap() as i32,
            rec["h"].as_i64().unwrap() as i32,
        );
        let rows: Vec<&[u8]> = rec["map"]
            .as_str()
            .unwrap()
            .split('\n')
            .map(str::as_bytes)
            .collect();
        assert_eq!(rows.len(), h as usize);
        assert!(rows.iter().all(|r| r.len() == w as usize));
        let walkable = |x: i32, y: i32| traversable(rows[y as usize][x as usize]);
        let in_bounds = |(x, y): Point| x >= 0 && x < w && y >= 0 && y < h;

        s.maps += 1;
        let kind = name.split(':').next().unwrap().to_string();
        *s.map_kinds.entry(kind.clone()).or_default() += 1;
        let mut searcher = AStarSearcher::new(w, h);

        for q in rec["queries"].as_array().unwrap() {
            let coord = |i: usize| q[i].as_i64().unwrap() as i32;
            let (start, end) = ((coord(0), coord(1)), (coord(2), coord(3)));
            let expected: Option<Vec<Point>> = q[4].as_str().map(|moves| decode_path(start, moves));
            if let Some(p) = &expected {
                assert_eq!(*p.last().unwrap(), end, "golden path does not end at `end`");
            }

            s.queries += 1;
            counter += 1;
            match &expected {
                Some(p) => {
                    s.with_path += 1;
                    s.longest_path = s.longest_path.max(p.len());
                }
                None => s.no_path += 1,
            }
            let end_walkable = in_bounds(end) && walkable(end.0, end.1);
            if start == end {
                s.start_equals_end += 1;
            }
            if !in_bounds(end) {
                s.end_out_of_bounds += 1;
            } else if !end_walkable {
                s.end_not_walkable += 1;
            }
            if !in_bounds(start) {
                s.start_out_of_bounds += 1;
            } else if !walkable(start.0, start.1) {
                s.start_not_walkable += 1;
            }
            if expected.is_none() && end_walkable {
                s.unreachable += 1;
            }

            // Fast implementation, reusing one searcher per map.
            let t = Instant::now();
            let fast = searcher.path(&walkable, start, end);
            if in_bounds(start) {
                let timing = s.fast_time.entry(kind.clone()).or_default();
                timing.0 += t.elapsed();
                timing.1 += 1;
            }
            if fast != expected {
                s.mismatch("AStarSearcher::path", name, start, end, &expected, &fast);
            }

            // first_step must agree with the path.
            let step = searcher.first_step(&walkable, start, end);
            let expected_step = expected.as_ref().map(|p| match p.get(1) {
                Some(&next) => FirstStep::Next(next),
                None => FirstStep::Arrived,
            });
            if step != expected_step {
                s.mismatch(
                    "AStarSearcher::first_step",
                    name,
                    start,
                    end,
                    &expected_step,
                    &step,
                );
            }

            // The public one-shot function (thread-local scratch space).
            let one_shot = astar_path(w, h, &walkable, start, end);
            if one_shot != expected {
                s.mismatch("astar_path", name, start, end, &expected, &one_shot);
            }

            // The literal model of the .NET collections.
            if counter.is_multiple_of(literal_every) {
                let (literal, stats): (_, LiteralStats) =
                    astar_path_literal_with_stats(w, h, &walkable, start, end);
                s.literal_checked += 1;
                s.expansions += stats.expansions;
                s.g_updates += stats.g_updates;
                s.queries_with_g_update += (stats.g_updates > 0) as usize;
                s.multi_update_iterations += stats.multi_update_iterations;
                s.max_open = s.max_open.max(stats.max_open);
                if literal != expected {
                    s.mismatch("astar_path_literal", name, start, end, &expected, &literal);
                }
            }
        }
    }
    s.print(path);
    s
}

#[test]
fn astar_matches_csharp_golden() {
    // The literal model is slow without optimisations; sample it in debug builds.
    let literal_every = if cfg!(debug_assertions) { 4 } else { 1 };
    let s = check_file(&checked_in_dir().join("astar.jsonl"), literal_every);
    assert!(
        s.mismatches.is_empty(),
        "{} mismatches, first ones:\n{}",
        s.mismatches.len(),
        s.mismatches[..s.mismatches.len().min(10)].join("\n")
    );
    // The checked-in subset must stay representative.
    assert!(s.maps >= 60 && s.queries >= 8000);
    assert!(s.map_kinds["gen"] >= 30 && s.map_kinds.len() >= 6);
    assert!(s.start_equals_end > 0 && s.end_not_walkable > 0 && s.end_out_of_bounds > 0);
    assert!(s.start_not_walkable > 0 && s.start_out_of_bounds > 0 && s.unreachable > 0);
    // ... including the rare "lower the G of an open node" branch.
    assert!(s.g_updates > 0);
}

#[test]
#[ignore = "needs the large golden set: ZOOSCAPE_GOLDEN_FULL=<dir>"]
fn astar_matches_csharp_golden_full() {
    let s = check_file(&full_dir().join("astar.jsonl"), 1);
    assert!(
        s.mismatches.is_empty(),
        "{} mismatches, first ones:\n{}",
        s.mismatches.len(),
        s.mismatches[..s.mismatches.len().min(10)].join("\n")
    );
    assert!(s.maps >= 60 && s.queries >= 200_000);
}

// ---------------------------------------------------------------------------------------------
// Fast searcher vs literal model on random maps (no C# involved). The literal model is the one
// validated against the C# above; this widens the coverage of the fast implementation, in
// particular of the rare branches (G-updates, several per iteration).

struct RandomMap {
    n: i32,
    cells: Vec<bool>, // true = walkable
}

impl RandomMap {
    fn new(rng: &mut DotNetRandom, n: i32, wall_percent: i32) -> Self {
        let cells = (0..n * n)
            .map(|_| rng.next_max(100) >= wall_percent)
            .collect();
        RandomMap { n, cells }
    }

    fn walkable(&self, x: i32, y: i32) -> bool {
        self.cells[(y * self.n + x) as usize]
    }
}

#[derive(Default)]
struct CrossCheck {
    queries: usize,
    g_updates: usize,
    multi_update_iterations: usize,
    mismatches: usize,
    first_mismatch: Option<String>,
}

fn cross_check(seed: i32, maps: usize, queries_per_map: usize) -> CrossCheck {
    let mut rng = DotNetRandom::new(seed);
    let mut out = CrossCheck::default();
    for _ in 0..maps {
        let n = 4 + rng.next_max(22);
        let wall_percent = rng.next_max(50);
        let map = RandomMap::new(&mut rng, n, wall_percent);
        let walkable = |x: i32, y: i32| map.walkable(x, y);
        let mut searcher = AStarSearcher::new(n, n);
        for _ in 0..queries_per_map {
            // Mostly anywhere on the map; sometimes just outside it.
            let point = |rng: &mut DotNetRandom| {
                if rng.next_max(40) == 0 {
                    (rng.next_range(-2, n + 2), rng.next_range(-2, n + 2))
                } else {
                    (rng.next_max(n), rng.next_max(n))
                }
            };
            let (start, end) = (point(&mut rng), point(&mut rng));
            let fast = searcher.path(&walkable, start, end);
            let (literal, stats) = astar_path_literal_with_stats(n, n, &walkable, start, end);
            out.queries += 1;
            out.g_updates += stats.g_updates;
            out.multi_update_iterations += stats.multi_update_iterations;
            if fast != literal {
                out.mismatches += 1;
                out.first_mismatch.get_or_insert_with(|| {
                    format!("n={n} walls={wall_percent}% {start:?}->{end:?}\n fast {fast:?}\n literal {literal:?}")
                });
            }
        }
    }
    out
}

#[test]
fn fast_searcher_matches_literal_model_on_random_maps() {
    let maps = if cfg!(debug_assertions) { 120 } else { 600 };
    let c = cross_check(2025, maps, 60);
    println!(
        "fast vs literal: {} queries, {} G-updates, {} multi-update iterations, {} mismatches",
        c.queries, c.g_updates, c.multi_update_iterations, c.mismatches
    );
    assert_eq!(c.mismatches, 0, "{}", c.first_mismatch.unwrap_or_default());
    assert!(c.g_updates > 0);
}

#[test]
#[ignore = "slow: millions of queries, run with --release"]
fn fast_searcher_matches_literal_model_on_random_maps_heavy() {
    let mut total = CrossCheck::default();
    for seed in 1..=40 {
        let c = cross_check(seed, 2500, 40);
        total.queries += c.queries;
        total.g_updates += c.g_updates;
        total.multi_update_iterations += c.multi_update_iterations;
        total.mismatches += c.mismatches;
        if total.first_mismatch.is_none() {
            total.first_mismatch = c.first_mismatch;
        }
    }
    println!(
        "fast vs literal: {} queries, {} G-updates, {} multi-update iterations, {} mismatches",
        total.queries, total.g_updates, total.multi_update_iterations, total.mismatches
    );
    assert_eq!(
        total.mismatches,
        0,
        "{}",
        total.first_mismatch.unwrap_or_default()
    );
}

/// Throughput of the fast searcher on the competition maps of the checked-in set
/// (`cargo test --release -p zooscape --test primitives_astar throughput -- --ignored --nocapture`).
#[test]
#[ignore = "benchmark, run with --release"]
fn astar_throughput_on_competition_maps() {
    let text = fs::read_to_string(checked_in_dir().join("astar.jsonl")).unwrap();
    let (mut queries, mut expansions, mut time) = (0usize, 0usize, Duration::ZERO);
    for line in text.lines().filter(|l| !l.is_empty()) {
        let rec: Value = serde_json::from_str(line).unwrap();
        if !rec["name"]
            .as_str()
            .unwrap()
            .starts_with("gen:51|6|0.0|0.5:")
        {
            continue;
        }
        let (w, h) = (
            rec["w"].as_i64().unwrap() as i32,
            rec["h"].as_i64().unwrap() as i32,
        );
        let rows: Vec<&[u8]> = rec["map"]
            .as_str()
            .unwrap()
            .split('\n')
            .map(str::as_bytes)
            .collect();
        let walkable = |x: i32, y: i32| traversable(rows[y as usize][x as usize]);
        let pairs: Vec<(Point, Point)> = rec["queries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|q| {
                let c = |i: usize| q[i].as_i64().unwrap() as i32;
                ((c(0), c(1)), (c(2), c(3)))
            })
            .filter(|&((sx, sy), _)| sx >= 0 && sx < w && sy >= 0 && sy < h)
            .collect();
        for &(s, e) in &pairs {
            expansions += astar_path_literal_with_stats(w, h, &walkable, s, e)
                .1
                .expansions;
        }
        let mut searcher = AStarSearcher::new(w, h);
        let rounds = 200;
        let t = Instant::now();
        for _ in 0..rounds {
            for &(s, e) in &pairs {
                std::hint::black_box(searcher.first_step(&walkable, s, e));
            }
        }
        time += t.elapsed();
        queries += pairs.len() * rounds;
    }
    let per_round_queries = queries / 200;
    println!(
        "first_step: {:.2} us/query, {:.1} expansions/query, {:.1} ns/expansion",
        time.as_secs_f64() * 1e6 / queries as f64,
        expansions as f64 / per_round_queries as f64,
        time.as_secs_f64() * 1e9 / (expansions * 200) as f64
    );
}
