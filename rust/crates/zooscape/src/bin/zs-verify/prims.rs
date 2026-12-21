//! Live cross-checks of the three primitives against the oracle: `System.Random`, the map
//! generator and the zookeeper A*.

use crate::oracle::run_to_end;
use crate::util::SplitMix;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use zooscape::engine::astar::astar_path;
use zooscape::engine::dotnet_random::DotNetRandom;
use zooscape::engine::game::{cell, dir, Game};
use zooscape::engine::mapgen::try_generate_map;
use zooscape::engine::settings::Settings;

/// What a primitive check found.
#[derive(Debug, Default)]
pub struct PrimReport {
    pub name: &'static str,
    /// Seeds, maps or queries compared.
    pub cases: u64,
    /// Individual values compared.
    pub values: u64,
    pub mismatches: u64,
    pub errors: Vec<String>,
    pub detail: String,
}

impl PrimReport {
    pub fn ok(&self) -> bool {
        self.mismatches == 0 && self.errors.is_empty()
    }
}

const MAXES: [i32; 11] = [1, 2, 3, 4, 7, 10, 22, 100, 1289, 65536, 2147483647];
const RANGES: [(i32, i32); 7] = [
    (0, 1),
    (0, 4),
    (1, 13),
    (0, 1289),
    (-5, 5),
    (0, 2147483647),
    (-2147483648, 2147483647),
];

const EDGE_SEEDS: [i32; 12] = [
    0,
    1,
    -1,
    2,
    42,
    i32::MAX,
    i32::MIN,
    i32::MIN + 1,
    161_803_398,
    -161_803_398,
    161_803_399,
    1_434_747_710,
];

fn test_seeds(count: usize, salt: u64) -> Vec<i32> {
    let mut rng = SplitMix::new(0x5eed_0000 ^ salt);
    let mut seeds: Vec<i32> = EDGE_SEEDS.iter().copied().take(count).collect();
    let mut small = 3;
    while seeds.len() < count {
        // A third small seeds (what people type), the rest anywhere in the 32-bit range.
        if seeds.len().is_multiple_of(3) {
            seeds.push(small);
            small += 1;
        } else {
            seeds.push(rng.next_u64() as i32);
        }
    }
    seeds
}

/// `oracle rng - <n>` against [`DotNetRandom`] for `seed_count` seeds, `values` draws per array.
pub fn check_rng(oracle: &Path, seed_count: usize, values: usize) -> PrimReport {
    let mut report = PrimReport {
        name: "rng",
        ..Default::default()
    };
    let seeds = test_seeds(seed_count, 1);
    let input: String = seeds.iter().map(|s| format!("{s}\n")).collect();
    let args = vec!["rng".to_string(), "-".to_string(), values.to_string()];
    let output = match run_to_end(&oracle.to_path_buf(), &args, &input) {
        Ok(output) => output,
        Err(e) => {
            report.errors.push(e.to_string());
            return report;
        }
    };
    let lines: Vec<&str> = output.lines().collect();
    if lines.len() != seeds.len() {
        report.errors.push(format!(
            "oracle printed {} lines for {} seeds",
            lines.len(),
            seeds.len()
        ));
        return report;
    }
    for (&seed, line) in seeds.iter().zip(lines) {
        let golden: Value = match serde_json::from_str(line) {
            Ok(value) => value,
            Err(e) => {
                report.errors.push(format!("seed {seed}: bad JSON: {e}"));
                continue;
            }
        };
        report.cases += 1;
        let mut expect = |what: &str, index: usize, ours: Value, theirs: &Value| {
            report.values += 1;
            if &ours != theirs {
                report.mismatches += 1;
                if report.mismatches <= 10 {
                    eprintln!("MISMATCH rng seed {seed} {what}[{index}]: oracle {theirs} rust {ours}");
                }
            }
        };
        if golden["seed"] != json!(seed) {
            expect("seed", 0, json!(seed), &golden["seed"]);
        }
        let mut rng = DotNetRandom::new(seed);
        for i in 0..values {
            expect("next", i, json!(rng.next()), &golden["next"][i]);
        }
        let mut rng = DotNetRandom::new(seed);
        for i in 0..values {
            let bits = rng.next_double().to_bits();
            expect("next_double_bits", i, json!(bits), &golden["next_double_bits"][i]);
        }
        let mut rng = DotNetRandom::new(seed);
        for i in 0..values {
            let max = MAXES[i % MAXES.len()];
            expect("next_max", i, json!([max, rng.next_max(max)]), &golden["next_max"][i]);
        }
        let mut rng = DotNetRandom::new(seed);
        for i in 0..values {
            let (min, max) = RANGES[i % RANGES.len()];
            let value = rng.next_range(min, max);
            expect("next_range", i, json!([min, max, value]), &golden["next_range"][i]);
        }
        let mut rng = DotNetRandom::new(seed);
        for i in 0..values {
            let ours = match i % 4 {
                0 => json!(["n", 0, rng.next()]),
                1 => json!(["d", 0, rng.next_double().to_bits()]),
                2 => {
                    let max = MAXES[i % MAXES.len()];
                    json!(["m", max, rng.next_max(max)])
                }
                _ => {
                    let index = i % RANGES.len();
                    let (min, max) = RANGES[index];
                    json!(["r", index, rng.next_range(min, max)])
                }
            };
            expect("mixed", i, ours, &golden["mixed"][i]);
        }
        // The call counter the game dump relies on.
        if rng.calls() != values as u64 {
            report.mismatches += 1;
        }
    }
    report.detail = format!("{values} draws per array, 5 arrays per seed");
    report
}

/// Generator specs for the map check; the competition spec gets half of the seeds.
const MAP_SPECS: [&str; 9] = [
    "51|6|0.0|0.5",
    "21|2|0.5|0.5",
    "31|11|1|1",
    "51|11|1|1",
    "21|6|0.1|0.1",
    "45|3|0.5|1.0",
    "31|0|0.3|0.9",
    "65|6|0.2|0.5",
    "51|25|0.99|0.0",
];

fn parse_spec(spec: &str) -> Option<(i32, i32, f64, f64)> {
    let parts: Vec<&str> = spec.split('|').collect();
    Some((
        parts.first()?.parse().ok()?,
        parts.get(1)?.parse().ok()?,
        parts.get(2)?.parse().ok()?,
        parts.get(3)?.parse().ok()?,
    ))
}

fn map_seeds(count: usize, salt: u64) -> Vec<i32> {
    let mut rng = SplitMix::new(0x3a90_0000 ^ salt);
    let mut seeds = Vec::with_capacity(count);
    let mut game_seed = 1;
    while seeds.len() < count {
        let seed = match seeds.len() % 4 {
            // What the engine passes for game seeds 1, 2, 3, ...
            0 | 1 => {
                game_seed += 1;
                DotNetRandom::new(game_seed - 1).next()
            }
            2 => rng.next_u64() as i32,
            _ => -(rng.below(1 << 31) as i32),
        };
        if seed != 0 {
            seeds.push(seed);
        }
    }
    seeds
}

/// `oracle map - <spec>` against [`try_generate_map`] for `seed_count` map seeds in total.
pub fn check_maps(oracle: &Path, seed_count: usize, jobs: usize) -> PrimReport {
    let mut plan: Vec<(&str, usize)> = Vec::new();
    let others = MAP_SPECS.len() - 1;
    let competition = seed_count - seed_count / 2;
    plan.push((MAP_SPECS[0], competition));
    for (k, spec) in MAP_SPECS[1..].iter().enumerate() {
        let share = (seed_count / 2 + others - 1 - k) / others;
        if share > 0 {
            plan.push((spec, share));
        }
    }

    let report = Mutex::new(PrimReport {
        name: "map",
        ..Default::default()
    });
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..jobs.clamp(1, plan.len()) {
            scope.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(spec, count)) = plan.get(k) else {
                    break;
                };
                let seeds = map_seeds(count, k as u64);
                let input: String = seeds.iter().map(|s| format!("{s}\n")).collect();
                let args = vec!["map".to_string(), "-".to_string(), spec.to_string()];
                let output = run_to_end(&oracle.to_path_buf(), &args, &input);
                let mut report = report.lock().unwrap_or_else(|e| e.into_inner());
                let output = match output {
                    Ok(output) => output,
                    Err(e) => {
                        report.errors.push(format!("spec {spec}: {e}"));
                        continue;
                    }
                };
                let lines: Vec<&str> = output.lines().collect();
                if lines.len() != seeds.len() {
                    report.errors.push(format!(
                        "spec {spec}: {} lines for {} seeds",
                        lines.len(),
                        seeds.len()
                    ));
                    continue;
                }
                let Some((size, teleports, smoothness, openness)) = parse_spec(spec) else {
                    report.errors.push(format!("bad spec {spec}"));
                    continue;
                };
                for (&seed, line) in seeds.iter().zip(lines) {
                    let golden: Value = serde_json::from_str(line).unwrap_or(Value::Null);
                    report.cases += 1;
                    let ours = try_generate_map(size, teleports, smoothness, openness, seed);
                    let same = match (&ours, golden["map"].as_str()) {
                        (Ok(ours), Some(theirs)) => {
                            report.values += theirs.len() as u64;
                            ours == theirs && golden["seed"] == json!(seed)
                        }
                        _ => false,
                    };
                    if !same {
                        report.mismatches += 1;
                        if report.mismatches <= 10 {
                            eprintln!("MISMATCH map spec {spec} seed {seed}");
                        }
                    }
                }
            });
        }
    });
    let mut report = report.into_inner().unwrap_or_else(|e| e.into_inner());
    report.detail = format!(
        "{} specs, {} seeds for {}",
        plan.len(),
        competition,
        MAP_SPECS[0]
    );
    report
}

/// A square map for the A* check: a generated one, optionally with walls knocked out so that
/// many equally short paths exist (which is where the tie-breaking matters).
fn astar_map(index: usize, rng: &mut SplitMix) -> Option<String> {
    let specs = ["51|6|0.0|0.5", "21|2|0.5|0.5", "31|11|1|1", "51|11|1|1", "45|3|0.5|1.0"];
    let (size, teleports, smoothness, openness) = parse_spec(specs[index % specs.len()])?;
    let seed = (rng.next_u64() as i32) | 1;
    let map = try_generate_map(size, teleports, smoothness, openness, seed).ok()?;
    let open_share = [0.0, 0.0, 0.15, 0.5, 0.9][(index / specs.len()) % 5];
    Some(
        map.bytes()
            .map(|b| {
                if b == b'1' && rng.chance(open_share) {
                    '0'
                } else {
                    b as char
                }
            })
            .collect(),
    )
}

/// `oracle astar` against [`astar_path`] and against the game's memoised zookeeper step.
pub fn check_astar(oracle: &Path, map_count: usize, query_count: usize, jobs: usize) -> PrimReport {
    let report = Mutex::new(PrimReport {
        name: "astar",
        ..Default::default()
    });
    let stats = Mutex::new((0u64, 0u64, 0u64)); // (with path, null, longest)
    let next = AtomicUsize::new(0);
    let per_map = query_count.div_ceil(map_count.max(1));
    std::thread::scope(|scope| {
        for _ in 0..jobs.clamp(1, map_count.max(1)) {
            scope.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= map_count {
                    break;
                }
                let mut rng = SplitMix::new(0xa57a_0000 + k as u64);
                let Some(map) = astar_map(k, &mut rng) else {
                    continue;
                };
                let rows: Vec<&[u8]> = map.split('\n').map(str::as_bytes).collect();
                let size = rows.len() as i32;
                let walkable =
                    |x: i32, y: i32| cell::is_traversable(rows[y as usize][x as usize] - b'0');
                let open_cells: Vec<(i32, i32)> = (0..size)
                    .flat_map(|y| (0..size).map(move |x| (x, y)))
                    .filter(|&(x, y)| walkable(x, y))
                    .collect();
                let any_cell = |rng: &mut SplitMix| (rng.range(0, size as i64) as i32, rng.range(0, size as i64) as i32);
                let queries: Vec<[i32; 4]> = (0..per_map)
                    .map(|_| {
                        let roll = rng.below(100);
                        let (start, end) = if roll < 70 {
                            (*rng.pick(&open_cells), *rng.pick(&open_cells))
                        } else if roll < 82 {
                            (any_cell(&mut rng), *rng.pick(&open_cells))
                        } else if roll < 90 {
                            (*rng.pick(&open_cells), any_cell(&mut rng))
                        } else if roll < 95 {
                            // Next to each other or identical.
                            let start = *rng.pick(&open_cells);
                            let end = (
                                start.0 + rng.range(-1, 2) as i32,
                                start.1 + rng.range(-1, 2) as i32,
                            );
                            (start, end)
                        } else {
                            let outside = |rng: &mut SplitMix| {
                                (
                                    rng.range(-3, size as i64 + 3) as i32,
                                    rng.range(-3, size as i64 + 3) as i32,
                                )
                            };
                            (outside(&mut rng), outside(&mut rng))
                        };
                        [start.0, start.1, end.0, end.1]
                    })
                    .collect();

                let request = json!({ "map": map, "queries": queries }).to_string();
                let output = run_to_end(&oracle.to_path_buf(), &["astar".to_string()], &request);
                let golden: Value = match output
                    .map_err(|e| e.to_string())
                    .and_then(|o| serde_json::from_str(&o).map_err(|e| e.to_string()))
                {
                    Ok(value) => value,
                    Err(e) => {
                        let mut report = report.lock().unwrap_or_else(|e| e.into_inner());
                        report.errors.push(format!("map {k}: {e}"));
                        continue;
                    }
                };

                // The same map as a game, for the memoised first step the tick uses.
                let mut settings = Settings::competition();
                settings.world_map = format!("string:{map}");
                let game = Game::try_new(&settings, 1).ok();

                let (mut cases, mut mismatches, mut with_path, mut null, mut longest) =
                    (0u64, 0u64, 0u64, 0u64, 0u64);
                for (q, query) in queries.iter().enumerate() {
                    let (start, end) = ((query[0], query[1]), (query[2], query[3]));
                    let ours = astar_path(size, size, &walkable, start, end);
                    let theirs = &golden["results"][q];
                    cases += 1;
                    match &ours {
                        Some(path) => {
                            with_path += 1;
                            longest = longest.max(path.len() as u64);
                        }
                        None => null += 1,
                    }
                    let mut same = json!(ours) == *theirs;
                    if let Some(game) = &game {
                        // Twice: the second call is answered from the memo.
                        let expected = ours.as_ref().map(|path| match path.get(1) {
                            None => dir::IDLE,
                            Some(&(nx, ny)) => match (nx - start.0, ny - start.1) {
                                (0, 0) => dir::IDLE,
                                (0, dy) if dy > 0 => dir::DOWN,
                                (0, _) => dir::UP,
                                (dx, _) if dx > 0 => dir::RIGHT,
                                _ => dir::LEFT,
                            },
                        });
                        for _ in 0..2 {
                            same &= game.shared.zookeeper_step(start, end) == expected;
                        }
                    }
                    if !same {
                        mismatches += 1;
                        if mismatches <= 3 {
                            eprintln!(
                                "MISMATCH astar map {k} query {query:?}: oracle {theirs} rust {}",
                                json!(ours)
                            );
                        }
                    }
                }
                let mut report = report.lock().unwrap_or_else(|e| e.into_inner());
                report.cases += cases;
                report.mismatches += mismatches;
                let mut stats = stats.lock().unwrap_or_else(|e| e.into_inner());
                stats.0 += with_path;
                stats.1 += null;
                stats.2 = stats.2.max(longest);
            });
        }
    });
    let mut report = report.into_inner().unwrap_or_else(|e| e.into_inner());
    let stats = stats.into_inner().unwrap_or_else(|e| e.into_inner());
    report.values = report.cases;
    report.detail = format!(
        "{map_count} maps, {} with a path (longest {} nodes), {} null; full paths and memoised first steps",
        stats.0, stats.2, stats.1
    );
    report
}
