//! `DotNetRandom` against golden vectors produced by the real .NET 8 `System.Random(seed)`.
//!
//! `tests/golden/rng.jsonl` is a small checked-in set; the same check runs over the large
//! dev-time set with
//!
//! ```sh
//! ZOOSCAPE_GOLDEN_FULL=<dir written by "GoldenGen <dir> full"> \
//!     cargo test --release -p zooscape --test primitives_rng -- --ignored --nocapture
//! ```
//!
//! (see `tests/golden/generator/Program.cs` for the generator).

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use zooscape::engine::dotnet_random::DotNetRandom;

fn checked_in_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

fn full_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("ZOOSCAPE_GOLDEN_FULL")
            .expect("set ZOOSCAPE_GOLDEN_FULL to the directory written by `GoldenGen <dir> full`"),
    )
}

#[derive(Default)]
struct Summary {
    records: usize,
    distinct_seeds: usize,
    values: usize,
    longest_run: usize,
    large_range_draws: usize,
    mismatches: Vec<String>,
}

impl Summary {
    fn check(&mut self, seed: i32, what: &str, index: usize, expected: i128, actual: i128) {
        self.values += 1;
        if expected != actual && self.mismatches.len() < 20 {
            self.mismatches.push(format!(
                "seed {seed} {what}[{index}]: C# {expected}, Rust {actual}"
            ));
        }
    }
}

fn int(v: &Value) -> i128 {
    v.as_i64()
        .map(i128::from)
        .or_else(|| v.as_u64().map(i128::from))
        .expect("integer")
}

fn check_file(path: &Path) -> Summary {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut s = Summary::default();
    let mut seeds = std::collections::HashSet::new();

    for line in text.lines().filter(|l| !l.is_empty()) {
        let rec: Value = serde_json::from_str(line).expect("valid JSON line");
        let seed = int(&rec["seed"]) as i32;
        s.records += 1;
        seeds.insert(seed);

        // Each array was produced by a fresh `new Random(seed)`.
        let next = rec["next"].as_array().unwrap();
        s.longest_run = s.longest_run.max(next.len());
        let mut rng = DotNetRandom::new(seed);
        for (i, v) in next.iter().enumerate() {
            s.check(seed, "Next()", i, int(v), rng.next() as i128);
        }
        assert_eq!(rng.calls(), next.len() as u64);

        // Doubles are compared by bit pattern.
        let mut rng = DotNetRandom::new(seed);
        for (i, v) in rec["double_bits"].as_array().unwrap().iter().enumerate() {
            s.check(
                seed,
                "NextDouble()",
                i,
                int(v),
                rng.next_double().to_bits() as i128,
            );
        }

        let mut rng = DotNetRandom::new(seed);
        for (i, v) in rec["next_max"].as_array().unwrap().iter().enumerate() {
            let max = int(&v[0]) as i32;
            s.check(seed, "Next(max)", i, int(&v[1]), rng.next_max(max) as i128);
        }

        let mut rng = DotNetRandom::new(seed);
        for (i, v) in rec["next_range"].as_array().unwrap().iter().enumerate() {
            let (min, max) = (int(&v[0]) as i32, int(&v[1]) as i32);
            if max as i64 - min as i64 > i32::MAX as i64 {
                s.large_range_draws += 1;
            }
            s.check(
                seed,
                "Next(min,max)",
                i,
                int(&v[2]),
                rng.next_range(min, max) as i128,
            );
        }

        // All four methods interleaved on one instance.
        let mut rng = DotNetRandom::new(seed);
        let mixed = rec["mixed"].as_array().unwrap();
        for (i, v) in mixed.iter().enumerate() {
            let (a, b) = (int(&v[1]) as i32, int(&v[2]) as i32);
            let actual = match int(&v[0]) {
                0 => rng.next() as i128,
                1 => rng.next_double().to_bits() as i128,
                2 => rng.next_max(a) as i128,
                3 => {
                    if b as i64 - a as i64 > i32::MAX as i64 {
                        s.large_range_draws += 1;
                    }
                    rng.next_range(a, b) as i128
                }
                kind => panic!("unknown kind {kind}"),
            };
            s.check(seed, "mixed", i, int(&v[3]), actual);
        }
        assert_eq!(rng.calls(), mixed.len() as u64);
    }

    s.distinct_seeds = seeds.len();
    println!(
        "{}: {} records, {} distinct seeds, {} values (longest single run {}, {} large-range draws), {} mismatches",
        path.display(),
        s.records,
        s.distinct_seeds,
        s.values,
        s.longest_run,
        s.large_range_draws,
        s.mismatches.len()
    );
    s
}

#[test]
fn rng_matches_dotnet_golden() {
    let s = check_file(&checked_in_dir().join("rng.jsonl"));
    assert!(s.mismatches.is_empty(), "{:#?}", s.mismatches);
    assert!(s.distinct_seeds >= 30 && s.longest_run >= 1000 && s.large_range_draws > 0);
}

/// The edge seeds the constructor special-cases must be part of the checked-in set.
#[test]
fn rng_golden_covers_edge_seeds() {
    let text = fs::read_to_string(checked_in_dir().join("rng.jsonl")).unwrap();
    let seeds: Vec<i64> = text
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| {
            serde_json::from_str::<Value>(l).unwrap()["seed"]
                .as_i64()
                .unwrap()
        })
        .collect();
    for seed in [0i64, 1, -1, 2, 42, 2147483647, -2147483648, -2147483647] {
        assert!(seeds.contains(&seed), "seed {seed} missing from rng.jsonl");
    }
}

#[test]
#[ignore = "needs the large golden set: ZOOSCAPE_GOLDEN_FULL=<dir>"]
fn rng_matches_dotnet_golden_full() {
    let s = check_file(&full_dir().join("rng.jsonl"));
    assert!(s.mismatches.is_empty(), "{:#?}", s.mismatches);
    assert!(s.distinct_seeds >= 2000 && s.longest_run >= 1000);
}
