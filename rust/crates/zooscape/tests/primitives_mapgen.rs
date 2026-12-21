//! `mapgen::generate_map` against maps produced by the real `Zooscape.MapGenerator.Map`.
//!
//! * `tests/golden/maps.jsonl`: `{"seed", "spec", "map"}` — compared byte for byte.
//! * `tests/golden/map_hashes.jsonl`: `{"seed", "spec", "len", "fnv1a64"}` — many more seeds,
//!   compared by length and 64-bit FNV-1a hash of the map text to keep the checkout small.
//!
//! `spec` is `size|teleports|smoothness|openness` as in `GameSettings.WorldMap`
//! (`generate:51|6|0.0|0.5` is the competition setting).
//!
//! Large dev-time set (every map as full text):
//!
//! ```sh
//! ZOOSCAPE_GOLDEN_FULL=<dir written by "GoldenGen <dir> full"> \
//!     cargo test --release -p zooscape --test primitives_mapgen -- --ignored --nocapture
//! ```

use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use zooscape::engine::mapgen::generate_map;

const COMPETITION_SPEC: &str = "51|6|0.0|0.5";

fn checked_in_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

fn full_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("ZOOSCAPE_GOLDEN_FULL")
            .expect("set ZOOSCAPE_GOLDEN_FULL to the directory written by `GoldenGen <dir> full`"),
    )
}

fn generate(spec: &str, seed: i32) -> String {
    let parts: Vec<&str> = spec.split('|').collect();
    assert_eq!(parts.len(), 4, "spec {spec}");
    generate_map(
        parts[0].parse().unwrap(),
        parts[1].parse().unwrap(),
        parts[2].parse().unwrap(),
        parts[3].parse().unwrap(),
        seed,
    )
}

fn fnv1a64(text: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[derive(Default)]
struct Summary {
    maps: usize,
    per_spec: BTreeMap<String, usize>,
    mismatches: Vec<String>,
}

impl Summary {
    fn record(&mut self, spec: &str, seed: i32, ok: bool) {
        self.maps += 1;
        *self.per_spec.entry(spec.to_string()).or_default() += 1;
        if !ok && self.mismatches.len() < 20 {
            self.mismatches.push(format!("spec {spec} seed {seed}"));
        }
    }

    fn print(&self, path: &Path) {
        println!(
            "{}: {} maps, {} specs, {} mismatches",
            path.display(),
            self.maps,
            self.per_spec.len(),
            self.mismatches.len()
        );
        for (spec, n) in &self.per_spec {
            println!("    {spec:>16}  {n} seeds");
        }
    }
}

fn lines(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_str(l).expect("valid JSON line"))
        .collect()
}

fn check_full_text(path: &Path) -> Summary {
    let mut s = Summary::default();
    for rec in lines(path) {
        let seed = rec["seed"].as_i64().unwrap() as i32;
        let spec = rec["spec"].as_str().unwrap();
        let expected = rec["map"].as_str().unwrap();
        let actual = generate(spec, seed);
        if actual != expected && s.mismatches.is_empty() {
            println!(
                "first mismatch: spec {spec} seed {seed}\n--- C#\n{expected}\n--- Rust\n{actual}"
            );
        }
        s.record(spec, seed, actual == expected);
    }
    s.print(path);
    s
}

fn check_hashes(path: &Path) -> Summary {
    let mut s = Summary::default();
    for rec in lines(path) {
        let seed = rec["seed"].as_i64().unwrap() as i32;
        let spec = rec["spec"].as_str().unwrap();
        let len = rec["len"].as_u64().unwrap() as usize;
        let hash = u64::from_str_radix(rec["fnv1a64"].as_str().unwrap(), 16).unwrap();
        let actual = generate(spec, seed);
        s.record(spec, seed, actual.len() == len && fnv1a64(&actual) == hash);
    }
    s.print(path);
    s
}

#[test]
fn maps_match_csharp_byte_for_byte() {
    let s = check_full_text(&checked_in_dir().join("maps.jsonl"));
    assert!(s.mismatches.is_empty(), "{:#?}", s.mismatches);
    assert!(s.per_spec[COMPETITION_SPEC] >= 20 && s.per_spec.len() >= 15);
}

#[test]
fn maps_match_csharp_hashes() {
    let s = check_hashes(&checked_in_dir().join("map_hashes.jsonl"));
    assert!(s.mismatches.is_empty(), "{:#?}", s.mismatches);
    assert!(s.maps >= 1000 && s.per_spec[COMPETITION_SPEC] >= 400);
}

#[test]
#[ignore = "needs the large golden set: ZOOSCAPE_GOLDEN_FULL=<dir>"]
fn maps_match_csharp_full() {
    let text = check_full_text(&full_dir().join("maps.jsonl"));
    assert!(text.mismatches.is_empty(), "{:#?}", text.mismatches);
    let hashed = check_hashes(&full_dir().join("map_hashes.jsonl"));
    assert!(hashed.mismatches.is_empty(), "{:#?}", hashed.mismatches);
    assert!(text.maps >= 1000 && text.per_spec[COMPETITION_SPEC] >= 400);
}
