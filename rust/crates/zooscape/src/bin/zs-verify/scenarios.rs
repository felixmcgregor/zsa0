//! Every file under `rust/crates/zooscape/tests/scenarios/` as suite work, so that a scenario
//! added there is run by `zs-verify suite` (and `scripts/verify.sh`) without further wiring:
//!
//! * `*.json` with `"ticks"` (or a repro file's `"script"` object): a scripted game;
//! * `*.json` with `"settings_cases"`: a settings binding corpus, checked by [`crate::settings`];
//! * `suite.json`: the batch plan for overlays of its directory (see [`Manifest`]);
//! * any other `*.json` (also one that is not plain JSON: the oracle reads comments, trailing
//!   commas and byte order marks): a settings overlay, played as a batch of games;
//! * `*.txt`: a `file:` world map, played for three seeds with `--max-ticks 300`;
//! * anything else (generators, runners, notes) is not run, only counted.

use crate::drivers::DRIVER_NAMES;
use crate::lockstep::{CommandSource, GameJob, Script};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Games per overlay that no manifest mentions (scaled like the rest of the suite).
pub const OVERLAY_GAMES: usize = 20;
/// Seeds of the games on a world-map file.
pub const MAP_SEEDS: [i32; 3] = [70_000, 70_001, 70_002];
pub const MAP_MAX_TICKS: i32 = 300;

/// `suite.json`: batches for overlays of the same directory, instead of the default batch.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    batches: Vec<ManifestBatch>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestBatch {
    /// Overlay file name, relative to the directory.
    settings: String,
    driver: String,
    first_seed: i32,
    /// Number of games (scaled).
    games: usize,
    #[serde(default)]
    random_guids: bool,
    #[serde(default)]
    max_ticks: Option<i32>,
}

#[derive(Default)]
pub struct Scenarios {
    /// (label, games), in path order.
    pub batches: Vec<(String, Vec<GameJob>)>,
    /// Settings binding corpora.
    pub corpora: Vec<PathBuf>,
    pub scripts: usize,
    pub overlays: usize,
    pub maps: usize,
    /// Files that are not run (generators, runners).
    pub not_run: Vec<PathBuf>,
}

impl Scenarios {
    pub fn summary(&self) -> String {
        format!(
            "scenarios: {} scripts, {} overlays, {} world files, {} binding corpora, {} batches, {} games; not run: {}",
            self.scripts,
            self.overlays,
            self.maps,
            self.corpora.len(),
            self.batches.len(),
            self.batches.iter().map(|(_, games)| games.len()).sum::<usize>(),
            if self.not_run.is_empty() {
                "-".to_string()
            } else {
                self.not_run
                    .iter()
                    .map(|p| p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default())
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        )
    }
}

fn files_by_directory(root: &Path) -> Result<Vec<(PathBuf, Vec<PathBuf>)>, String> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(directory) = stack.pop() {
        let mut files = Vec::new();
        let mut subdirectories = Vec::new();
        let entries = std::fs::read_dir(&directory)
            .map_err(|e| format!("cannot list {}: {e}", directory.display()))?;
        for entry in entries {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.is_dir() {
                subdirectories.push(path);
            } else {
                files.push(path);
            }
        }
        files.sort();
        subdirectories.sort();
        out.push((directory, files));
        stack.extend(subdirectories.into_iter().rev());
    }
    out.sort();
    Ok(out)
}

/// FNV-1a of a relative path: a stable seed base for an overlay's default batch.
fn seed_base(relative: &str) -> i32 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in relative.bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    100_000 + (hash % 10_000) as i32 * 100
}

fn job(label: &str, seed: i32, driver: &str) -> GameJob {
    GameJob {
        label: label.to_string(),
        seed,
        source: CommandSource::Driver(driver.to_string()),
        settings_file: None,
        map: None,
        max_ticks: None,
        random_guids: false,
        search_cap: None,
        replay_dir: None,
        trace_dir: None,
        trace_state_every: 0,
    }
}

/// The suite work for everything under `root`; `n` scales game counts.
pub fn collect(root: &Path, n: &dyn Fn(usize) -> usize) -> Result<Scenarios, String> {
    let mut plan = Scenarios::default();
    for (directory, files) in files_by_directory(root)? {
        let relative_dir = directory
            .strip_prefix(root)
            .unwrap_or(&directory)
            .to_string_lossy()
            .replace('\\', "/");
        let label_dir = if relative_dir.is_empty() {
            "scenarios".to_string()
        } else {
            format!("scenarios/{relative_dir}")
        };
        let manifest_path = directory.join("suite.json");
        let manifest: Option<Manifest> = if manifest_path.exists() {
            let text = std::fs::read_to_string(&manifest_path)
                .map_err(|e| format!("cannot read {}: {e}", manifest_path.display()))?;
            Some(
                serde_json::from_str(&text)
                    .map_err(|e| format!("{}: {e}", manifest_path.display()))?,
            )
        } else {
            None
        };
        let planned: BTreeSet<&str> = manifest
            .iter()
            .flat_map(|m| m.batches.iter().map(|b| b.settings.as_str()))
            .collect();

        let mut scripts = Vec::new();
        for path in &files {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            let stem = path
                .file_stem()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            match extension {
                "json" if name == "suite.json" => {}
                "json" => {
                    let parsed: Option<Value> = std::fs::read_to_string(path)
                        .ok()
                        .and_then(|text| serde_json::from_str(&text).ok());
                    let is_object = |v: &Value, key: &str| v.get(key).is_some_and(Value::is_object);
                    match &parsed {
                        Some(v) if v.get("settings_cases").is_some() => {
                            plan.corpora.push(path.clone())
                        }
                        Some(v) if v.get("ticks").is_some() || is_object(v, "script") => {
                            let script = Script::load(path)?;
                            plan.scripts += 1;
                            scripts.push(GameJob {
                                seed: script.seed,
                                source: CommandSource::Script(Arc::new(script)),
                                ..job(&format!("{label_dir}/{stem}"), 0, "mixed")
                            });
                        }
                        _ => {
                            plan.overlays += 1;
                            if planned.contains(name.as_str()) {
                                continue;
                            }
                            let label = format!("{label_dir}/{stem}");
                            let base = seed_base(&format!("{relative_dir}/{name}"));
                            let games = (0..n(OVERLAY_GAMES))
                                .map(|k| {
                                    let driver = match k % 9 {
                                        0 => "mixed",
                                        d => DRIVER_NAMES[d - 1].0,
                                    };
                                    GameJob {
                                        settings_file: Some(path.clone()),
                                        random_guids: k % 4 == 3,
                                        ..job(&label, base + k as i32, driver)
                                    }
                                })
                                .collect();
                            plan.batches.push((label, games));
                        }
                    }
                }
                "txt" => {
                    plan.maps += 1;
                    let label = format!("{label_dir}/{stem}");
                    let games = MAP_SEEDS
                        .iter()
                        .map(|&seed| GameJob {
                            map: Some(format!("file:{}", path.display())),
                            max_ticks: Some(MAP_MAX_TICKS),
                            ..job(&label, seed, "mixed")
                        })
                        .collect();
                    plan.batches.push((label, games));
                }
                _ => plan.not_run.push(path.clone()),
            }
        }
        if let Some(manifest) = &manifest {
            for batch in &manifest.batches {
                let path = directory.join(&batch.settings);
                if !path.exists() {
                    return Err(format!(
                        "{}: no overlay {}",
                        manifest_path.display(),
                        batch.settings
                    ));
                }
                if batch.driver != "mixed" && !DRIVER_NAMES.iter().any(|(d, _)| *d == batch.driver)
                {
                    return Err(format!(
                        "{}: unknown driver {}",
                        manifest_path.display(),
                        batch.driver
                    ));
                }
                let stem = Path::new(&batch.settings)
                    .file_stem()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                let label = format!("{label_dir}/{stem}+{}", batch.driver);
                let games = (0..n(batch.games))
                    .map(|k| GameJob {
                        settings_file: Some(path.clone()),
                        random_guids: batch.random_guids,
                        max_ticks: batch.max_ticks,
                        ..job(&label, batch.first_seed + k as i32, &batch.driver)
                    })
                    .collect();
                plan.batches.push((label, games));
            }
        }
        if !scripts.is_empty() {
            plan.batches.push((format!("{label_dir}/scripts"), scripts));
        }
    }
    Ok(plan)
}
