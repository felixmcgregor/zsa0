//! `zs-verify`: differential tests of the Rust engine port (`zooscape::engine`) against the real
//! C# engine driven by the oracle (`dotnet/Oracle`, `docs/ORACLE_PROTOCOL.md`), plus a benchmark.
//!
//! ```text
//! zs-verify rng   --seeds N [--values V]
//! zs-verify map   --seeds N [--jobs J]
//! zs-verify astar --maps M --queries Q [--jobs J]
//! zs-verify game  --seeds A..B [--driver NAME] [--settings FILE] [--map WORLDMAP]
//!                 [--max-ticks N] [--jobs J] [--script FILE]... [--search-cap N]
//!                 [--random-guids] [--record DIR] [--trace DIR [--trace-states K]] [--label L]
//! zs-verify suite [--scale X] [--jobs J] [--skip-prims] [--skip-scenarios]
//! zs-verify scenarios [--scale X] [--jobs J] [--only TEXT]
//! zs-verify settings [--corpus FILE]... [--jobs J]
//! zs-verify bench [--seed S] [--games G]
//! ```
//!
//! `scenarios` runs everything under `rust/crates/zooscape/tests/scenarios/` (see
//! `scenarios.rs`), `settings` the settings binding corpora there; `suite` includes both.
//!
//! Global option (any subcommand): `--oracle PATH` (default `$ZS_ORACLE` or
//! `<repo>/dotnet/out/oracle/Oracle.dll`). Exit code 0 only if every comparison matched.

mod batch;
mod bench;
mod binding;
mod drivers;
mod lockstep;
mod oracle;
mod prims;
mod scenarios;
mod util;

use batch::{run_batch, BatchSummary};
use lockstep::{CommandSource, GameJob, Script};
use prims::PrimReport;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;
use util::{parse_seeds, repo_root};

const USAGE: &str = "usage:
  zs-verify rng   --seeds N [--values V]
  zs-verify map   --seeds N [--jobs J]
  zs-verify astar --maps M --queries Q [--jobs J]
  zs-verify game  --seeds A..B [--driver NAME] [--settings FILE] [--map WORLDMAP] [--max-ticks N]
                  [--jobs J] [--script FILE]... [--search-cap N] [--random-guids]
                  [--record DIR] [--trace DIR [--trace-states K]] [--label L]
  zs-verify suite [--scale X] [--jobs J] [--skip-prims] [--skip-scenarios]
  zs-verify scenarios [--scale X] [--jobs J] [--only TEXT]
  zs-verify settings [--corpus FILE]... [--jobs J]
  zs-verify bench [--seed S] [--games G]
global: --oracle PATH
drivers: mixed (default: a random kind per animal), random, greedy, hunter, idle, spam,
         useitem, poweruphunter, camper, or one per animal separated by commas";

/// Minimal option parser: `--name value` pairs and bare `--flag`s.
struct Args {
    items: Vec<String>,
}

impl Args {
    fn value(&mut self, name: &str) -> Result<Option<String>, String> {
        match self.items.iter().position(|a| a == name) {
            None => Ok(None),
            Some(k) if k + 1 < self.items.len() => {
                let value = self.items.remove(k + 1);
                self.items.remove(k);
                Ok(Some(value))
            }
            Some(_) => Err(format!("option {name} needs a value")),
        }
    }

    fn values(&mut self, name: &str) -> Result<Vec<String>, String> {
        let mut all = Vec::new();
        while let Some(value) = self.value(name)? {
            all.push(value);
        }
        Ok(all)
    }

    fn parsed<T: std::str::FromStr>(&mut self, name: &str) -> Result<Option<T>, String> {
        match self.value(name)? {
            None => Ok(None),
            Some(text) => text
                .parse()
                .map(Some)
                .map_err(|_| format!("option {name}: cannot parse '{text}'")),
        }
    }

    fn flag(&mut self, name: &str) -> bool {
        match self.items.iter().position(|a| a == name) {
            Some(k) => {
                self.items.remove(k);
                true
            }
            None => false,
        }
    }

    fn finish(self) -> Result<(), String> {
        if self.items.is_empty() {
            Ok(())
        } else {
            Err(format!("unexpected arguments: {}", self.items.join(" ")))
        }
    }
}

fn default_jobs() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
}

fn main() -> ExitCode {
    let mut items: Vec<String> = std::env::args().skip(1).collect();
    if items.is_empty() || items[0] == "-h" || items[0] == "--help" {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let command = items.remove(0);
    let mut args = Args { items };
    match run(&command, &mut args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(message) => {
            eprintln!("zs-verify: {message}\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn run(command: &str, args: &mut Args) -> Result<bool, String> {
    let oracle = args
        .value("--oracle")?
        .map(PathBuf::from)
        .unwrap_or_else(oracle::default_oracle_path);
    let needs_oracle = command != "bench";
    if needs_oracle && !oracle.exists() {
        return Err(format!(
            "{} not found: build the oracle with dotnet/Oracle/build.sh (or pass --oracle)",
            oracle.display()
        ));
    }
    let taken = std::mem::take(&mut args.items);
    let mut args = Args { items: taken };
    match command {
        "rng" => {
            let seeds = args.parsed("--seeds")?.unwrap_or(2000);
            let values = args.parsed("--values")?.unwrap_or(250);
            args.finish()?;
            let report = prims::check_rng(&oracle, seeds, values);
            println!("{}", prim_line(&report));
            Ok(report.ok())
        }
        "map" => {
            let seeds = args.parsed("--seeds")?.unwrap_or(1000);
            let jobs = args.parsed("--jobs")?.unwrap_or_else(default_jobs);
            args.finish()?;
            let report = prims::check_maps(&oracle, seeds, jobs);
            println!("{}", prim_line(&report));
            Ok(report.ok())
        }
        "astar" => {
            let maps = args.parsed("--maps")?.unwrap_or(100);
            let queries = args.parsed("--queries")?.unwrap_or(100_000);
            let jobs = args.parsed("--jobs")?.unwrap_or_else(default_jobs);
            args.finish()?;
            let report = prims::check_astar(&oracle, maps, queries, jobs);
            println!("{}", prim_line(&report));
            Ok(report.ok())
        }
        "game" => game_command(&oracle, args),
        "suite" => suite_command(&oracle, args),
        "scenarios" => scenarios_command(&oracle, args),
        "settings" => {
            let corpora = args.values("--corpus")?;
            let jobs = args.parsed("--jobs")?.unwrap_or_else(default_jobs);
            args.finish()?;
            let corpora: Vec<PathBuf> = if corpora.is_empty() {
                scenarios::collect(&scenarios_root(), &|n| n)?.corpora
            } else {
                corpora.iter().map(|p| absolute(p)).collect::<Result<_, _>>()?
            };
            if corpora.is_empty() {
                return Err("settings: no binding corpus found".into());
            }
            let mut ok = true;
            for corpus in &corpora {
                let report = binding::check(&oracle, corpus, jobs);
                println!("{}", report.line());
                ok &= report.ok();
            }
            Ok(ok)
        }
        "bench" => {
            let seed = args.parsed("--seed")?.unwrap_or(4242);
            let games = args.parsed("--games")?.unwrap_or(5);
            args.finish()?;
            bench::run(seed, games);
            Ok(true)
        }
        other => Err(format!("unknown subcommand '{other}'")),
    }
}

fn prim_line(report: &PrimReport) -> String {
    let mut line = format!(
        "{:<5} {:<6} cases {:>7}  values {:>10}  mismatches {}  errors {}  ({})",
        if report.ok() { "PASS" } else { "FAIL" },
        report.name,
        report.cases,
        report.values,
        report.mismatches,
        report.errors.len(),
        report.detail
    );
    for error in report.errors.iter().take(5) {
        line.push_str(&format!("\n      error: {error}"));
    }
    line
}

fn absolute(path: &str) -> Result<PathBuf, String> {
    std::fs::canonicalize(path).map_err(|e| format!("{path}: {e}"))
}

fn game_command(oracle: &Path, mut args: Args) -> Result<bool, String> {
    let seeds = args.value("--seeds")?;
    let driver = args.value("--driver")?.unwrap_or_else(|| "mixed".into());
    let settings_file = args.value("--settings")?.map(|p| absolute(&p)).transpose()?;
    let map = args.value("--map")?;
    let max_ticks = args.parsed::<i32>("--max-ticks")?;
    let jobs = args.parsed("--jobs")?.unwrap_or_else(default_jobs);
    let scripts = args.values("--script")?;
    let search_cap = args.parsed::<u32>("--search-cap")?;
    if search_cap == Some(0) {
        return Err("--search-cap must be at least 1".into());
    }
    let random_guids = args.flag("--random-guids");
    let record = args.value("--record")?.map(PathBuf::from);
    let trace = args.value("--trace")?.map(PathBuf::from);
    let trace_states = args.parsed("--trace-states")?.unwrap_or(0);
    let label = args.value("--label")?;
    args.finish()?;

    let base = GameJob {
        label: String::new(),
        seed: 0,
        source: CommandSource::Driver(driver.clone()),
        settings_file: settings_file.clone(),
        map: map.clone(),
        max_ticks,
        random_guids,
        search_cap,
        replay_dir: record,
        trace_dir: trace,
        trace_state_every: trace_states,
    };
    let mut games = Vec::new();
    for path in &scripts {
        let script = Arc::new(Script::load(Path::new(path))?);
        let name = Path::new(path)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "script".into());
        games.push(GameJob {
            label: label.clone().unwrap_or_else(|| format!("script-{name}")),
            seed: script.seed,
            source: CommandSource::Script(script),
            ..base.clone()
        });
    }
    if let Some(seeds) = seeds {
        let label = label.clone().unwrap_or_else(|| {
            let mut label = driver.clone();
            if let Some(path) = &settings_file {
                let stem = path.file_stem().map(|s| s.to_string_lossy().to_string());
                label = format!("{}+{label}", stem.unwrap_or_default());
            }
            label
        });
        for seed in parse_seeds(&seeds)? {
            games.push(GameJob {
                label: label.clone(),
                seed,
                ..base.clone()
            });
        }
    }
    if games.is_empty() {
        return Err("game: give --seeds and/or --script".into());
    }
    let summary = run_batch(oracle, label.as_deref().unwrap_or("game"), &games, jobs);
    print_summary(std::slice::from_ref(&summary), &summary);
    Ok(summary.ok())
}

fn print_summary(batches: &[BatchSummary], total: &BatchSummary) {
    println!();
    for batch in batches {
        println!("{}", batch.line());
    }
    print!("{}", total.coverage());
    let mut problems: Vec<&String> = total.mismatches.iter().chain(&total.errors).collect();
    problems.truncate(20);
    for problem in problems {
        println!("  {problem}");
    }
}

fn scenarios_root() -> PathBuf {
    repo_root().join("rust/crates/zooscape/tests/scenarios")
}

/// Runs the binding corpora and the game batches of `plan`; returns the corpus report lines,
/// the batch summaries and whether everything passed.
fn run_scenarios(
    oracle: &Path,
    plan: &scenarios::Scenarios,
    jobs: usize,
) -> (Vec<String>, Vec<BatchSummary>, bool) {
    let mut ok = true;
    let mut lines = Vec::new();
    for corpus in &plan.corpora {
        let report = binding::check(oracle, corpus, jobs);
        eprintln!("{}", report.line());
        ok &= report.ok();
        lines.push(report.line());
    }
    let mut batches = Vec::new();
    for (label, games) in &plan.batches {
        let summary = run_batch(oracle, label, games, jobs);
        eprintln!("{}", summary.line());
        ok &= summary.ok();
        batches.push(summary);
    }
    (lines, batches, ok)
}

/// Everything under `tests/scenarios` (`--only TEXT`: batches whose label contains TEXT).
fn scenarios_command(oracle: &Path, mut args: Args) -> Result<bool, String> {
    let scale: f64 = args.parsed("--scale")?.unwrap_or(1.0);
    let jobs = args.parsed("--jobs")?.unwrap_or_else(default_jobs);
    let only = args.value("--only")?;
    args.finish()?;
    let n = |count: usize| ((count as f64 * scale).ceil() as usize).max(1);
    let started = Instant::now();
    let mut plan = scenarios::collect(&scenarios_root(), &n)?;
    if let Some(only) = &only {
        plan.batches.retain(|(label, _)| label.contains(only.as_str()));
        plan.corpora.retain(|path| path.to_string_lossy().contains(only.as_str()));
    }
    eprintln!("{}", plan.summary());
    let (lines, batches, ok) = run_scenarios(oracle, &plan, jobs);
    let mut total = BatchSummary::new("total");
    for batch in &batches {
        total.merge(batch);
    }
    total.wall = started.elapsed();
    println!();
    println!("==== zs-verify scenarios (scale {scale}, {jobs} jobs) ====");
    println!("{}", plan.summary());
    for line in &lines {
        println!("{line}");
    }
    print_summary(&batches, &total);
    println!(
        "{} games, {} ticks compared, {} mismatches, {} errors, {:.0}s",
        total.games,
        total.ticks,
        total.mismatches.len(),
        total.errors.len(),
        started.elapsed().as_secs_f64()
    );
    let ok = ok && total.ok();
    println!("{}", if ok { "SCENARIOS PASSED" } else { "SCENARIOS FAILED" });
    Ok(ok)
}

/// The standard suite (what `scripts/verify.sh` runs). `scale` multiplies all sizes.
fn suite_command(oracle: &Path, mut args: Args) -> Result<bool, String> {
    let scale: f64 = args.parsed("--scale")?.unwrap_or(1.0);
    let jobs = args.parsed("--jobs")?.unwrap_or_else(default_jobs);
    let skip_prims = args.flag("--skip-prims");
    let skip_scenarios = args.flag("--skip-scenarios");
    args.finish()?;
    let n = |count: usize| ((count as f64 * scale).ceil() as usize).max(1);
    let started = Instant::now();

    let mut lines = Vec::new();
    let mut all_ok = true;
    if !skip_prims {
        for report in [
            prims::check_rng(oracle, n(2000), 250),
            prims::check_maps(oracle, n(1000), jobs),
            prims::check_astar(oracle, n(100), n(100_000), jobs),
        ] {
            all_ok &= report.ok();
            let line = prim_line(&report);
            eprintln!("{line}");
            lines.push(line);
        }
    }

    let settings_dir = repo_root().join("rust/crates/zooscape/tests/settings");
    let overlay = |name: &str| -> Result<PathBuf, String> {
        let path = settings_dir.join(format!("{name}.json"));
        if path.exists() {
            Ok(path)
        } else {
            Err(format!("missing settings overlay {}", path.display()))
        }
    };
    let job = |label: &str, seed: i32, driver: &str| GameJob {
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
    };

    // (label, jobs). Seeds differ between batches so every game is a new map.
    let mut plan: Vec<(String, Vec<GameJob>)> = Vec::new();
    plan.push((
        "competition/mixed".into(),
        (0..n(300)).map(|k| job("competition/mixed", 1 + k as i32, "mixed")).collect(),
    ));
    for (d, name) in drivers::DRIVER_NAMES.iter().map(|(name, _)| *name).enumerate() {
        let label = format!("competition/{name}");
        plan.push((
            label.clone(),
            (0..n(50))
                .map(|k| job(&label, 10_000 + 1000 * d as i32 + k as i32, name))
                .collect(),
        ));
    }
    plan.push((
        "competition/random-guids".into(),
        (0..n(30))
            .map(|k| GameJob {
                random_guids: true,
                ..job("competition/random-guids", 20_000 + k as i32, "mixed")
            })
            .collect(),
    ));
    plan.push((
        "competition/search-cap".into(),
        (0..n(30))
            .map(|k| GameJob {
                search_cap: Some(25),
                ..job("competition/search-cap", 21_000 + k as i32, "mixed")
            })
            .collect(),
    ));
    for (o, name) in [
        "fast_spawns",
        "small21_fast",
        "small31_fast",
        "tiny_eat_all",
        "scoring",
        "equal_weights",
        "variant",
        "overflow",
    ]
    .iter()
    .enumerate()
    {
        let path = overlay(name)?;
        let label = format!("overlay/{name}");
        plan.push((
            label.clone(),
            (0..n(100))
                .map(|k| GameJob {
                    settings_file: Some(path.clone()),
                    random_guids: k % 4 == 3,
                    ..job(&label, 30_000 + 1000 * o as i32 + k as i32, "mixed")
                })
                .collect(),
        ));
    }

    let mut batches = Vec::new();
    let mut total = BatchSummary::new("total");
    for (label, games) in &plan {
        let summary = run_batch(oracle, label, games, jobs);
        eprintln!("{}", summary.line());
        total.merge(&summary);
        batches.push(summary);
    }
    // Every file under tests/scenarios: binding corpora, scripts, overlays, world files.
    if !skip_scenarios {
        let scenario_plan = scenarios::collect(&scenarios_root(), &n)?;
        eprintln!("{}", scenario_plan.summary());
        lines.push(scenario_plan.summary());
        let (corpus_lines, scenario_batches, scenarios_ok) =
            run_scenarios(oracle, &scenario_plan, jobs);
        all_ok &= scenarios_ok;
        lines.extend(corpus_lines);
        for summary in scenario_batches {
            total.merge(&summary);
            batches.push(summary);
        }
    }
    total.wall = started.elapsed();
    all_ok &= total.ok();

    println!();
    println!("==== zs-verify suite (scale {scale}, {jobs} jobs) ====");
    for line in &lines {
        println!("{line}");
    }
    print_summary(&batches, &total);
    println!(
        "{} games, {} ticks compared, {} mismatches, {} errors, {:.0}s",
        total.games,
        total.ticks,
        total.mismatches.len(),
        total.errors.len(),
        started.elapsed().as_secs_f64()
    );
    println!("{}", if all_ok { "SUITE PASSED" } else { "SUITE FAILED" });
    Ok(all_ok)
}
