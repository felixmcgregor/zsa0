//! `zs-tracker-eval`: measures the hidden-state tracker on the exact simulator.
//!
//! ```text
//! zs-tracker-eval [--games N] [--seed S] [--threads T] [--settings competition|fast]
//!                 [--overlay '<json>'] [--max-ticks M] [--late P] [--tracker-p-late P] [--gap P]
//!                 [--pred-every K] [--warmup W] [--examples E] [--late-start T]
//!                 [--out report.json]
//! ```
//!
//! `fast` = competition settings with power-ups every 5-15 ticks (`DistanceFromOtherPowerUps`
//! 6) and up to 6 zookeepers every 40-80 ticks. Prints a summary to stderr and the JSON report
//! to stdout (or `--out`).

use serde_json::json;
use zooscape::engine::settings::Settings;
use zstracker::eval::{run, summary, EvalConfig};

fn fast_overlay() -> serde_json::Value {
    json!({
        "PowerUps": {"SpawnInterval": {"Mean": 10, "StdDev": 3, "Min": 5, "Max": 15},
                     "DistanceFromOtherPowerUps": 6},
        "Zookeepers": {"SpawnInterval": {"Mean": 60, "StdDev": 10, "Min": 40, "Max": 80}, "Max": 6}
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut settings = Settings::competition();
    let mut cfg = EvalConfig::new(settings.clone());
    let mut out: Option<String> = None;
    let mut overlays: Vec<serde_json::Value> = Vec::new();
    let mut max_ticks: Option<i32> = None;
    let mut k = 0;
    let value = |k: usize| -> String {
        args.get(k + 1).cloned().unwrap_or_else(|| {
            eprintln!("missing value for {}", args[k]);
            std::process::exit(2)
        })
    };
    let num = |s: String| -> f64 {
        s.parse().unwrap_or_else(|_| {
            eprintln!("not a number: {s}");
            std::process::exit(2)
        })
    };
    while k < args.len() {
        match args[k].as_str() {
            "--games" => cfg.games = num(value(k)) as usize,
            "--seed" => cfg.seed = num(value(k)) as u64,
            "--threads" => cfg.threads = (num(value(k)) as usize).clamp(1, 64),
            "--settings" => match value(k).as_str() {
                "competition" => {}
                "fast" => overlays.push(fast_overlay()),
                other => {
                    eprintln!("unknown settings '{other}' (competition|fast)");
                    std::process::exit(2)
                }
            },
            "--overlay" => overlays.push(serde_json::from_str(&value(k)).unwrap_or_else(|e| {
                eprintln!("bad overlay: {e}");
                std::process::exit(2)
            })),
            "--max-ticks" => max_ticks = Some(num(value(k)) as i32),
            "--late" => cfg.late_prob = num(value(k)),
            "--tracker-p-late" => cfg.tracker_p_late = Some(num(value(k))),
            "--gap" => cfg.gap_prob = num(value(k)),
            "--pred-every" => cfg.pred_every = num(value(k)) as i32,
            "--warmup" => cfg.warmup = num(value(k)) as i32,
            "--examples" => cfg.max_examples = num(value(k)) as usize,
            "--late-start" => cfg.late_start = num(value(k)) as i32,
            "--out" => out = Some(value(k)),
            "-h" | "--help" => {
                eprintln!("see the doc comment of src/bin/zs-tracker-eval.rs");
                return;
            }
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2)
            }
        }
        k += 2;
    }
    for overlay in &overlays {
        settings = settings.with_overlay(overlay).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2)
        });
    }
    if let Some(m) = max_ticks {
        settings.max_ticks = m;
    }
    cfg.settings = settings;
    let report = run(&cfg);
    eprint!("{}", summary(&report));
    let text = serde_json::to_string_pretty(&report).expect("report serializes");
    match out {
        Some(path) => {
            if let Some(dir) = std::path::Path::new(&path).parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            std::fs::write(&path, text).unwrap_or_else(|e| {
                eprintln!("cannot write {path}: {e}");
                std::process::exit(1)
            });
        }
        None => println!("{text}"),
    }
}
