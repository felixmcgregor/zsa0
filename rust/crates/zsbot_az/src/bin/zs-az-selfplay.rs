//! Self-play / teacher data generator. See `zsbot_az::selfplay`.
//!
//! ```text
//! zs-az-selfplay --out DIR [--config FILE.json] [--games N] [--first-game I] [--threads T]
//!                [--model M] [--teacher SPEC] [--sims N] [--fast-sims N] [--seed-base S]
//!                [--max-ticks N] [--record-prob P]
//! ```

use std::path::PathBuf;

use zsbot_az::selfplay::{run, GenConfig};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = GenConfig::default();
    let mut out: Option<PathBuf> = None;
    let mut i = 0;
    let need = |i: usize| -> String {
        args.get(i + 1).cloned().unwrap_or_else(|| {
            eprintln!("{} needs a value", args[i]);
            std::process::exit(2)
        })
    };
    // --config first, so that flags override it.
    if let Some(k) = args.iter().position(|a| a == "--config") {
        let path = need(k);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            eprintln!("{path}: {e}");
            std::process::exit(2)
        });
        cfg = serde_json::from_str(&text).unwrap_or_else(|e| {
            eprintln!("{path}: {e}");
            std::process::exit(2)
        });
    }
    while i < args.len() {
        let a = args[i].as_str();
        let parse_err = |v: &str| -> ! {
            eprintln!("{a}: bad value {v}");
            std::process::exit(2)
        };
        match a {
            "--config" => {}
            "--out" => out = Some(PathBuf::from(need(i))),
            "--games" => cfg.games = need(i).parse().unwrap_or_else(|_| parse_err(&need(i))),
            "--first-game" => cfg.first_game = need(i).parse().unwrap_or_else(|_| parse_err(&need(i))),
            "--threads" => cfg.threads = need(i).parse().unwrap_or_else(|_| parse_err(&need(i))),
            "--model" => cfg.model = Some(need(i)),
            "--teacher" => cfg.teacher = Some(need(i)),
            "--sims" => cfg.sims = need(i).parse().unwrap_or_else(|_| parse_err(&need(i))),
            "--fast-sims" => cfg.fast_sims = need(i).parse().unwrap_or_else(|_| parse_err(&need(i))),
            "--seed-base" => cfg.seed_base = need(i).parse().unwrap_or_else(|_| parse_err(&need(i))),
            "--max-ticks" => cfg.max_ticks = Some(need(i).parse().unwrap_or_else(|_| parse_err(&need(i)))),
            "--record-prob" => cfg.record_prob = need(i).parse().unwrap_or_else(|_| parse_err(&need(i))),
            "--radius" => cfg.radius = need(i).parse().unwrap_or_else(|_| parse_err(&need(i))),
            "-h" | "--help" => {
                println!("zs-az-selfplay --out DIR [--config FILE.json] [--games N] [--first-game I] [--threads T] [--model M] [--teacher SPEC] [--sims N] [--fast-sims N] [--seed-base S] [--max-ticks N] [--record-prob P] [--radius R]");
                return;
            }
            _ => {
                eprintln!("unknown argument {a}");
                std::process::exit(2);
            }
        }
        i += if a == "-h" || a == "--help" { 1 } else { 2 };
    }
    let Some(out) = out else {
        eprintln!("--out DIR is required");
        std::process::exit(2);
    };
    let started = std::time::Instant::now();
    match run(&cfg, &out, zsbot_az::registry) {
        Ok(games) => {
            let ticks: i64 = games.iter().map(|g| g.ticks as i64).sum();
            let samples: usize = games.iter().map(|g| g.samples).sum();
            let secs = started.elapsed().as_secs_f64();
            println!(
                "{}",
                serde_json::json!({
                    "games": games.len(),
                    "samples": samples,
                    "policy_samples": games.iter().map(|g| g.policy_samples).sum::<usize>(),
                    "ticks": ticks,
                    "seconds": secs,
                    "ticks_per_s": ticks as f64 / secs.max(1e-9),
                    "games_per_hour": games.len() as f64 * 3600.0 / secs.max(1e-9),
                    "sims_per_search": games.iter().map(|g| g.sims).sum::<usize>() as f64 / games.iter().map(|g| g.searches).sum::<usize>().max(1) as f64,
                    "mean_depth": games.iter().map(|g| g.mean_depth).sum::<f64>() / games.len().max(1) as f64,
                })
            );
        }
        Err(e) => {
            eprintln!("zs-az-selfplay: {e}");
            std::process::exit(1);
        }
    }
}
