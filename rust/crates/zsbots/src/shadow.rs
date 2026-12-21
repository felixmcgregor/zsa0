//! `zs-arena shadow`: plays games in which a *driver* bot controls some seats while a *shadow*
//! bot is fed exactly the same observations for each of those seats, and compares their actions
//! state by state. Used to verify ports, e.g. the Rust `refbot` against the real ReferenceBot
//! (`dotnet/RefBridge`):
//!
//! ```text
//! zs-arena shadow --driver 'stdio:ref=dotnet dotnet/out/refbridge/RefBridge.dll' \
//!                 --shadow builtin:refbot --games 10 --seed 1
//! ```
//!
//! Timing is `fixed` (every command is in time), so the game follows the driver's decisions; a
//! shadow keeps its own internal state, so after a first disagreement later ones can follow
//! from it. One JSON line per game goes to `<out>/shadow.jsonl`.

use crate::arena::{
    default_out, parse_seed_list, play_game_inner, seeds_from, ArenaConfig, PlayerSpec,
    ShadowArgs, ShadowSeat, ShadowStats, TimingMode,
};
use crate::bots::Registry;
use crate::sys;
use serde_json::json;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

/// Result of one shadow game.
#[derive(Clone, Debug)]
pub struct ShadowGame {
    pub game: usize,
    pub seed: i32,
    pub ticks: i32,
    pub seats: Vec<ShadowStats>,
}

/// Plays `cfg.seeds.len()` games; `cfg.players` are the drivers / opponents, `shadow` shadows
/// every seat in `seats`. Timing is forced to fixed.
pub fn run_shadow(
    cfg: &ArenaConfig,
    registry: &Registry,
    shadow: &PlayerSpec,
    seats: &[usize],
) -> Result<Vec<ShadowGame>, String> {
    let mut cfg = cfg.clone();
    cfg.timing = TimingMode::Fixed;
    crate::arena::validate(&cfg, registry)?;
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<ShadowGame>> = Mutex::new(Vec::new());
    let log = cfg.out.as_ref().map(|dir| {
        let _ = std::fs::create_dir_all(dir);
        Mutex::new(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("shadow.jsonl"))
                .expect("shadow.jsonl"),
        )
    });
    let jobs = cfg.jobs.clamp(1, cfg.seeds.len().max(1));
    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| loop {
                if sys::stop_requested() {
                    break;
                }
                let game = next.fetch_add(1, Ordering::SeqCst);
                if game >= cfg.seeds.len() {
                    break;
                }
                let seed = cfg.seeds[game];
                let shadows: Vec<ShadowSeat> = seats
                    .iter()
                    .map(|&seat| ShadowSeat {
                        seat,
                        spec: shadow.clone(),
                    })
                    .collect();
                match play_game_inner(&cfg, registry, game, seed, &shadows) {
                    Ok((result, stats)) => {
                        let compared: u64 = stats.iter().map(|s| s.compared).sum();
                        let agreed: u64 = stats.iter().map(|s| s.agreed).sum();
                        if !cfg.quiet {
                            println!(
                                "game {game:>4} seed {seed}: {agreed}/{compared} actions agree{}",
                                stats
                                    .iter()
                                    .filter(|s| !s.mismatches.is_empty() || s.shadow_failure.is_some())
                                    .map(|s| format!(
                                        "; seat {} first mismatches {:?}{}",
                                        s.seat,
                                        &s.mismatches[..s.mismatches.len().min(3)],
                                        s.shadow_failure
                                            .as_ref()
                                            .map(|f| format!(" shadow failed: {f}"))
                                            .unwrap_or_default()
                                    ))
                                    .collect::<String>()
                            );
                        }
                        if let Some(log) = &log {
                            let line = json!({
                                "game": game, "seed": seed, "ticks": result.ticks,
                                "driver_failures": result.seats.iter().filter(|s| s.failed)
                                    .map(|s| (s.seat, s.failure.clone())).collect::<Vec<_>>(),
                                "seats": stats,
                                "scores": result.seats.iter().map(|s| s.score).collect::<Vec<_>>(),
                            });
                            let mut f = log.lock().unwrap();
                            let _ = writeln!(f, "{line}");
                        }
                        out.lock().unwrap().push(ShadowGame {
                            game,
                            seed,
                            ticks: result.ticks,
                            seats: stats,
                        });
                    }
                    Err(e) => eprintln!("shadow: game {game} (seed {seed}) failed: {e}"),
                }
            });
        }
    });
    let mut games = out.into_inner().unwrap();
    games.sort_by_key(|g| g.game);
    Ok(games)
}

pub(crate) fn cli_shadow(a: &mut ShadowArgs, registry: &Registry) -> Result<i32, String> {
    let mut driver: Option<String> = None;
    let mut shadow: Option<String> = None;
    let mut others = "builtin:greedy".to_string();
    let mut seats: Vec<usize> = vec![0, 1, 2, 3];
    let (mut seed, mut seeds, mut games) = (None, None, None);
    let mut cfg = ArenaConfig {
        timing: TimingMode::Fixed,
        ..ArenaConfig::default()
    };
    let mut settings_file = None;
    let mut max_ticks = None;
    while let Some(flag) = a.next() {
        match flag.as_str() {
            "--driver" => driver = Some(a.value(&flag)?),
            "--shadow" => shadow = Some(a.value(&flag)?),
            "--others" => others = a.value(&flag)?,
            "--seats" => {
                seats = a
                    .value(&flag)?
                    .split(',')
                    .map(|s| s.trim().parse::<usize>().map_err(|_| format!("bad seat '{s}'")))
                    .collect::<Result<_, _>>()?
            }
            "--games" => games = Some(a.parse::<usize>(&flag)?),
            "--seed" => seed = Some(a.parse::<i32>(&flag)?),
            "--seeds" => seeds = Some(parse_seed_list(&a.value(&flag)?)?),
            "--jobs" => cfg.jobs = a.parse(&flag)?,
            "--max-ticks" => max_ticks = Some(a.parse::<i32>(&flag)?),
            "--settings" => settings_file = Some(a.value(&flag)?),
            "--tick-ms" => cfg.tick_ms = a.parse(&flag)?,
            "--out" => cfg.out = Some(PathBuf::from(a.value(&flag)?)),
            "--ready-timeout-ms" => cfg.ready_timeout = Duration::from_millis(a.parse(&flag)?),
            "--reply-timeout-ms" => cfg.reply_timeout = Duration::from_millis(a.parse(&flag)?),
            "--quiet" => cfg.quiet = true,
            other => return Err(format!("shadow: unknown option '{other}'")),
        }
    }
    let driver = PlayerSpec::parse(&driver.ok_or("shadow: --driver is required")?)?;
    let shadow = PlayerSpec::parse(&shadow.ok_or("shadow: --shadow is required")?)?;
    let others = PlayerSpec::parse(&others)?;
    if seats.iter().any(|&s| s > 3) {
        return Err("shadow: seats are 0..3".into());
    }
    cfg.players = (0..4)
        .map(|s| if seats.contains(&s) { driver.clone() } else { others.clone() })
        .collect();
    cfg.seeds = seeds_from(seed, seeds, games)?;
    if let Some(path) = &settings_file {
        cfg.settings = crate::stdio::load_settings(path)?;
    }
    if let Some(n) = max_ticks {
        cfg.settings.max_ticks = n;
    }
    let out = cfg.out.clone().unwrap_or_else(|| default_out("shadow"));
    cfg.out = Some(out.clone());
    sys::install_signal_handlers();
    let results = run_shadow(&cfg, registry, &shadow, &seats)?;
    let compared: u64 = results.iter().flat_map(|g| &g.seats).map(|s| s.compared).sum();
    let agreed: u64 = results.iter().flat_map(|g| &g.seats).map(|s| s.agreed).sum();
    let clean = results
        .iter()
        .flat_map(|g| &g.seats)
        .filter(|s| s.compared > 0 && s.compared == s.agreed)
        .count();
    let seat_games = results.iter().map(|g| g.seats.len()).sum::<usize>();
    println!(
        "\nshadow {} vs driver {}: {agreed}/{compared} actions agree ({:.4}%), {clean}/{seat_games} seat-games without a mismatch, {} games; log: {}",
        shadow.label(),
        driver.label(),
        if compared > 0 { 100.0 * agreed as f64 / compared as f64 } else { 0.0 },
        results.len(),
        out.join("shadow.jsonl").display()
    );
    Ok(if compared > 0 && agreed == compared { 0 } else { 1 })
}
