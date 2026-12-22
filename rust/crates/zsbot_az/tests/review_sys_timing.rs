//! Adversarial review (search and systems lens): time budget and memory over a game, in-process
//! and as a stdio process. Wall-clock overshoots are split into time on a CPU and time spent
//! waiting for one (`/proc/<pid|thread-self>/schedstat`), so machine load is not blamed on the code
//! (or the reverse).
//!
//! `cargo test --release -p zsbot_az --test review_sys_timing -- --nocapture --ignored --test-threads=1`
//! (all `#[ignore]`d because they take ~7 minutes together: 300 in-process states at 150 ms, a
//! 2000-tick game at 30 ms, and a 2000-tick stdio game at 150 ms).

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;
use zsbots::bot::{Bot, BotContext};
use zsbots::obs::{animal_guid, Observation};
use zsbots::rng::Rng64;

const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../runs/az/smoke/best.safetensors");

/// (on-CPU ns, runqueue-wait ns) of a thread or process.
fn schedstat(path: &str) -> (u64, u64) {
    let s = std::fs::read_to_string(path).unwrap_or_default();
    let mut it = s.split_whitespace().map(|x| x.parse::<u64>().unwrap_or(0));
    (it.next().unwrap_or(0), it.next().unwrap_or(0))
}

fn rss_mb(pid: Option<u32>) -> f64 {
    let path = match pid {
        Some(p) => format!("/proc/{p}/status"),
        None => "/proc/self/status".to_string(),
    };
    let s = std::fs::read_to_string(path).unwrap_or_default();
    s.lines()
        .find(|l| l.starts_with("VmRSS:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<f64>().ok())
        .map_or(0.0, |kb| kb / 1024.0)
}

fn pct(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

struct Sample {
    tick: i32,
    wall_ms: f64,
    cpu_ms: f64,
    wait_ms: f64,
}

fn summarize(label: &str, s: &[Sample]) -> (f64, f64, f64) {
    let mut wall: Vec<f64> = s.iter().map(|x| x.wall_ms).collect();
    wall.sort_by(f64::total_cmp);
    let mut cpu: Vec<f64> = s.iter().map(|x| x.cpu_ms).collect();
    cpu.sort_by(f64::total_cmp);
    let over150 = s.iter().filter(|x| x.wall_ms > 150.0).count();
    let over180 = s.iter().filter(|x| x.wall_ms > 180.0).count();
    println!(
        "{label}: {} states, first {:.1} ms | wall p50 {:.1} p99 {:.1} max {:.1} | on-CPU p50 {:.1} p99 {:.1} max {:.1} | >150 ms: {over150}, >180 ms: {over180}",
        s.len(),
        s.first().map_or(0.0, |x| x.wall_ms),
        pct(&wall, 0.5),
        pct(&wall, 0.99),
        wall.last().copied().unwrap_or(0.0),
        pct(&cpu, 0.5),
        pct(&cpu, 0.99),
        cpu.last().copied().unwrap_or(0.0)
    );
    let mut worst: Vec<&Sample> = s.iter().collect();
    worst.sort_by(|a, b| b.wall_ms.total_cmp(&a.wall_ms));
    for x in worst.iter().take(5) {
        println!("    tick {:>4}: wall {:.1} ms = on-CPU {:.1} + waiting {:.1} (+ {:.1} other)", x.tick, x.wall_ms, x.cpu_ms, x.wait_ms, x.wall_ms - x.cpu_ms - x.wait_ms);
    }
    (pct(&wall, 0.99), wall.last().copied().unwrap_or(0.0), cpu.last().copied().unwrap_or(0.0))
}

fn greedy_seats(settings: &Settings) -> Vec<Box<dyn Bot>> {
    (1..4)
        .map(|i| {
            let mut b = zsbot_az::registry().make_spec("greedy", 50 + i as u64).unwrap();
            b.init(&BotContext { me: animal_guid(i), tick_ms: 200, settings: settings.clone() });
            b
        })
        .collect()
}

/// In-process, default parameters (150 ms budget, 10 ms safety): every `act` must return within
/// the 150 ms budget on a CPU; the first state included. Wall-clock is reported (machine load).
#[test]
#[ignore]
fn in_process_act_stays_within_budget() {
    if !Path::new(MODEL).exists() {
        eprintln!("skipped: no model");
        return;
    }
    let settings = Settings::competition();
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let mut az = zsbot_az::registry().make_spec(&format!("builtin:az:model={MODEL}"), 3).unwrap();
    let t = Instant::now();
    az.init(&BotContext { me: ids[0].clone(), tick_ms: 200, settings: settings.clone() });
    println!("init (model load + warm-up): {:.1} ms", t.elapsed().as_secs_f64() * 1000.0);
    let mut others = greedy_seats(&settings);
    let mut game = Game::new(&settings, 777);
    game.tick();
    let mut samples = Vec::new();
    let mut rng = Rng64::new(1);
    let mut order: Vec<usize> = (0..4).collect();
    while !game.game_over && game.tick <= 300 {
        let obs = Observation::from_game(&game, &ids, &ids);
        let (c0, w0) = schedstat("/proc/thread-self/schedstat");
        let t = Instant::now();
        let mine = az.act(&obs, Duration::from_millis(150));
        let wall = t.elapsed().as_secs_f64() * 1000.0;
        let (c1, w1) = schedstat("/proc/thread-self/schedstat");
        samples.push(Sample { tick: game.tick, wall_ms: wall, cpu_ms: (c1 - c0) as f64 / 1e6, wait_ms: (w1 - w0) as f64 / 1e6 });
        let mut cmds = vec![mine];
        for b in others.iter_mut() {
            cmds.push(b.act(&obs, Duration::from_millis(150)));
        }
        rng.shuffle(&mut order);
        for &i in &order {
            if let Some(c) = cmds[i] {
                game.enqueue(i, c);
            }
        }
        game.tick();
    }
    let (_, _, cpu_max) = summarize("in-process az (ms=150, safety=10)", &samples);
    assert!(cpu_max <= 150.0, "an act used {cpu_max:.1} ms of CPU, more than the 150 ms budget");
}

/// Memory over a full 2000-tick game (in-process, short budget to keep the test fast): the
/// resident set must not keep growing after the first few hundred ticks.
#[test]
#[ignore]
fn memory_does_not_grow_over_a_full_game() {
    if !Path::new(MODEL).exists() {
        eprintln!("skipped: no model");
        return;
    }
    let settings = Settings::competition();
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let mut az = zsbot_az::registry().make_spec(&format!("builtin:az:model={MODEL},ms=30"), 3).unwrap();
    az.init(&BotContext { me: ids[0].clone(), tick_ms: 200, settings: settings.clone() });
    let mut others = greedy_seats(&settings);
    let mut game = Game::new(&settings, 4321);
    game.tick();
    let mut curve = Vec::new();
    let mut rng = Rng64::new(2);
    let mut order: Vec<usize> = (0..4).collect();
    while !game.game_over {
        if game.tick % 250 == 1 || game.tick == 1999 {
            curve.push((game.tick, rss_mb(None)));
        }
        let obs = Observation::from_game(&game, &ids, &ids);
        let mut cmds = vec![az.act(&obs, Duration::from_millis(150))];
        for b in others.iter_mut() {
            cmds.push(b.act(&obs, Duration::from_millis(150)));
        }
        rng.shuffle(&mut order);
        for &i in &order {
            if let Some(c) = cmds[i] {
                game.enqueue(i, c);
            }
        }
        game.tick();
    }
    println!("RSS (MB) by tick: {curve:?}");
    let at = |t: i32| curve.iter().find(|c| c.0 >= t).map(|c| c.1).unwrap();
    let growth = curve.last().unwrap().1 - at(500);
    assert!(growth < 40.0, "RSS grew {growth:.1} MB after tick 500");
}

/// As a stdio process (the real-engine path), a full game with the default budget: round trip
/// per state (write the state line, read the action), the process's on-CPU/wait split, its
/// resident set over the game, and the init -> ready latency (model load + warm-up).
#[test]
#[ignore]
fn stdio_full_game_timing_and_memory() {
    if !Path::new(MODEL).exists() {
        eprintln!("skipped: no model");
        return;
    }
    let settings = Settings::competition();
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let mut child = Command::new(env!("CARGO_BIN_EXE_zs-az-bot"))
        .arg(format!("builtin:az:model={MODEL}"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn zs-az-bot");
    let pid = child.id();
    let stat = format!("/proc/{pid}/schedstat");
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    let t = Instant::now();
    writeln!(stdin, "{}", serde_json::json!({"type": "init", "bot_id": ids[0], "tick_ms": 200})).unwrap();
    stdin.flush().unwrap();
    stdout.read_line(&mut line).unwrap();
    println!("init -> ready: {:.1} ms ({})", t.elapsed().as_secs_f64() * 1000.0, line.trim());
    let mut others = greedy_seats(&settings);
    let mut game = Game::new(&settings, 2024);
    game.tick();
    let mut samples = Vec::new();
    let mut rss = Vec::new();
    let mut bot_ms: Vec<f64> = Vec::new();
    let mut rng = Rng64::new(3);
    let mut order: Vec<usize> = (0..4).collect();
    while !game.game_over {
        if game.tick % 250 == 1 || game.tick == 1999 {
            rss.push((game.tick, rss_mb(Some(pid))));
        }
        let obs = Observation::from_game(&game, &ids, &ids);
        let text = obs.to_json().to_string();
        let (c0, w0) = schedstat(&stat);
        let t = Instant::now();
        writeln!(stdin, "{text}").unwrap();
        stdin.flush().unwrap();
        line.clear();
        stdout.read_line(&mut line).unwrap();
        let wall = t.elapsed().as_secs_f64() * 1000.0;
        let (c1, w1) = schedstat(&stat);
        samples.push(Sample { tick: game.tick, wall_ms: wall, cpu_ms: (c1 - c0) as f64 / 1e6, wait_ms: (w1 - w0) as f64 / 1e6 });
        let reply: serde_json::Value = serde_json::from_str(&line).unwrap();
        bot_ms.push(reply["ms"].as_f64().unwrap_or(0.0));
        let mine = reply["action"].as_u64().map(|a| a as u8);
        let mut cmds = vec![mine];
        for b in others.iter_mut() {
            cmds.push(b.act(&obs, Duration::from_millis(150)));
        }
        rng.shuffle(&mut order);
        for &i in &order {
            if let Some(c) = cmds[i] {
                game.enqueue(i, c);
            }
        }
        game.tick();
    }
    writeln!(stdin, "{}", serde_json::json!({"type": "end"})).unwrap();
    drop(stdin);
    let _ = child.wait();
    let (p99, max, cpu_max) = summarize("stdio az round trip (budget 150, ms=150, safety=10)", &samples);
    bot_ms.sort_by(f64::total_cmp);
    println!("bot-reported think ms: p50 {:.1} p99 {:.1} max {:.1}", pct(&bot_ms, 0.5), pct(&bot_ms, 0.99), bot_ms.last().copied().unwrap_or(0.0));
    println!("child RSS (MB) by tick: {rss:?}");
    let growth = rss.last().unwrap().1 - rss.iter().find(|c| c.0 >= 500).unwrap().1;
    println!("summary: p99 {p99:.1} max {max:.1} cpu_max {cpu_max:.1} rss growth after tick 500 {growth:.1} MB");
    assert!(cpu_max <= 150.0, "a state used {cpu_max:.1} ms of CPU");
    assert!(growth < 40.0, "RSS grew {growth:.1} MB");
}
