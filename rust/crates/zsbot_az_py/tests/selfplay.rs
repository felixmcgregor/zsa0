//! Batched self-play (`zsbot_az::selfplay::run_with` + `BatchedEvaluator`, served here by the
//! Rust kernels) writes exactly the shards and game summaries of the CPU generator, apart from
//! timings. Compiled only when `zsbot_az` has the `run_with` hook (`build.rs`).
#![cfg(zsaz_selfplay)]

mod common;

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::Value;
use zsaz::drivers::Backend;
use zsaz::queue::{BatchStatus, OUT_WIDTH};
use zsaz::selfplay::spawn_selfplay;
use zsbot_az::net::Net;
use zsbot_az::selfplay::GenConfig;
use zsbot_az::shard::Samples;

const TIMING: [&str; 2] = ["elapsed_s", "ms_per_tick"];

fn without_timing(mut v: Value) -> Value {
    match &mut v {
        Value::Object(o) => {
            for k in TIMING {
                o.remove(k);
            }
            for x in o.values_mut() {
                *x = without_timing(x.take());
            }
        }
        Value::Array(a) => {
            for x in a.iter_mut() {
                *x = without_timing(x.take());
            }
        }
        _ => {}
    }
    v
}

/// Game summaries without timings, by game index (threads finish games in any order).
fn by_index(games: impl IntoIterator<Item = Value>) -> Vec<Value> {
    let mut g: Vec<Value> = games.into_iter().map(without_timing).collect();
    g.sort_by_key(|v| v["index"].as_u64());
    g
}

fn games_log(dir: &Path) -> Vec<Value> {
    by_index(std::fs::read_to_string(dir.join("games.jsonl")).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()))
}

#[test]
fn batched_selfplay_writes_the_cpu_shards() {
    let dir = std::env::temp_dir().join(format!("zsaz-selfplay-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("tiny.safetensors");
    common::write_random_model(&model);
    let cfg: GenConfig = serde_json::from_value(serde_json::json!({
        "games": 3, "threads": 2, "seed_base": 991, "model": model.to_str().unwrap(), "sims": 10, "fast_sims": 4,
        "full_prob": 0.5, "record_prob": 1.0, "fast_record_prob": 0.3, "max_ticks": 50
    }))
    .unwrap();
    let (cpu, bat) = (dir.join("cpu"), dir.join("batched"));
    let a = spawn_selfplay(cfg.clone(), cpu.clone(), Backend::Cpu).unwrap().join().unwrap();
    let mut runner = spawn_selfplay(cfg.clone(), bat.clone(), Backend::Batched).unwrap();
    let q = runner.queue.clone().unwrap();
    let net = Net::load(&model).unwrap();
    let served = std::thread::scope(|s| s.spawn(|| common::serve(&q, &net, 16)).join().unwrap());
    let b = runner.join().unwrap();
    assert!(served > 0);
    let (a, b) = (by_index(a.as_array().unwrap().clone()), by_index(b.as_array().unwrap().clone()));
    assert_eq!(a.len(), 3);
    assert_eq!(a, b);
    assert_eq!(games_log(&cpu), a);
    assert_eq!(games_log(&bat), b);
    for i in 0..3 {
        let name = format!("g{i:06}.safetensors.gz");
        let (sa, ma) = Samples::read(&cpu.join(&name)).unwrap();
        let (sb, mb) = Samples::read(&bat.join(&name)).unwrap();
        assert!(!sa.is_empty());
        assert_eq!(without_timing(ma), without_timing(mb), "{name}");
        assert_eq!((sa.plane_len, &sa.planes, &sa.scalars, &sa.legal, &sa.placement, &sa.meta), (sb.plane_len, &sb.planes, &sb.scalars, &sb.legal, &sb.placement, &sb.meta), "{name}");
        // Exact float equality on purpose: same kernels, same numbers.
        assert!(sa.policy == sb.policy && sa.policy_weight == sb.policy_weight && sa.aux == sb.aux, "{name}");
    }
    let st = q.stats();
    assert_eq!((st.failed, st.queued, st.in_flight, st.producers), (0, 0, 0, 0));
    std::fs::remove_dir_all(&dir).ok();
}

/// A scratch directory with a random tiny net, and a config of short games that plays it.
fn short_games(name: &str, games: usize, threads: usize) -> (PathBuf, GenConfig) {
    let dir = std::env::temp_dir().join(format!("zsaz-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("tiny.safetensors");
    common::write_random_model(&model);
    let cfg = serde_json::from_value(serde_json::json!({
        "games": games, "threads": threads, "seed_base": 5, "model": model.to_str().unwrap(), "sims": 4, "fast_sims": 2, "max_ticks": 20
    }));
    (dir, cfg.unwrap())
}

/// One failed evaluation ends the run after the games in progress, and the error says which game
/// and why.
#[test]
fn a_failed_game_stops_the_run_and_is_named() {
    let (dir, cfg) = short_games("failed-game", 60, 2);
    let net = Net::load(Path::new(cfg.model.as_ref().unwrap())).unwrap();
    let out = dir.join("out");
    let mut runner = spawn_selfplay(cfg, out.clone(), Backend::Batched).unwrap();
    let q = runner.queue.clone().unwrap();
    let (mut planes, mut scalars) = (vec![0.0; 8 * q.plane_len], vec![0.0; 8 * q.n_scalars]);
    loop {
        let b = q.next_batch_into(&mut planes, &mut scalars, Duration::from_secs(5), 1).unwrap();
        assert!(matches!(b.status, BatchStatus::Batch));
        if q.stats().requests > 100 {
            assert_eq!(q.fail(&b.ids[..1], "a test failure"), 1);
            q.submit(&b.ids[1..], &vec![0.0; (b.n_rows - b.rows[0] as usize) * OUT_WIDTH]).unwrap();
            break;
        }
        q.submit(&b.ids, &vec![0.0; b.n_rows * OUT_WIDTH]).unwrap();
    }
    common::serve(&q, &net, 8);
    let e = runner.join().unwrap_err();
    assert!(e.starts_with("game ") && e.contains("a test failure"), "{e}");
    let played = games_log(&out).len();
    assert!(played < 30, "{played} of 60 games were played after the failure");
    std::fs::remove_dir_all(&dir).ok();
}

/// More than 64 game threads really run, and the live progress only has counters that move.
#[test]
fn a_hundred_game_threads_and_the_live_progress() {
    let (dir, cfg) = short_games("many-threads", 100, 100);
    let mut runner = spawn_selfplay(cfg, dir.join("out"), Backend::Batched).unwrap();
    let q = runner.queue.clone().unwrap();
    let t = Instant::now();
    while q.stats().queued < 100 && t.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(10));
    }
    let p = runner.progress_json();
    assert_eq!((p["queue"]["producers"].as_u64(), p["queue"]["requests"].as_u64()), (Some(100), Some(100)));
    assert_eq!(p["games"], 0);
    assert!(p.get("sims_per_s").is_none() && p.get("ticks").is_none(), "{p}");
    runner.shutdown("enough");
    let e = runner.join().unwrap_err();
    assert!(e.contains("enough") && e.contains("(and 99 more failed games)"), "{e}");
    std::fs::remove_dir_all(&dir).ok();
}
