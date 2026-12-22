//! `BatchedEvaluator` against `NetEvaluator`, with a Rust consumer running the same net: the
//! Rust kernels are per-sample, so whatever the batching the outputs, priors, values and whole
//! searches must be bit-identical. That isolates the plumbing (encoding, row order, the
//! queue, `priors`/`utility`) from PyTorch numerics, which `tests/zsa0_tests/az` checks. Also:
//! the drivers' abort paths.

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{serve, write_random_model};
use zooscape::engine::dotnet_random::DotNetRandom;
use zsaz::drivers::{search_bench, spawn_search_bench, Backend, BenchConfig, Progress};
use zsaz::evaluator::BatchedEvaluator;
use zsaz::positions::greedy_states;
use zsaz::queue::EvalQueue;
use zsbot_az::evaluator::NetEvaluator;
use zsbot_az::net::{Net, NetConfig};
use zsbot_az::search::{Eval, Evaluator, Search, SearchConfig};

fn tiny_net() -> Arc<Net> {
    Arc::new(Net::random(NetConfig::preset("tiny").unwrap(), 5))
}

#[test]
fn batched_evaluator_is_bit_identical_to_net_evaluator() {
    let net = tiny_net();
    let states = greedy_states(2, 25, 400, 31);
    assert!(states.len() >= 30);
    let q = EvalQueue::new(net.config.radius);
    let threads = 3;
    std::thread::scope(|s| {
        let served = s.spawn(|| serve(&q, &net, 64));
        let workers: Vec<_> = (0..threads)
            .map(|t| {
                let (q, net, states) = (&q, &net, &states);
                s.spawn(move || {
                    let mut bat = BatchedEvaluator::new(q.client(), net.config.radius);
                    let mut cpu = NetEvaluator::new(net.clone());
                    let (mut a, mut b) = (vec![Eval::default(); 4], vec![Eval::default(); 4]);
                    let mut searches = 0;
                    for (k, g) in states.iter().enumerate().filter(|(k, _)| k % threads == t) {
                        let all: Vec<usize> = (0..g.animals.len()).collect();
                        cpu.evaluate(g, &all, &mut a);
                        bat.evaluate(g, &all, &mut b);
                        assert_eq!(a, b, "state {k}");
                        assert_eq!(&cpu.last[..4], &bat.last[..4], "state {k}");
                        // A subset of animals, in another order.
                        cpu.evaluate(g, &[2, 0], &mut a[..2]);
                        bat.evaluate(g, &[2, 0], &mut b[..2]);
                        assert_eq!(&a[..2], &b[..2]);
                        if k % 3 == 0 && !g.game_over {
                            let cfg = SearchConfig { sims: 24, ..SearchConfig::default() };
                            let mut root = g.clone();
                            root.rng = DotNetRandom::new(k as i32);
                            let ra = Search::new(cfg.clone(), k as u64).run(&root, &all, &mut cpu, true);
                            let rb = Search::new(cfg, k as u64).run(&root, &all, &mut bat, true);
                            for (x, y) in ra.roots.iter().zip(&rb.roots) {
                                assert_eq!(x.visits, y.visits);
                                assert_eq!(x.q, y.q);
                            }
                            searches += 1;
                        }
                    }
                    searches
                })
            })
            .collect();
        let searches: usize = workers.into_iter().map(|h| h.join().unwrap()).sum();
        assert!(searches >= 10);
        q.close();
        assert!(served.join().unwrap() > 0);
    });
    let st = q.stats();
    assert_eq!((st.failed, st.queued, st.in_flight), (0, 0, 0));
}

#[test]
fn search_bench_batched_matches_its_cpu_twin() {
    // Same seeds, same games: the batched and the CPU backends play identical games.
    let net = tiny_net();
    let cfg = BenchConfig { threads: 2, sims: 12, fast_sims: 4, max_ticks: 40, games: 2, seconds: 0.0, ..BenchConfig::default() };
    let p_cpu = Progress::new();
    let cpu = search_bench(&cfg, &net, None, &p_cpu).unwrap();
    let q = EvalQueue::new(net.config.radius);
    let p_bat = Progress::new();
    let bat = std::thread::scope(|s| {
        let server = s.spawn(|| serve(&q, &net, 64));
        let r = search_bench(&cfg, &net, Some(&q), &p_bat).unwrap();
        q.close();
        server.join().unwrap();
        r
    });
    for key in ["ticks", "searches", "sims", "evals", "games"] {
        assert_eq!(cpu[key], bat[key], "{key}: {cpu} vs {bat}");
    }
    assert_eq!(cpu["games"], 2);
    assert_eq!(cpu["mean_depth"], bat["mean_depth"]);
}

#[test]
fn shutdown_aborts_a_running_bench_promptly() {
    let dir = std::env::temp_dir().join(format!("zsaz-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("tiny.safetensors");
    // A random tiny net in the exported format (tensor names and layouts of zsa0.az.export).
    write_random_model(&model);
    let cfg = BenchConfig { threads: 3, sims: 16, fast_sims: 4, seconds: 60.0, ..BenchConfig::default() };
    let mut runner = spawn_search_bench(&model, cfg, Backend::Batched).unwrap();
    let q = runner.queue.clone().unwrap();
    let net = Net::load(&model).unwrap();
    let t = Instant::now();
    std::thread::scope(|s| {
        let server = s.spawn(|| serve(&q, &net, 32));
        // Let it run, then pull the plug while game threads wait on the queue.
        while runner.progress.sims.load(std::sync::atomic::Ordering::Relaxed) < 50 {
            assert!(t.elapsed() < Duration::from_secs(60));
            std::thread::sleep(Duration::from_millis(5));
        }
        // The queue alone (no graceful stop flag): every game thread fails at its next
        // evaluation, so the result is an error for sure.
        q.shutdown("test abort");
        let r = runner.join();
        assert!(r.is_err(), "{r:?}");
        assert!(r.unwrap_err().contains("test abort"));
        server.join().unwrap();
    });
    assert!(t.elapsed() < Duration::from_secs(30));
    // A graceful stop instead: the bench ends with a result.
    let cfg = BenchConfig { threads: 2, sims: 8, fast_sims: 4, seconds: 60.0, ..BenchConfig::default() };
    let mut runner = spawn_search_bench(&model, cfg, Backend::Cpu).unwrap();
    assert!(runner.queue.is_none());
    std::thread::sleep(Duration::from_millis(300));
    runner.stop();
    let r = runner.join().unwrap();
    assert!(r["sims"].as_u64().unwrap() > 0, "{r}");
    std::fs::remove_dir_all(&dir).ok();
}
