//! `zs-az-tool`: helpers around the AlphaZero pipeline.
//!
//! ```text
//! zs-az-tool layout                          feature layout as JSON (read by src/zsa0/az)
//! zs-az-tool parity --model M --vectors V    Rust inference vs PyTorch reference outputs
//! zs-az-tool bench [--nets tiny,small,medium] [--batches 1,4,16,64] [--threads 1,4] [--secs S]
//! zs-az-tool encode-bench [--radius R] [--games N]   cost of encoding + engine work per node
//! zs-az-tool stats [--games N] [--seed S]   corridor/decision statistics on greedy games
//! zs-az-tool info --model M                  config, parameters and FLOPs of a model file
//! ```

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use zsbot_az::features::{self, Encoder, N_SCALARS};
use zsbot_az::net::{read_safetensors, Net, NetConfig, NetOut, Workspace, N_AUX};

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
}

fn list<T: std::str::FromStr>(text: &str) -> Vec<T> {
    text.split(',').filter_map(|s| s.trim().parse().ok()).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let code = match args.get(1).map(String::as_str) {
        Some("layout") => {
            println!("{}", serde_json::to_string_pretty(&features::scalar_layout()).unwrap());
            0
        }
        Some("parity") => parity(&args),
        Some("bench") => bench(&args),
        Some("encode-bench") => encode_bench(&args),
        Some("stats") => stats(&args),
        Some("info") => info(&args),
        _ => {
            eprintln!("usage: zs-az-tool layout | parity --model M --vectors V | bench [...] | encode-bench [...] | stats [...] | info --model M");
            2
        }
    };
    std::process::exit(code);
}

fn info(args: &[String]) -> i32 {
    let Some(model) = arg_value(args, "--model") else {
        eprintln!("info: --model needed");
        return 2;
    };
    match Net::load(&PathBuf::from(&model)) {
        Ok(net) => {
            println!(
                "{}",
                serde_json::json!({
                    "config": net.config,
                    "params": net.config.params(),
                    "mflops": net.config.flops() / 1e6,
                    "meta": net.meta,
                })
            );
            0
        }
        Err(e) => {
            eprintln!("info: {e}");
            1
        }
    }
}

fn parity(args: &[String]) -> i32 {
    let (Some(model), Some(vectors)) = (arg_value(args, "--model"), arg_value(args, "--vectors")) else {
        eprintln!("parity: --model and --vectors needed");
        return 2;
    };
    let net = match Net::load(&PathBuf::from(&model)) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("parity: {e}");
            return 1;
        }
    };
    let bytes = match std::fs::read(&vectors) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("parity: {vectors}: {e}");
            return 1;
        }
    };
    let (t, _) = match read_safetensors(&bytes) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("parity: {e}");
            return 1;
        }
    };
    let planes = &t["planes"].1;
    let scalars = &t["scalars"].1;
    let n = t["planes"].0[0];
    let mut out = vec![NetOut::default(); n];
    let mut ws = Workspace::default();
    // Evaluate in uneven batches to exercise batching too.
    let pl = net.plane_len();
    let f = net.config.scalars;
    let mut i = 0;
    let mut bsz = 1;
    while i < n {
        let b = bsz.min(n - i);
        net.forward(&mut ws, b, &planes[i * pl..(i + b) * pl], &scalars[i * f..(i + b) * f], &mut out[i..i + b]);
        i += b;
        bsz = bsz % 7 + 1;
    }
    let mut max_diff = [0.0f32; 3];
    for k in 0..n {
        for a in 0..5 {
            max_diff[0] = max_diff[0].max((out[k].policy[a] - t["policy"].1[k * 5 + a]).abs());
        }
        for a in 0..4 {
            max_diff[1] = max_diff[1].max((out[k].value[a] - t["value"].1[k * 4 + a]).abs());
        }
        for a in 0..N_AUX {
            max_diff[2] = max_diff[2].max((out[k].aux[a] - t["aux"].1[k * N_AUX + a]).abs());
        }
    }
    let worst = max_diff.iter().copied().fold(0.0f32, f32::max);
    println!(
        "{}",
        serde_json::json!({"samples": n, "max_abs_diff": {"policy": max_diff[0], "value": max_diff[1], "aux": max_diff[2]},
                           "worst": worst, "ok": worst <= 1e-4})
    );
    if worst <= 1e-4 {
        0
    } else {
        1
    }
}

fn bench(args: &[String]) -> i32 {
    let nets: Vec<String> = arg_value(args, "--nets").map(|s| list(&s)).unwrap_or_else(|| vec!["tiny".into(), "small".into(), "medium".into()]);
    let batches: Vec<usize> = arg_value(args, "--batches").map(|s| list(&s)).unwrap_or_else(|| vec![1, 4, 16, 64]);
    let threads: Vec<usize> = arg_value(args, "--threads").map(|s| list(&s)).unwrap_or_else(|| vec![1, 4]);
    let secs: f64 = arg_value(args, "--secs").and_then(|s| s.parse().ok()).unwrap_or(1.5);
    let model = arg_value(args, "--model");
    let backend = match arg_value(args, "--backend").as_deref() {
        Some("gemm") => zsbot_az::net::Backend::Im2colGemm,
        _ => zsbot_az::net::Backend::Direct,
    };
    let mut rows = Vec::new();
    let configs: Vec<(String, Arc<Net>)> = if let Some(m) = model {
        let mut net = Net::load(&PathBuf::from(&m)).expect("model");
        net.backend = backend;
        vec![(m.clone(), Arc::new(net))]
    } else {
        nets.iter()
            .map(|n| {
                let mut net = Net::random(NetConfig::preset(n).expect("preset name"), 1);
                net.backend = backend;
                (n.clone(), Arc::new(net))
            })
            .collect()
    };
    for (name, net) in &configs {
        for &t in &threads {
            for &b in &batches {
                let pl = net.plane_len();
                let f = net.config.scalars;
                let deadline = Duration::from_secs_f64(secs);
                let total: u64 = std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..t)
                        .map(|k| {
                            let net = net.clone();
                            scope.spawn(move || {
                                let mut rng = zsbots::rng::Rng64::new(k as u64 + 1);
                                let planes: Vec<f32> = (0..b * pl).map(|_| if rng.next_f64() < 0.15 { 1.0 } else { 0.0 }).collect();
                                let scalars: Vec<f32> = (0..b * f).map(|_| rng.next_f64() as f32).collect();
                                let mut out = vec![NetOut::default(); b];
                                let mut ws = Workspace::default();
                                net.forward(&mut ws, b, &planes, &scalars, &mut out); // warm-up
                                let start = Instant::now();
                                let mut n = 0u64;
                                while start.elapsed() < deadline {
                                    net.forward(&mut ws, b, &planes, &scalars, &mut out);
                                    n += b as u64;
                                }
                                (n as f64 / start.elapsed().as_secs_f64()) as u64
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).sum()
                });
                let row = serde_json::json!({
                    "net": name, "backend": format!("{backend:?}"), "simd": zsbot_az::kernels::simd_enabled(), "threads": t, "batch": b, "evals_per_s": total,
                    "us_per_eval_per_thread": 1e6 * t as f64 / total as f64,
                    "mflops": net.config.flops() / 1e6, "params": net.config.params(),
                    "gflops": total as f64 * net.config.flops() / 1e9,
                });
                println!("{row}");
                rows.push(row);
            }
        }
    }
    0
}

fn encode_bench(args: &[String]) -> i32 {
    use zooscape::engine::game::Game;
    use zooscape::engine::settings::Settings;
    let radius: usize = arg_value(args, "--radius").and_then(|s| s.parse().ok()).unwrap_or(5);
    let games: usize = arg_value(args, "--games").and_then(|s| s.parse().ok()).unwrap_or(3);
    {
        let g = Game::new(&Settings::competition(), 100);
        let (a, z) = features::bfs_timing(&g, 2000);
        println!("{}", serde_json::json!({"us_animal_bfs": a, "us_zookeeper_bfs": z}));
    }
    let mut enc = Encoder::new(radius);
    let mut planes = vec![0.0f32; 4 * enc.plane_len()];
    let mut scalars = vec![0.0f32; 4 * N_SCALARS];
    let mut rng = zsbots::rng::Rng64::new(5);
    let (mut t_prep, mut t_enc, mut t_tick, mut t_clone, mut n) = (0.0, 0.0, 0.0, 0.0, 0u64);
    for g in 0..games {
        let mut game = Game::new(&Settings::competition(), 100 + g as i32);
        let mut scratch = game.clone();
        while !game.game_over {
            for i in 0..game.animals.len() {
                let legal = features::legal_mask(&game, i) & 0xf;
                let mut moves: Vec<u8> = (0..4u8).filter(|d| legal & (1 << d) != 0).collect();
                if moves.is_empty() {
                    moves.push(0);
                }
                let d = moves[rng.below(moves.len() as u64) as usize];
                if rng.below(4) == 0 {
                    game.enqueue(i, d + 1);
                }
            }
            let t0 = Instant::now();
            scratch.clone_from(&game);
            let t1 = Instant::now();
            enc.prepare(&game);
            let t2 = Instant::now();
            for i in 0..game.animals.len() {
                enc.encode(&game, i, &mut planes[i * enc.plane_len()..(i + 1) * enc.plane_len()], &mut scalars[i * N_SCALARS..(i + 1) * N_SCALARS]);
            }
            let t3 = Instant::now();
            game.tick();
            let t4 = Instant::now();
            t_clone += (t1 - t0).as_secs_f64();
            t_prep += (t2 - t1).as_secs_f64();
            t_enc += (t3 - t2).as_secs_f64();
            t_tick += (t4 - t3).as_secs_f64();
            n += 1;
        }
    }
    let us = |t: f64| 1e6 * t / n as f64;
    println!(
        "{}",
        serde_json::json!({"radius": radius, "states": n, "us_clone_from": us(t_clone), "us_prepare_all_bfs": us(t_prep),
                           "us_encode_4_animals": us(t_enc), "us_tick": us(t_tick)})
    );
    0
}

/// How often an animal has a real choice: share of states in which it has exactly two legal
/// moves (a corridor: forward or back) vs a junction, over games played by `greedy`.
fn stats(args: &[String]) -> i32 {
    use zooscape::engine::game::Game;
    use zooscape::engine::settings::Settings;
    use zsbots::bot::{Bot, BotContext};
    use zsbots::obs::{animal_guid, Observation};
    let games: usize = arg_value(args, "--games").and_then(|s| s.parse().ok()).unwrap_or(4);
    let seed: i32 = arg_value(args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(500);
    let settings = Settings::competition();
    let mut hist = [0u64; 5];
    let mut straight_corridor = 0u64;
    let mut total = 0u64;
    for g in 0..games {
        let mut game = Game::new(&settings, seed + g as i32);
        let n = game.animals.len();
        let ids: Vec<String> = (0..n).map(animal_guid).collect();
        let names: Vec<String> = (0..n).map(|i| format!("g{i}")).collect();
        let mut bots: Vec<Box<dyn Bot>> = (0..n)
            .map(|i| {
                let mut b: Box<dyn Bot> = zsbots::bots::Registry::with_builtins().make_spec("greedy", i as u64).unwrap();
                b.init(&BotContext { me: ids[i].clone(), tick_ms: 200, settings: settings.clone() });
                b
            })
            .collect();
        game.tick();
        while !game.game_over {
            let obs = Observation::from_game(&game, &ids, &names);
            for i in 0..n {
                let a = &game.animals[i];
                if !a.on_spawn() {
                    let legal = features::legal_mask(&game, i) & 0xf;
                    let k = legal.count_ones() as usize;
                    hist[k] += 1;
                    total += 1;
                    // Corridor in the narrow sense: two legal moves that are opposite.
                    if legal == 0b0011 || legal == 0b1100 {
                        straight_corridor += 1;
                    }
                }
                if let Some(act) = bots[i].act(&obs, Duration::from_millis(150)) {
                    game.enqueue(i, act);
                }
            }
            game.tick();
        }
    }
    let f = |x: u64| x as f64 / total.max(1) as f64;
    println!(
        "{}",
        serde_json::json!({"games": games, "animal_states_off_cage": total,
            "legal_moves_share": {"1": f(hist[1]), "2": f(hist[2]), "3": f(hist[3]), "4": f(hist[4])},
            "straight_corridor_share": f(straight_corridor)})
    );
    0
}
