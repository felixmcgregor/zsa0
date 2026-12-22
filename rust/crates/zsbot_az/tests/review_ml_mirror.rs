//! Adversarial review, learning-correctness lens (az-review-ml): mirror augmentation.
//!
//! `src/zsa0/az/shards.py::Mirror` flips the crop, swaps the `dir_groups` of
//! `features::scalar_layout()` and negates `x_sign` / `y_sign`. That is only a valid
//! augmentation if the encoder is equivariant: encode(mirror(game)) == M(encode(game)).
//!
//! * `encoder_is_mirror_equivariant`: builds the mirrored game (positions, spawns, directions,
//!   queued commands, cells, respawn entries) and compares feature by feature. Fails on any
//!   direction-dependent input the layout misses, on a wrong sign, or on a non-symmetric map.
//! * `mirrored_games_stay_mirrored` (measurement): plays a game and its mirror image with
//!   mirrored commands (power-ups off, their spawn cell is drawn by index) and reports when
//!   they diverge: the engine's tie-breaks that make the augmentation approximate.
//!
//! With `ZSAZ_REVIEW_DUMP=DIR` the first test also writes `mirror_pairs_{x,y}.safetensors.gz`
//! (inputs of a state and of its mirror) for the Python-side check of `Mirror.apply`
//! (`tests/zsa0_tests/az/review_ml/mirror_pairs_test.py`).

use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::{json, Value};
use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;
use zsbot_az::evaluator::greedy_action;
use zsbot_az::features::{plane, scalar_layout, scalar_names, Encoder, N_SCALARS};
use zsbot_az::search::command_for;
use zsbot_az::shard::Samples;
use zsbots::bot::{Bot, BotContext};
use zsbots::bots::Registry;
use zsbots::obs::{animal_guid, Observation};
use zsbots::rng::Rng64;

fn flip_dir(d: u8, xflip: bool) -> u8 {
    match (xflip, d) {
        (true, 3) => 4,
        (true, 4) => 3,
        (false, 1) => 2,
        (false, 2) => 1,
        (_, d) => d,
    }
}

/// The game mirrored in x (`xflip`) or y: every position, spawn, direction, queued command,
/// cell and respawn entry. The static map is shared, so it must itself be symmetric.
fn mirror(g: &Game, xflip: bool) -> Game {
    let mut m = g.clone();
    let (w, h) = (g.width(), g.height());
    let fx = |x: i32| if xflip { w - 1 - x } else { x };
    let fy = |y: i32| if xflip { y } else { h - 1 - y };
    for a in m.animals.iter_mut() {
        a.x = fx(a.x);
        a.y = fy(a.y);
        a.spawn_x = fx(a.spawn_x);
        a.spawn_y = fy(a.spawn_y);
        a.dir = flip_dir(a.dir, xflip);
        for c in a.queue.iter_mut() {
            c.action = flip_dir(c.action, xflip);
        }
        if let Some(c) = a.last_cmd.as_mut() {
            c.action = flip_dir(c.action, xflip);
        }
    }
    for z in m.zookeepers.iter_mut() {
        z.x = fx(z.x);
        z.y = fy(z.y);
        z.dir = flip_dir(z.dir, xflip);
    }
    for y in 0..h {
        for x in 0..w {
            m.cells[(y * w + x) as usize] = g.cells[(fy(y) * w + fx(x)) as usize];
        }
    }
    for r in m.respawn.iter_mut() {
        let c = r.cell as i32;
        r.cell = (fy(c / w) * w + fx(c % w)) as u32;
    }
    m
}

fn map_is_symmetric(g: &Game, xflip: bool) -> bool {
    let (w, h) = (g.width(), g.height());
    (0..h).all(|y| {
        (0..w).all(|x| {
            let (mx, my) = if xflip { (w - 1 - x, y) } else { (x, h - 1 - y) };
            let (a, b) = ((y * w + x) as usize, (my * w + mx) as usize);
            g.shared.traversable[a] == g.shared.traversable[b] && g.shared.initial_cells[a] == g.shared.initial_cells[b]
        })
    })
}

/// What `shards.Mirror.apply` does, from the layout.
fn apply_mirror(layout: &Value, xflip: bool, side: usize, planes: &[f32], scalars: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let area = side * side;
    let mut p = vec![0.0; planes.len()];
    for ch in 0..plane::COUNT {
        for y in 0..side {
            for x in 0..side {
                let (sx, sy) = if xflip { (side - 1 - x, y) } else { (x, side - 1 - y) };
                p[ch * area + y * side + x] = planes[ch * area + sy * side + sx];
            }
        }
    }
    let mut s = scalars.to_vec();
    for g in layout["dir_groups"].as_array().unwrap() {
        let g: Vec<usize> = g.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let (a, b) = if xflip { (g[2], g[3]) } else { (g[0], g[1]) };
        s[a] = scalars[b];
        s[b] = scalars[a];
    }
    for v in layout[if xflip { "x_sign" } else { "y_sign" }].as_array().unwrap() {
        let k = v.as_u64().unwrap() as usize;
        s[k] = -scalars[k];
    }
    (p, s)
}

/// Greedy game states at the given ticks.
fn states(seed: i32, at: &[i32]) -> Vec<Game> {
    let settings = Settings::competition();
    let mut game = Game::new(&settings, seed);
    let registry = Registry::with_builtins();
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let mut bots: Vec<Box<dyn Bot>> = (0..4).map(|i| registry.make_spec("builtin:greedy", seed as u64 * 7 + i).unwrap()).collect();
    for (i, b) in bots.iter_mut().enumerate() {
        b.init(&BotContext { me: ids[i].clone(), tick_ms: 200, settings: settings.clone() });
    }
    game.tick();
    let mut out = Vec::new();
    while !game.game_over {
        if at.contains(&game.tick) {
            out.push(game.clone());
        }
        let obs = Observation::from_game(&game, &ids, &ids);
        for (i, b) in bots.iter_mut().enumerate() {
            if let Some(c) = b.act(&obs, Duration::from_millis(150)) {
                game.enqueue(i, c);
            }
        }
        game.tick();
    }
    out
}

#[test]
fn encoder_is_mirror_equivariant() {
    let layout = scalar_layout();
    let names = scalar_names();
    let dump = std::env::var("ZSAZ_REVIEW_DUMP").ok();
    for radius in [5usize, 6] {
        let side = 2 * radius + 1;
        let mut enc = Encoder::new(radius);
        let mut bad: BTreeMap<String, usize> = BTreeMap::new();
        let mut compared = 0;
        let mut pairs: [Option<(Samples, Samples)>; 2] = [None, None];
        for seed in [3, 8, 15] {
            for g in states(seed, &[1, 30, 120, 400, 900, 1500, 1990]) {
                for (fi, xflip) in [true, false].into_iter().enumerate() {
                    assert!(map_is_symmetric(&g, xflip), "map of seed {seed} is not mirror-symmetric (xflip {xflip})");
                    let m = mirror(&g, xflip);
                    for i in 0..g.animals.len() {
                        let mut p = vec![0.0; enc.plane_len()];
                        let mut s = vec![0.0; N_SCALARS];
                        enc.prepare(&g);
                        enc.encode(&g, i, &mut p, &mut s);
                        let mut pm = vec![0.0; enc.plane_len()];
                        let mut sm = vec![0.0; N_SCALARS];
                        enc.prepare(&m);
                        enc.encode(&m, i, &mut pm, &mut sm);
                        let (pt, st) = apply_mirror(&layout, xflip, side, &p, &s);
                        for k in 0..N_SCALARS {
                            if (st[k] - sm[k]).abs() > 1e-6 {
                                *bad.entry(format!("{} scalar {}", if xflip { "x" } else { "y" }, names[k])).or_default() += 1;
                            }
                        }
                        let area = side * side;
                        for k in 0..p.len() {
                            if (pt[k] - pm[k]).abs() > 1e-6 {
                                *bad.entry(format!("{} plane {}", if xflip { "x" } else { "y" }, plane::NAMES[k / area])).or_default() += 1;
                            }
                        }
                        compared += 1;
                        if dump.is_some() && radius == 5 {
                            let e = pairs[fi].get_or_insert_with(|| (Samples::new(p.len()), Samples::new(p.len())));
                            let legal = zsbot_az::features::legal_mask(&g, i);
                            let legal_m = zsbot_az::features::legal_mask(&m, i);
                            e.0.push(&p, &s, &[0.1, 0.2, 0.3, 0.4, 0.0], legal, 1.0, [seed, g.tick, i as i32, 0]);
                            e.1.push(&pm, &sm, &[0.0; 5], legal_m, 1.0, [seed, g.tick, i as i32, 0]);
                        }
                    }
                }
            }
        }
        println!("radius {radius}: {compared} (state, animal, axis) comparisons; mismatching inputs: {bad:?}");
        if let Some(dir) = &dump {
            for (fi, axis) in ["x", "y"].into_iter().enumerate() {
                if let Some((a, b)) = &pairs[fi] {
                    let meta = json!({"layout": layout, "side": side, "axis": axis});
                    a.write(&std::path::Path::new(dir).join(format!("mirror_pairs_{axis}_orig.safetensors.gz")), side, &meta).unwrap();
                    b.write(&std::path::Path::new(dir).join(format!("mirror_pairs_{axis}_mirrored.safetensors.gz")), side, &meta).unwrap();
                }
            }
        }
        assert!(bad.is_empty(), "encoder is not mirror-equivariant: {bad:?}");
    }
}

#[test]
fn mirrored_games_stay_mirrored() {
    let mut settings = Settings::competition();
    // No power-ups: their spawn cell is drawn by index from a row-major list, so the same
    // draw is not the mirrored cell (the distribution is symmetric, single games are not).
    settings.power_ups.distance_from_players = 10_000;
    let mut report = Vec::new();
    for (seed, xflip) in [(3, true), (8, true), (15, true), (3, false), (8, false), (15, false)] {
        let mut g = Game::new(&settings, seed);
        assert!(map_is_symmetric(&g, xflip));
        let zs = g.shared.zookeeper_spawn;
        let mut m = mirror(&g, xflip);
        let mut enc = Encoder::new(5);
        let mut rng = Rng64::new(seed as u64);
        let mut order: Vec<usize> = (0..4).collect();
        let mut first = None;
        while !g.game_over {
            let mut cmds = vec![None; 4];
            for i in 0..4 {
                let a = greedy_action(&mut enc, &g, i, &mut rng);
                cmds[i] = command_for(&g, i, a);
            }
            rng.shuffle(&mut order);
            for &i in &order {
                if let Some(c) = cmds[i] {
                    g.enqueue(i, c);
                    m.enqueue(i, flip_dir(c, xflip));
                }
            }
            g.tick();
            m.tick();
            let mm = mirror(&m, xflip);
            let animals_same = g.animals.iter().zip(&mm.animals).all(|(a, b)| (a.x, a.y, a.score, a.captured) == (b.x, b.y, b.score, b.captured));
            let zk_same = g.zookeepers.len() == mm.zookeepers.len() && g.zookeepers.iter().zip(&mm.zookeepers).all(|(a, b)| (a.x, a.y) == (b.x, b.y));
            if !(animals_same && zk_same) {
                first = Some((g.tick, if zk_same { "animals" } else { "zookeepers" }));
                break;
            }
        }
        report.push((seed, xflip, zs, first));
    }
    for r in &report {
        println!("seed {} {}-mirror (zookeeper spawn {:?}): first divergence {:?}", r.0, if r.1 { "x" } else { "y" }, r.2, r.3);
    }
    // Measurement only: the harness must at least keep the first ticks identical.
    assert!(report.iter().all(|r| r.3.map_or(true, |(t, _)| t > 1)));
}

/// Per-step rate at which a zookeeper's move is not the mirror image of its move in the
/// mirrored state (same animal commands, mirrored), over the states of greedy games.
#[test]
fn zookeeper_step_mirror_rate() {
    let settings = Settings::competition();
    for xflip in [true, false] {
        let (mut steps, mut differ, mut differ_targeted) = (0usize, 0usize, 0usize);
        let mut targeted = 0usize;
        for seed in [3, 8, 15, 21] {
            let mut g = Game::new(&settings, seed);
            let mut enc = Encoder::new(5);
            let mut rng = Rng64::new(seed as u64 + 100);
            g.tick();
            while !g.game_over {
                let mut cmds = vec![None; 4];
                for i in 0..4 {
                    let a = greedy_action(&mut enc, &g, i, &mut rng);
                    cmds[i] = command_for(&g, i, a);
                }
                let mut a = g.clone();
                let mut b = mirror(&g, xflip);
                for i in 0..4 {
                    if let Some(c) = cmds[i] {
                        a.enqueue(i, c);
                        b.enqueue(i, flip_dir(c, xflip));
                    }
                }
                a.tick();
                b.tick();
                let bb = mirror(&b, xflip);
                for (z, (za, zb)) in a.zookeepers.iter().zip(&bb.zookeepers).enumerate() {
                    if z < g.zookeepers.len() {
                        steps += 1;
                        let t = g.zookeepers[z].target.is_some();
                        targeted += t as usize;
                        if (za.x, za.y) != (zb.x, zb.y) {
                            differ += 1;
                            differ_targeted += t as usize;
                        }
                    }
                }
                for i in 0..4 {
                    if let Some(c) = cmds[i] {
                        g.enqueue(i, c);
                    }
                }
                g.tick();
            }
        }
        println!(
            "{}-mirror: {differ} of {steps} zookeeper steps ({:.2}%) are not mirror images ({differ_targeted} of {targeted} steps with a target)",
            if xflip { "x" } else { "y" },
            100.0 * differ as f64 / steps.max(1) as f64
        );
        assert!(steps > 1000);
    }
}
