//! Encoder properties: wrap-correct crops, permutation consistency, tracker roots give the
//! true-state features on everything observable, and no hidden engine state leaks in.
//! `cargo test --release -p zsbot_az --test encoder -- --nocapture` prints the match rates of
//! the tracker-estimated features.

use std::collections::BTreeMap;
use std::time::Duration;

use zooscape::engine::dotnet_random::DotNetRandom;
use zooscape::engine::game::{cell, Command, Game};
use zooscape::engine::settings::Settings;
use zsbot_az::features::{plane, scalar_names, Encoder, N_SCALARS};
use zsbots::bot::{Bot, BotContext};
use zsbots::bots::Registry;
use zsbots::obs::{animal_guid, Observation};
use zstracker::Tracker;

fn encode(enc: &mut Encoder, g: &Game, me: usize) -> (Vec<f32>, Vec<f32>) {
    let mut p = vec![0.0; enc.plane_len()];
    let mut s = vec![0.0; N_SCALARS];
    enc.prepare(g);
    enc.encode(g, me, &mut p, &mut s);
    (p, s)
}

/// Planes whose value depends on tracker estimates (zookeeper targets). The respawn plane is
/// checked separately: respawn delays are drawn from the hidden RNG (`N(100, 10)` ticks), so
/// the tracker only has an estimate of each tick.
const ESTIMATED_PLANES: [usize; 1] = [plane::CHASER];

/// Scalars that depend on tracker estimates: streaks, directions (inferred from movement),
/// zookeeper targets and retarget counters.
fn estimated_scalar(name: &str) -> bool {
    ["streak", "missed", "dir_", "tgt_", "counter"].iter().any(|k| name.contains(k)) && !name.starts_with("dir_")
}

#[test]
fn crop_wraps_around_the_map() {
    let mut game = Game::new(&Settings::competition(), 7);
    let (w, h) = (game.width(), game.height());
    let r = 5i32;
    let s = (2 * r + 1) as usize;
    let area = s * s;
    let mut enc = Encoder::new(r as usize);
    let mut edge_cells = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let c = (y * w + x) as usize;
            if game.shared.traversable[c] && (x < 3 || y < 3 || x >= w - 3 || y >= h - 3) {
                edge_cells.push((x, y));
            }
        }
    }
    assert!(!edge_cells.is_empty());
    for &(x, y) in edge_cells.iter().step_by((edge_cells.len() / 25).max(1)) {
        game.animals[0].x = x;
        game.animals[0].y = y;
        let (p, _) = encode(&mut enc, &game, 0);
        for cy in 0..s {
            for cx in 0..s {
                let wx = (x + cx as i32 - r).rem_euclid(w);
                let wy = (y + cy as i32 - r).rem_euclid(h);
                let c = (wy * w + wx) as usize;
                let wall = !game.shared.traversable[c];
                assert_eq!(p[plane::WALL * area + cy * s + cx] == 1.0, wall, "wall at crop ({cx},{cy}) for ({x},{y})");
                if !wall {
                    assert_eq!(p[plane::PELLET * area + cy * s + cx] == 1.0, game.cells[c] == cell::PELLET);
                }
            }
        }
    }
    // A move through the map edge is distance 1 (if the map has an opening on its edge).
    let mut through = 0;
    for y in 0..h {
        for (x, nx, dx) in [(0, w - 1, -1i32), (w - 1, 0, 1)] {
            let (a, b) = ((y * w + x) as usize, (y * w + nx) as usize);
            if game.shared.traversable[a] && game.shared.traversable[b] {
                game.animals[0].x = x;
                game.animals[0].y = y;
                let (p, _) = encode(&mut enc, &game, 0);
                let pos = (r as usize) * s + (r + dx) as usize;
                let expect = 1.0 - 1.0 / (2.0 * r as f32);
                assert!((p[plane::MY_DIST * area + pos] - expect).abs() < 1e-6, "wrapped neighbour distance");
                through += 1;
            }
        }
    }
    println!("edge openings checked: {through}");
}

#[test]
fn encoding_is_consistent_under_animal_permutation() {
    let mut game = Game::new(&Settings::competition(), 11);
    for _ in 0..3 {
        game.tick();
    }
    // Distinct scores: the canonical opponent order is then by score alone.
    for (i, a) in game.animals.iter_mut().enumerate() {
        a.score = 1000 - 100 * i as i32;
    }
    if let Some(z) = game.zookeepers.first_mut() {
        z.target = Some(1);
    }
    let mut enc = Encoder::new(5);
    let before: Vec<_> = (0..4).map(|i| encode(&mut enc, &game, i)).collect();
    let mut swapped = game.clone();
    swapped.animals.swap(1, 2);
    for z in swapped.zookeepers.iter_mut() {
        z.target = z.target.map(|t| match t {
            1 => 2,
            2 => 1,
            t => t,
        });
    }
    let after: Vec<_> = (0..4).map(|i| encode(&mut enc, &swapped, i)).collect();
    assert_eq!(before[0], after[0]);
    assert_eq!(before[3], after[3]);
    assert_eq!(before[1], after[2]);
    assert_eq!(before[2], after[1]);
}

#[test]
fn hidden_engine_state_does_not_leak_into_features() {
    let mut game = Game::new(&Settings::competition(), 13);
    let registry = Registry::with_builtins();
    let mut bots: Vec<Box<dyn Bot>> = (0..4).map(|i| registry.make_spec("builtin:greedy", i).unwrap()).collect();
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    for (i, b) in bots.iter_mut().enumerate() {
        b.init(&BotContext { me: ids[i].clone(), tick_ms: 200, settings: Settings::competition() });
    }
    game.tick();
    for _ in 0..300 {
        let obs = Observation::from_game(&game, &ids, &ids);
        for (i, b) in bots.iter_mut().enumerate() {
            if let Some(c) = b.act(&obs, Duration::from_millis(150)) {
                game.enqueue(i, c);
            }
        }
        game.tick();
    }
    let mut enc = Encoder::new(6);
    let before: Vec<_> = (0..4).map(|i| encode(&mut enc, &game, i)).collect();
    let mut g = game.clone();
    g.rng = DotNetRandom::new(987_654);
    g.ticks_until_powerup += 7;
    g.ticks_until_obstacle += 3;
    g.ticks_until_zookeeper += 11;
    g.next_seq += 1000;
    for a in g.animals.iter_mut() {
        a.queue.push_back(Command { action: 1, seq: 5 });
        a.power_ups_used += 3;
        a.ticks_on_spawn += 9;
        a.first_cmd_seq = Some(123);
        if let Some(c) = a.last_cmd.as_mut() {
            c.seq += 77;
        }
    }
    let after: Vec<_> = (0..4).map(|i| encode(&mut enc, &g, i)).collect();
    assert_eq!(before, after, "features changed with hidden state only");
}

/// Greedy games; every animal has its own tracker fed with its observations. At every 4th
/// tick, the features of the tracker root must equal the true-state features on everything
/// observable, and the estimated parts must mostly agree.
#[test]
fn tracker_root_features_match_the_true_state() {
    let names = scalar_names();
    let registry = Registry::with_builtins();
    let mut enc = Encoder::new(5);
    let area = enc.side() * enc.side();
    let mut est_total: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut compared = 0u64;
    // Respawn plane over cells where truth or estimate is non-zero: support agreement, sum of
    // absolute differences, count.
    let mut respawn = (0u64, 0.0f64, 0u64);
    for seed in [21, 22] {
        let settings = Settings::competition();
        let mut game = Game::new(&settings, seed);
        let ids: Vec<String> = (0..4).map(animal_guid).collect();
        let mut bots: Vec<Box<dyn Bot>> = (0..4).map(|i| registry.make_spec("builtin:greedy", seed as u64 * 10 + i).unwrap()).collect();
        let mut trackers: Vec<Tracker> = Vec::new();
        for (i, b) in bots.iter_mut().enumerate() {
            let ctx = BotContext { me: ids[i].clone(), tick_ms: 200, settings: settings.clone() };
            b.init(&ctx);
            trackers.push(Tracker::new(&ctx));
        }
        let mut last: Vec<Option<u8>> = vec![None; 4];
        game.tick();
        while !game.game_over && game.tick < 700 {
            let obs = Observation::from_game(&game, &ids, &ids);
            for i in 0..4 {
                trackers[i].update(&obs, last[i]);
            }
            if game.tick % 4 == 0 {
                for i in 0..4 {
                    let (tp, ts) = encode(&mut enc, &game, i);
                    let root = trackers[i].root();
                    assert_eq!(trackers[i].me(), i);
                    let (rp, rs) = encode(&mut enc, &root, i);
                    for k in 0..area {
                        let (t, r) = (tp[plane::RESPAWN * area + k], rp[plane::RESPAWN * area + k]);
                        if t > 0.0 || r > 0.0 {
                            respawn.0 += ((t > 0.0) == (r > 0.0)) as u64;
                            respawn.1 += (t - r).abs() as f64;
                            respawn.2 += 1;
                        }
                    }
                    for pl in 0..plane::COUNT {
                        if pl == plane::RESPAWN {
                            continue;
                        }
                        let same = (0..area).all(|k| (tp[pl * area + k] - rp[pl * area + k]).abs() < 1e-6);
                        if ESTIMATED_PLANES.contains(&pl) {
                            let e = est_total.entry(format!("plane.{}", plane::NAMES[pl])).or_default();
                            e.0 += same as u64;
                            e.1 += 1;
                        } else {
                            assert!(same, "plane {} differs at tick {} animal {i} seed {seed}", plane::NAMES[pl], game.tick);
                        }
                    }
                    for k in 0..N_SCALARS {
                        let same = (ts[k] - rs[k]).abs() < 1e-6;
                        if estimated_scalar(&names[k]) {
                            let e = est_total.entry(names[k].clone()).or_default();
                            e.0 += same as u64;
                            e.1 += 1;
                        } else {
                            assert!(same, "scalar {} differs at tick {}: truth {} tracker {} (animal {i}, seed {seed})", names[k], game.tick, ts[k], rs[k]);
                        }
                    }
                    compared += 1;
                }
            }
            for (i, b) in bots.iter_mut().enumerate() {
                let c = b.act(&obs, Duration::from_millis(150));
                last[i] = c;
                if let Some(c) = c {
                    game.enqueue(i, c);
                }
            }
            game.tick();
        }
    }
    println!("compared {compared} animal-states; match rate of estimated features:");
    let mut worst = 1.0f64;
    for (name, (same, n)) in &est_total {
        let rate = *same as f64 / *n as f64;
        worst = worst.min(rate);
        println!("  {name:<20} {:.4} ({same}/{n})", rate);
    }
    let support = respawn.0 as f64 / respawn.2.max(1) as f64;
    let mae = respawn.1 / respawn.2.max(1) as f64;
    println!("  respawn plane: support agreement {support:.4}, mean |truth - estimate| {mae:.4} over {} cells", respawn.2);
    assert!(compared > 500);
    // The hidden delay has a standard deviation of 10 ticks (0.1 in plane units) and the
    // plane clamps to 0 exactly where fresh entries sit (~100 ticks ahead), so agreement on
    // the non-zero support is limited to ~85% (measured 0.852, mean error 0.071).
    assert!(respawn.2 > 1000 && support > 0.75 && mae < 0.12, "respawn plane estimate too far off");
    assert!(worst > 0.8, "an estimated feature matches the truth in only {worst:.3} of the states");
}
