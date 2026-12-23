//! Adversarial review, learning-correctness lens (az-review-ml): train/play parity of the
//! network inputs and hidden-information effects on the policy targets.
//!
//! * `tracker_features_match_truth_with_az_commands`: `tests/encoder.rs` checks tracker-root
//!   features against the true state in greedy games, where every command is explicit. AZ
//!   self-play and `AzBot` send *nothing* to continue (`search::command_for`, ~70% of replies
//!   in the gate games) and use items, so the tracker's own-queue model is exercised
//!   differently. Same comparison over full games with the AZ command mapping, as self-play
//!   records it (tracker fed with the command actually sent).
//! * `selfplay_targets_vs_tracker_root_targets` (measurement): self-play searches from the
//!   true state (zookeeper targets, streaks, spawn timers and respawn ticks known), play
//!   searches from the tracker root. With the trained smoke net
//!   (`runs/az/smoke/best.safetensors`, skipped if absent), how far apart are the visit
//!   distributions of the two roots, against the search's own run-to-run noise?
//! * `policy_target_composition` (fails while the defect exists): with the smoke net at the
//!   smoke (32) and default (64) full-search sizes, the self-play root noise (alpha 0.5, frac
//!   0.25, no policy-target pruning) moves the visit target further than the search moves it
//!   away from the prior, i.e. the policy targets are mostly prior + noise.
//! * `azbot_root_inputs_equal_selfplay_recording_path`: `AzBot` (policy mode) and the
//!   self-play recording path (tracker fed with the command sent, root, net) agree on the
//!   action, prior and value at every tick of full games.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use zooscape::engine::dotnet_random::DotNetRandom;
use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;
use zsbot_az::evaluator::{greedy_action, NetEvaluator};
use zsbot_az::features::{plane, scalar_names, Encoder, N_SCALARS, USE};
use zsbot_az::net::Net;
use zsbot_az::search::{command_for, Search, SearchConfig};
use zsbots::bot::BotContext;
use zsbots::obs::{animal_guid, Observation};
use zsbots::rng::Rng64;
use zstracker::Tracker;

fn encode(enc: &mut Encoder, g: &Game, me: usize) -> (Vec<f32>, Vec<f32>) {
    let mut p = vec![0.0; enc.plane_len()];
    let mut s = vec![0.0; N_SCALARS];
    enc.prepare(g);
    enc.encode(g, me, &mut p, &mut s);
    (p, s)
}

/// Same classification as `tests/encoder.rs`.
fn estimated_scalar(name: &str) -> bool {
    ["streak", "missed", "dir_", "tgt_", "counter"].iter().any(|k| name.contains(k)) && !name.starts_with("dir_")
}

#[test]
fn tracker_features_match_truth_with_az_commands() {
    let names = scalar_names();
    let mut enc = Encoder::new(5);
    let area = enc.side() * enc.side();
    let mut est: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut exact_bad: BTreeMap<String, u64> = BTreeMap::new();
    let (mut compared, mut nothing_sent, mut sent, mut uses) = (0u64, 0u64, 0u64, 0u64);
    let mut respawn = (0u64, 0.0f64, 0u64);
    let mut diag_restarts = 0u64;
    for seed in [41, 42, 43] {
        let settings = Settings::competition();
        let mut game = Game::new(&settings, seed);
        let ids: Vec<String> = (0..4).map(animal_guid).collect();
        let mut trackers: Vec<Tracker> = (0..4).map(|i| Tracker::new(&BotContext { me: ids[i].clone(), tick_ms: 200, settings: settings.clone() })).collect();
        let mut genc = Encoder::new(5);
        let mut rng = Rng64::new(seed as u64);
        let mut last: Vec<Option<u8>> = vec![None; 4];
        let mut order: Vec<usize> = (0..4).collect();
        game.tick();
        while !game.game_over {
            let obs = Observation::from_game(&game, &ids, &ids);
            for i in 0..4 {
                trackers[i].update(&obs, last[i]);
            }
            if game.tick % 3 == 0 {
                for i in 0..4 {
                    assert_eq!(trackers[i].me(), i);
                    let (tp, ts) = encode(&mut enc, &game, i);
                    let root = trackers[i].root();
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
                        if pl == plane::CHASER {
                            let e = est.entry("plane.chaser".into()).or_default();
                            e.0 += same as u64;
                            e.1 += 1;
                        } else if !same {
                            *exact_bad.entry(format!("plane.{}", plane::NAMES[pl])).or_default() += 1;
                        }
                    }
                    for k in 0..N_SCALARS {
                        if names[k] == "pu.eta" || names[k] == "pu.soon" {
                            continue; // a hidden countdown: `encoder.rs` checks the estimate's error
                        }
                        let same = (ts[k] - rs[k]).abs() < 1e-6;
                        if estimated_scalar(&names[k]) {
                            let e = est.entry(names[k].clone()).or_default();
                            e.0 += same as u64;
                            e.1 += 1;
                        } else if !same {
                            *exact_bad.entry(names[k].clone()).or_default() += 1;
                        }
                    }
                    compared += 1;
                }
            }
            // AZ command mapping (as self-play): greedy-ish moves with some noise, items used
            // sometimes, "continue" sent as nothing.
            let mut cmds = vec![None; 4];
            for i in 0..4 {
                let a = if game.animals[i].held.is_some() && rng.next_f64() < 0.2 {
                    uses += 1;
                    USE
                } else if rng.next_f64() < 0.1 {
                    let legal = zsbot_az::features::legal_mask(&game, i) & 0xf;
                    let m: Vec<usize> = (0..4).filter(|a| legal & (1 << a) != 0).collect();
                    m[rng.below(m.len() as u64) as usize]
                } else {
                    greedy_action(&mut genc, &game, i, &mut rng)
                };
                cmds[i] = command_for(&game, i, a);
                if cmds[i].is_none() {
                    nothing_sent += 1;
                } else {
                    sent += 1;
                }
            }
            rng.shuffle(&mut order);
            for &i in &order {
                if let Some(c) = cmds[i] {
                    game.enqueue(i, c);
                }
            }
            game.tick();
            last = cmds;
        }
        for t in &trackers {
            let d = t.diagnostics();
            diag_restarts += d["restarts"].as_u64().unwrap_or(0) + d["panics"].as_u64().unwrap_or(0) + d["resyncs"].as_u64().unwrap_or(0);
        }
    }
    println!("compared {compared} animal-states; commands: {sent} sent, {nothing_sent} nothing (continue), {uses} UseItem; tracker restarts+panics+resyncs {diag_restarts}");
    let mut worst = (1.0f64, String::new());
    for (name, (same, n)) in &est {
        let rate = *same as f64 / *n as f64;
        if rate < 0.9999 {
            println!("  estimated {name:<20} {rate:.4} ({same}/{n})");
        }
        if rate < worst.0 {
            worst = (rate, name.clone());
        }
    }
    println!(
        "  respawn plane: support agreement {:.4}, mean |truth - estimate| {:.4} over {} cells",
        respawn.0 as f64 / respawn.2.max(1) as f64,
        respawn.1 / respawn.2.max(1) as f64,
        respawn.2
    );
    println!("  observable inputs that differ: {exact_bad:?}; worst estimated: {worst:?}");
    assert!(exact_bad.is_empty(), "observable inputs differ between tracker root and truth: {exact_bad:?}");
    assert!(worst.0 > 0.95, "estimated input {} matches the truth in only {:.3} of states", worst.1, worst.0);
}

/// Measurement: what the self-play policy targets are made of, with the smoke net. For each
/// animal position (>= 2 legal actions) of a self-play-like game: the net's prior, the visit
/// distribution without noise (two seeds) and with the self-play Dirichlet noise
/// (alpha 0.5, frac 0.25), at the smoke (32) and default (64) full-search sizes.
#[test]
fn policy_target_composition() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../runs/az/smoke/best.safetensors");
    if !path.exists() {
        println!("skipped: {} not found", path.display());
        return;
    }
    let net = Arc::new(Net::load(&path).expect("smoke net"));
    let mut ev = NetEvaluator::new(net);
    let mut play = Search::new(SearchConfig { sims: 8, ..SearchConfig::default() }, 2);
    let mut verdicts = Vec::new();
    for sims in [32usize, 64] {
        let quiet = SearchConfig { sims, ..SearchConfig::default() };
        let noisy = SearchConfig { sims, dirichlet_alpha: 0.5, dirichlet_frac: 0.25, ..SearchConfig::default() };
        let mut sq = Search::new(quiet, 1);
        let mut sn = Search::new(noisy, 1);
        let (mut n, mut tv_prior, mut tv_seed, mut tv_noise, mut overturn, mut low_mass_q, mut low_mass_n) = (0u64, 0.0, 0.0, 0.0, 0u64, 0.0, 0.0);
        let mut prior_max = 0.0;
        let mut game = Game::new(&Settings::competition(), 71);
        let mut rng = Rng64::new(sims as u64);
        let mut order: Vec<usize> = (0..4).collect();
        let all = [0usize, 1, 2, 3];
        game.tick();
        while !game.game_over && game.tick < 1200 {
            if game.tick >= 20 && game.tick % 12 == 0 {
                let mut root = game.clone();
                root.rng = DotNetRandom::new(rng.next_u64() as i32);
                let s1 = rng.next_u64();
                sq.reseed(s1);
                let a = sq.run(&root, &all, &mut ev, false);
                sq.reseed(rng.next_u64());
                let b = sq.run(&root, &all, &mut ev, false);
                sn.reseed(s1);
                let c = sn.run(&root, &all, &mut ev, true);
                for i in 0..4 {
                    let legal = a.roots[i].legal;
                    if legal.count_ones() < 2 {
                        continue;
                    }
                    let raw = a.roots[i].prior;
                    let sum: f32 = (0..5).filter(|&k| legal & (1 << k) != 0).map(|k| raw[k]).sum();
                    let mut p = [0.0f32; 5];
                    for k in 0..5 {
                        if legal & (1 << k) != 0 {
                            p[k] = raw[k] / sum.max(1e-9);
                        }
                    }
                    // `vc` is what self-play records for the noised search (az-fix: it records
                    // the pruned visits, `selfplay::policy_target`; this was the raw
                    // `c.roots[i].policy()` when the defect was found).
                    let c_puct = SearchConfig::default().c_puct;
                    let (va, vb, vc) = (a.roots[i].policy(), b.roots[i].policy(), zsbot_az::selfplay::policy_target(&c.roots[i], true, c_puct));
                    n += 1;
                    tv_prior += tv(&p, &va);
                    tv_seed += tv(&va, &vb);
                    tv_noise += tv(&va, &vc);
                    overturn += (argmax(&va) != argmax(&p)) as u64;
                    prior_max += p.iter().copied().fold(0.0f32, f32::max) as f64;
                    for k in 0..5 {
                        if legal & (1 << k) != 0 && p[k] < 0.05 {
                            low_mass_q += va[k] as f64;
                            low_mass_n += vc[k] as f64;
                        }
                    }
                }
            }
            let mut root = game.clone();
            root.rng = DotNetRandom::new(rng.next_u64() as i32);
            let r = play.run(&root, &all, &mut ev, false);
            let mut cmds = vec![None; 4];
            for i in 0..4 {
                cmds[i] = command_for(&game, i, r.roots[i].sample(0.3, &mut rng));
            }
            rng.shuffle(&mut order);
            for &i in &order {
                if let Some(c) = cmds[i] {
                    game.enqueue(i, c);
                }
            }
            game.tick();
        }
        let nf = n.max(1) as f64;
        println!(
            "{sims} sims, {n} positions: mean max prior {:.3}; TV(prior, visits) {:.3}; search overturns the prior's argmax in {:.1}%; TV(visits, visits other seed) {:.3}; TV(visits, visits with self-play noise) {:.3}; target mass on actions with prior < 0.05: {:.4} without noise, {:.4} with noise",
            prior_max / nf,
            tv_prior / nf,
            100.0 * overturn as f64 / nf,
            tv_seed / nf,
            tv_noise / nf,
            low_mass_q / nf,
            low_mass_n / nf
        );
        assert!(n > 100);
        verdicts.push((sims, tv_prior / nf, tv_noise / nf));
    }
    // The defect under test: the self-play target moves further from the search's own result
    // because of root noise than the search moves it from the prior (no target pruning).
    for (sims, by_search, by_noise) in verdicts {
        assert!(
            by_noise <= by_search,
            "{sims} sims: root noise moves the policy target by TV {by_noise:.3}, the search itself only by {by_search:.3}"
        );
    }
}

/// `AzBot` (policy mode) against the self-play recording path on the same observation
/// stream: tracker fed with the command actually sent, root encoded, net evaluated. The bot's
/// note prints the chosen action, its prior and the root value; all must agree at every tick.
#[test]
fn azbot_root_inputs_equal_selfplay_recording_path() {
    use std::time::Duration;
    use zsbot_az::bot::{AzBot, AzParams};
    use zsbot_az::features::{legal_mask, ACTION_NAMES};
    use zsbot_az::search::OppModel;
    use zsbots::bot::Bot;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../runs/az/smoke/best.safetensors");
    if !path.exists() {
        println!("skipped: {} not found", path.display());
        return;
    }
    let params = AzParams {
        model: path.to_string_lossy().into_owned(),
        ms: 150,
        sims: 0,
        c_puct: 1.5,
        fpu: 0.2,
        max_depth: 64,
        points_w: 0.0,
        place_w: 1.0,
        prior_temp: 1.0,
        reroll: false,
        fpu_visits: 1.0,
        opp: OppModel::Decoupled,
        safety_ms: 10,
        temperature: 0.0,
        truth: false,
        policy_only: true,
        seed: 1,
        time_cap: false, // az-fix: field added with the fixed-work `sims` semantics
    };
    let net = Arc::new(Net::load(&path).unwrap());
    let mut ev = NetEvaluator::new(net);
    let settings = Settings::competition();
    let ids: Vec<String> = (0..4).map(animal_guid).collect();
    let (mut ticks, mut differ) = (0usize, 0usize);
    for (seed, me) in [(81, 0usize), (82, 2)] {
        let mut game = Game::new(&settings, seed);
        let ctx = BotContext { me: ids[me].clone(), tick_ms: 200, settings: settings.clone() };
        let mut bot = AzBot::new(params.clone());
        bot.init(&ctx);
        let mut tracker = Tracker::new(&ctx);
        let mut last: Option<u8> = None;
        let mut genc = Encoder::new(5);
        let mut rng = Rng64::new(seed as u64);
        game.tick();
        while !game.game_over {
            let obs = Observation::from_game(&game, &ids, &ids);
            let cmd = bot.act(&obs, Duration::from_millis(150));
            let note = bot.note().unwrap_or_default();
            // The self-play recording path.
            tracker.update(&obs, last);
            let root = tracker.root();
            let i = tracker.me();
            let out = ev.forward(&root, &[i])[0];
            let legal = legal_mask(&root, i);
            let pri = out.priors(legal);
            let a = (0..5).filter(|&k| legal & (1 << k) != 0).max_by(|&x, &y| pri[x].total_cmp(&pri[y])).unwrap();
            let mine = format!("az-policy {} p{:.2} v{:+.2}", ACTION_NAMES[a], pri[a], out.utility());
            ticks += 1;
            if !note.starts_with(&mine) || cmd != command_for(&root, i, a) {
                differ += 1;
                if differ <= 5 {
                    println!("tick {}: bot '{note}' vs recording path '{mine}'", game.tick);
                }
            }
            last = cmd;
            for j in 0..4 {
                let c = if j == me { cmd } else { command_for(&game, j, greedy_action(&mut genc, &game, j, &mut rng)) };
                if let Some(c) = c {
                    game.enqueue(j, c);
                }
            }
            game.tick();
        }
    }
    println!("{ticks} ticks compared, {differ} differ");
    assert_eq!(differ, 0);
}

fn tv(a: &[f32; 5], b: &[f32; 5]) -> f64 {
    0.5 * a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).sum::<f64>()
}

fn argmax(p: &[f32; 5]) -> usize {
    (0..5).max_by(|&x, &y| p[x].total_cmp(&p[y])).unwrap()
}

#[test]
fn selfplay_targets_vs_tracker_root_targets() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../runs/az/smoke/best.safetensors");
    if !path.exists() {
        println!("skipped: {} not found", path.display());
        return;
    }
    let net = Arc::new(Net::load(&path).expect("smoke net"));
    let mut ev = NetEvaluator::new(net);
    let sims = 64;
    let cfg = SearchConfig { sims, ..SearchConfig::default() };
    let mut search = Search::new(cfg.clone(), 1);
    let mut play = Search::new(SearchConfig { sims: 8, ..SearchConfig::default() }, 2);
    let (mut n, mut tv_noise, mut tv_hidden, mut agree_noise, mut agree_hidden) = (0u64, 0.0f64, 0.0f64, 0u64, 0u64);
    let mut big_hidden = 0u64;
    for seed in [61, 62] {
        let settings = Settings::competition();
        let mut game = Game::new(&settings, seed);
        let ids: Vec<String> = (0..4).map(animal_guid).collect();
        let mut trackers: Vec<Tracker> = (0..4).map(|i| Tracker::new(&BotContext { me: ids[i].clone(), tick_ms: 200, settings: settings.clone() })).collect();
        let mut rng = Rng64::new(seed as u64 * 3);
        let mut last: Vec<Option<u8>> = vec![None; 4];
        let mut order: Vec<usize> = (0..4).collect();
        let all = [0usize, 1, 2, 3];
        game.tick();
        while !game.game_over {
            let obs = Observation::from_game(&game, &ids, &ids);
            for i in 0..4 {
                trackers[i].update(&obs, last[i]);
            }
            if game.tick >= 20 && game.tick % 16 == 0 {
                let s1 = rng.next_u64();
                let s2 = rng.next_u64();
                let mut truth = game.clone();
                truth.rng = DotNetRandom::new(s1 as i32);
                search.reseed(s1);
                let a = search.run(&truth, &all, &mut ev, false);
                let mut truth2 = game.clone();
                truth2.rng = DotNetRandom::new(s2 as i32);
                search.reseed(s2);
                let b = search.run(&truth2, &all, &mut ev, false);
                for i in 0..4 {
                    let mut tr = trackers[i].root();
                    tr.rng = DotNetRandom::new(s1 as i32);
                    search.reseed(s1);
                    let c = search.run(&tr, &all, &mut ev, false);
                    let (pa, pb, pc) = (a.roots[i].policy(), b.roots[i].policy(), c.roots[i].policy());
                    if a.roots[i].legal.count_ones() < 2 {
                        continue;
                    }
                    n += 1;
                    tv_noise += tv(&pa, &pb);
                    let h = tv(&pa, &pc);
                    tv_hidden += h;
                    big_hidden += (h > 0.5) as u64;
                    agree_noise += (argmax(&pa) == argmax(&pb)) as u64;
                    agree_hidden += (argmax(&pa) == argmax(&pc)) as u64;
                }
            }
            // Self-play-like moves: a fast search from the true state, temperature 0.3.
            let mut root = game.clone();
            root.rng = DotNetRandom::new(rng.next_u64() as i32);
            let r = play.run(&root, &all, &mut ev, false);
            let mut cmds = vec![None; 4];
            for i in 0..4 {
                let act = r.roots[i].sample(0.3, &mut rng);
                cmds[i] = command_for(&game, i, act);
            }
            rng.shuffle(&mut order);
            for &i in &order {
                if let Some(c) = cmds[i] {
                    game.enqueue(i, c);
                }
            }
            game.tick();
            last = cmds;
        }
    }
    let nf = n.max(1) as f64;
    println!(
        "{n} animal-positions with >= 2 legal actions, {sims} sims: mean TV true-vs-true(other seed) {:.3}, true-vs-tracker {:.3}; argmax agreement {:.3} vs {:.3}; TV > 0.5 true-vs-tracker in {:.1}%",
        tv_noise / nf,
        tv_hidden / nf,
        agree_noise as f64 / nf,
        agree_hidden as f64 / nf,
        100.0 * big_hidden as f64 / nf
    );
    assert!(n > 100);
}
