//! Adversarial review (search and systems lens): batching and thread safety of inference on
//! real encoded game states with the smoke model.
//! `cargo test --release -p zsbot_az --test review_sys_net -- --nocapture`

use std::path::Path;
use std::sync::Arc;

use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;
use zsbot_az::evaluator::{greedy_action, NetEvaluator};
use zsbot_az::features::Encoder;
use zsbot_az::net::{Net, NetOut};
use zsbots::rng::Rng64;

const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../runs/az/smoke/best.safetensors");

/// States of two greedy games (every 7th tick).
fn states() -> Vec<Game> {
    let mut out = Vec::new();
    for seed in [3, 8] {
        let mut game = Game::new(&Settings::competition(), seed);
        let mut enc = Encoder::new(5);
        let mut rng = Rng64::new(seed as u64);
        for t in 0..700 {
            if game.game_over {
                break;
            }
            for i in 0..4 {
                let a = greedy_action(&mut enc, &game, i, &mut rng);
                game.enqueue(i, a as u8 + 1);
            }
            game.tick();
            if t % 7 == 0 {
                out.push(game.clone());
            }
        }
    }
    out
}

fn max_diff(a: &NetOut, b: &NetOut) -> f32 {
    let mut d = 0.0f32;
    for (x, y) in a.policy.iter().chain(&a.value).chain(&a.aux).zip(b.policy.iter().chain(&b.value).chain(&b.aux)) {
        d = d.max((x - y).abs());
    }
    d
}

/// Defect suspected: a sample's output depends on its batch (batch 4 in the search vs batch 1)
/// or on what the reused workspace held before (alternating batch sizes).
#[test]
fn batch_of_four_equals_four_single_evaluations_on_real_states() {
    if !Path::new(MODEL).exists() {
        eprintln!("skipped: no model");
        return;
    }
    let net = Arc::new(Net::load(Path::new(MODEL)).unwrap());
    let mut batched = NetEvaluator::new(net.clone());
    let mut single = NetEvaluator::new(net.clone());
    let mut worst = 0.0f32;
    let sts = states();
    let subsets: [&[usize]; 4] = [&[0, 1, 2, 3], &[2], &[3, 0, 1], &[1, 3]];
    for (n, g) in sts.iter().enumerate() {
        let animals = subsets[n % 4];
        let outs: Vec<NetOut> = batched.forward(g, animals).to_vec();
        for (k, &i) in animals.iter().enumerate() {
            let one = single.forward(g, &[i])[0];
            worst = worst.max(max_diff(&outs[k], &one));
        }
    }
    println!("{} states, max |batched - single| = {worst:e}", sts.len());
    assert!(worst <= 1e-6, "batched and single evaluations differ by {worst}");
}

/// Defect suspected: shared weights (`Arc<Net>`) or global state make concurrent evaluation
/// differ from single-threaded evaluation.
#[test]
fn concurrent_evaluators_sharing_one_net_agree_with_a_single_thread() {
    if !Path::new(MODEL).exists() {
        eprintln!("skipped: no model");
        return;
    }
    let net = Arc::new(Net::load(Path::new(MODEL)).unwrap());
    let sts = Arc::new(states());
    let all = [0usize, 1, 2, 3];
    let reference: Vec<Vec<NetOut>> = {
        let mut ev = NetEvaluator::new(net.clone());
        sts.iter().map(|g| ev.forward(g, &all).to_vec()).collect()
    };
    let handles: Vec<_> = (0..3)
        .map(|t| {
            let (net, sts) = (net.clone(), sts.clone());
            std::thread::spawn(move || {
                let mut ev = NetEvaluator::new(net);
                let mut out = Vec::new();
                for rep in 0..3 {
                    for k in 0..sts.len() {
                        let idx = (k * (t + 1) + rep) % sts.len();
                        out.push((idx, ev.forward(&sts[idx], &all).to_vec()));
                    }
                }
                out
            })
        })
        .collect();
    let mut checked = 0;
    for h in handles {
        for (idx, outs) in h.join().unwrap() {
            for k in 0..4 {
                assert_eq!(outs[k], reference[idx][k], "state {idx} animal {k} differs across threads");
            }
            checked += 1;
        }
    }
    println!("{checked} concurrent evaluations identical to the single-threaded ones");
}
