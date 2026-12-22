//! Realistic game states for parity checks and benchmarks: games played by the `greedy`
//! builtin on the exact engine, sampled every few ticks.

use std::time::Duration;

use zooscape::engine::game::Game;
use zooscape::engine::settings::Settings;
use zsbot_az::features::{legal_mask, Encoder, N_SCALARS};
use zsbot_az::net::{Net, NetOut, Workspace};
use zsbots::bot::{Bot, BotContext};
use zsbots::bots::Registry;
use zsbots::obs::{animal_guid, Observation};

use crate::queue::OUT_WIDTH;

/// States of `games` greedy games (map seeds `seed`, `seed + 1`, ...), every `every` ticks
/// from tick 1, each game cut at `max_ticks`.
pub fn greedy_states(games: usize, every: usize, max_ticks: i32, seed: i32) -> Vec<Game> {
    let mut settings = Settings::competition();
    settings.max_ticks = settings.max_ticks.min(max_ticks.max(2));
    let every = every.max(1);
    let registry = Registry::with_builtins();
    let mut states = Vec::new();
    for g in 0..games {
        let mut game = Game::new(&settings, seed.wrapping_add(g as i32));
        let n = game.animals.len();
        let ids: Vec<String> = (0..n).map(animal_guid).collect();
        let names: Vec<String> = (0..n).map(|i| format!("greedy{i}")).collect();
        let mut bots: Vec<Box<dyn Bot>> = (0..n)
            .map(|i| {
                let mut b = registry.make_spec("greedy", (seed as u64) << 8 | i as u64).expect("greedy builtin");
                b.init(&BotContext { me: ids[i].clone(), tick_ms: 200, settings: settings.clone() });
                b
            })
            .collect();
        game.tick();
        while !game.game_over {
            if (game.tick as usize - 1).is_multiple_of(every) {
                states.push(game.clone());
            }
            let obs = Observation::from_game(&game, &ids, &names);
            for (i, b) in bots.iter_mut().enumerate() {
                if let Some(c) = b.act(&obs, Duration::from_millis(150)) {
                    game.enqueue(i, c);
                }
            }
            game.tick();
        }
    }
    states
}

/// Encoded inputs of every animal of every state: `(planes [n, P, S, S], scalars [n, 171],
/// legal [n])` flattened, `n = 4 * states`.
pub fn encode_states(states: &[Game], radius: usize) -> (Vec<f32>, Vec<f32>, Vec<u8>) {
    let mut enc = Encoder::new(radius);
    let pl = enc.plane_len();
    let rows: usize = states.iter().map(|g| g.animals.len()).sum();
    let mut planes = vec![0.0f32; rows * pl];
    let mut scalars = vec![0.0f32; rows * N_SCALARS];
    let mut legal = Vec::with_capacity(rows);
    let mut r = 0;
    for game in states {
        enc.prepare(game);
        for i in 0..game.animals.len() {
            enc.encode(game, i, &mut planes[r * pl..(r + 1) * pl], &mut scalars[r * N_SCALARS..(r + 1) * N_SCALARS]);
            legal.push(legal_mask(game, i));
            r += 1;
        }
    }
    (planes, scalars, legal)
}

/// The Rust (CPU) forward pass over `n` rows, as `[n, OUT_WIDTH]` (policy | value | aux), in
/// batches of `batch`.
pub fn rust_forward(net: &Net, planes: &[f32], scalars: &[f32], batch: usize) -> Vec<f32> {
    let pl = net.plane_len();
    let f = net.config.scalars;
    let n = scalars.len() / f;
    assert_eq!(planes.len(), n * pl, "planes do not match the scalars' row count");
    let batch = batch.max(1);
    let mut ws = Workspace::default();
    let mut outs = vec![NetOut::default(); batch];
    let mut flat = vec![0.0f32; n * OUT_WIDTH];
    let mut i = 0;
    while i < n {
        let b = batch.min(n - i);
        net.forward(&mut ws, b, &planes[i * pl..(i + b) * pl], &scalars[i * f..(i + b) * f], &mut outs[..b]);
        for (k, o) in outs[..b].iter().enumerate() {
            write_row(o, &mut flat[(i + k) * OUT_WIDTH..(i + k + 1) * OUT_WIDTH]);
        }
        i += b;
    }
    flat
}

/// `NetOut` -> one `OUT_WIDTH` row.
pub fn write_row(o: &NetOut, row: &mut [f32]) {
    let (p, rest) = row.split_at_mut(o.policy.len());
    let (v, a) = rest.split_at_mut(o.value.len());
    p.copy_from_slice(&o.policy);
    v.copy_from_slice(&o.value);
    a.copy_from_slice(&o.aux);
}
