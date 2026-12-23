//! The network as a search [`Evaluator`]: features ([`Encoder`]) + forward pass ([`Net`]), plus
//! the cheap greedy policy for animals that do not search.

use std::sync::Arc;

use zooscape::engine::game::Game;
use zsbots::rng::Rng64;

use crate::features::{legal_mask, Encoder, DXY, N_SCALARS};
use crate::net::{Net, NetOut, Workspace};
use crate::search::{Eval, Evaluator, MAX_ANIMALS};

pub struct NetEvaluator {
    pub net: Arc<Net>,
    pub enc: Encoder,
    ws: Workspace,
    planes: Vec<f32>,
    scalars: Vec<f32>,
    outs: Vec<NetOut>,
    /// Raw outputs of the last evaluation, by position in the `animals` argument.
    pub last: Vec<NetOut>,
    pub calls: u64,
}

impl NetEvaluator {
    pub fn new(net: Arc<Net>) -> NetEvaluator {
        let enc = Encoder::new(net.config.radius);
        let pl = enc.plane_len();
        NetEvaluator {
            net,
            enc,
            ws: Workspace::default(),
            planes: vec![0.0; MAX_ANIMALS * pl],
            scalars: vec![0.0; MAX_ANIMALS * N_SCALARS],
            outs: vec![NetOut::default(); MAX_ANIMALS],
            last: vec![NetOut::default(); MAX_ANIMALS],
            calls: 0,
        }
    }

    /// Encodes and evaluates `animals` of `game` (raw network outputs).
    pub fn forward(&mut self, game: &Game, animals: &[usize]) -> &[NetOut] {
        let pl = self.enc.plane_len();
        let n = animals.len();
        self.enc.prepare(game);
        for (k, &i) in animals.iter().enumerate() {
            self.enc.encode(game, i, &mut self.planes[k * pl..(k + 1) * pl], &mut self.scalars[k * N_SCALARS..(k + 1) * N_SCALARS]);
        }
        self.net.forward(&mut self.ws, n, &self.planes[..n * pl], &self.scalars[..n * N_SCALARS], &mut self.outs[..n]);
        self.calls += 1;
        self.last[..n].copy_from_slice(&self.outs[..n]);
        &self.outs[..n]
    }
}

impl Evaluator for NetEvaluator {
    fn evaluate(&mut self, game: &Game, animals: &[usize], out: &mut [Eval]) {
        self.forward(game, animals);
        for (k, &i) in animals.iter().enumerate() {
            let legal = legal_mask(game, i);
            out[k] = Eval { prior: self.outs[k].priors(legal), value: self.outs[k].utility(), ret: self.outs[k].ret() };
        }
    }

    fn fixed_action(&mut self, game: &Game, animal: usize, rng: &mut Rng64) -> usize {
        greedy_action(&mut self.enc, game, animal, rng)
    }
}

/// Greedy: towards the nearest pellet/power-up (shortest path), avoiding cells next to a
/// zookeeper when a safer move exists; keeps its direction among equal choices.
pub fn greedy_action(enc: &mut Encoder, game: &Game, animal: usize, rng: &mut Rng64) -> usize {
    let legal = legal_mask(game, animal) & 0xf;
    let a = &game.animals[animal];
    let (w, h) = (game.width(), game.height());
    let mut safe = 0u8;
    for (d, &(dx, dy)) in DXY.iter().enumerate() {
        if legal & (1 << d) == 0 {
            continue;
        }
        let (x, y) = ((a.x + dx).rem_euclid(w), (a.y + dy).rem_euclid(h));
        if game.zookeepers.iter().all(|z| (z.x - x).abs() + (z.y - y).abs() > 1) {
            safe |= 1 << d;
        }
    }
    let allowed = if safe != 0 { safe } else { legal };
    let target = enc.nearest_target_moves(game, animal) & allowed;
    let pick = if target != 0 { target } else { allowed };
    if pick == 0 {
        return 0;
    }
    if (1..=4).contains(&a.dir) && pick & (1 << (a.dir - 1)) != 0 {
        return (a.dir - 1) as usize;
    }
    let moves: Vec<usize> = (0..4).filter(|d| pick & (1 << d) != 0).collect();
    moves[rng.below(moves.len() as u64) as usize]
}
