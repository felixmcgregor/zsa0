//! [`BatchedEvaluator`]: the search evaluator whose network runs elsewhere (a Python batcher,
//! on a GPU or the CPU), through an [`EvalQueue`].
//!
//! It is `zsbot_az::evaluator::NetEvaluator` with the forward pass replaced by a queue round
//! trip: the same [`Encoder`] fills the same `[animals, P, S, S]` / `[animals, 210]` layout on
//! the game thread, and the raw outputs come back as [`NetOut`] and become [`Eval`]s through the
//! same `NetOut::priors(legal)` (softmax over the legal actions) and `NetOut::utility()`
//! (expected placement utility). The animals that do not search use the same greedy policy.
//!
//! `Evaluator::evaluate` has no error channel, so when the queue is shut down (Ctrl-C, a
//! Python exception) or the request is failed, `evaluate` unwinds with the reason as
//! the payload (`std::panic::resume_unwind`, so no panic message is printed). Drivers and
//! `zsbot_az::selfplay::run_with` catch it with `catch_unwind`; a game in progress is abandoned (self-play writes no shard for it).

use zooscape::engine::game::Game;
use zsbot_az::evaluator::greedy_action;
use zsbot_az::features::{legal_mask, Encoder, N_SCALARS};
use zsbot_az::net::NetOut;
use zsbot_az::search::{Eval, Evaluator, MAX_ANIMALS};
use zsbots::rng::Rng64;

use crate::queue::{Client, QueueError};

/// A readable message for any caught panic payload.
pub fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        return (*s).to_string();
    }
    if let Some(s) = payload.downcast_ref::<String>() {
        return s.clone();
    }
    "panic".to_string()
}

pub struct BatchedEvaluator {
    client: Client,
    pub enc: Encoder,
    /// Raw outputs of the last evaluation, by position in the `animals` argument.
    pub last: Vec<NetOut>,
    pub calls: u64,
}

impl BatchedEvaluator {
    /// An evaluator for a network of crop radius `radius`, which must be the queue's.
    pub fn new(client: Client, radius: usize) -> BatchedEvaluator {
        let enc = Encoder::new(radius);
        assert_eq!(enc.plane_len(), client.queue().plane_len, "network radius {radius} does not match the queue's input size");
        BatchedEvaluator { client, enc, last: vec![NetOut::default(); MAX_ANIMALS], calls: 0 }
    }

    /// Encodes `animals` of `game` exactly as `NetEvaluator::forward` does and evaluates them
    /// through the queue (blocking). Raw network outputs, by position in `animals`.
    pub fn forward(&mut self, game: &Game, animals: &[usize]) -> Result<&[NetOut], QueueError> {
        let pl = self.enc.plane_len();
        let n = animals.len();
        self.enc.prepare(game);
        {
            let (planes, scalars) = self.client.buffers_mut();
            for (k, &i) in animals.iter().enumerate() {
                self.enc.encode(game, i, &mut planes[k * pl..(k + 1) * pl], &mut scalars[k * N_SCALARS..(k + 1) * N_SCALARS]);
            }
        }
        let outs = self.client.eval(n)?;
        self.last[..n].copy_from_slice(outs);
        self.calls += 1;
        Ok(&self.last[..n])
    }
}

impl Evaluator for BatchedEvaluator {
    fn evaluate(&mut self, game: &Game, animals: &[usize], out: &mut [Eval]) {
        if let Err(e) = self.forward(game, animals) {
            std::panic::resume_unwind(Box::new(e.to_string()));
        }
        for (k, &i) in animals.iter().enumerate() {
            let legal = legal_mask(game, i);
            out[k] = Eval { prior: self.last[k].priors(legal), value: self.last[k].utility(), ret: self.last[k].ret() };
        }
    }

    fn fixed_action(&mut self, game: &Game, animal: usize, rng: &mut Rng64) -> usize {
        greedy_action(&mut self.enc, game, animal, rng)
    }
}
