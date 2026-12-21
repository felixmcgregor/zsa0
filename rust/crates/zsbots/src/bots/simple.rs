//! `idle` (never sends anything) and `slow` (another bot behind an artificial delay, to exercise
//! the arena's timing model).

use crate::bot::{Bot, BotContext};
use crate::obs::Observation;
use crate::rng::Rng64;
use std::time::Duration;
use zooscape::engine::game::Game;

/// Never sends a command; the animal stays in its cage all game.
pub struct Idle;

impl Bot for Idle {
    fn name(&self) -> String {
        "idle".to_string()
    }

    fn init(&mut self, _ctx: &BotContext) {}

    fn act(&mut self, _obs: &Observation, _budget: Duration) -> Option<u8> {
        None
    }
}

/// Delegates to `base` after sleeping `ms` (plus `first_ms` on the very first state, plus a
/// uniform `0..=jitter` ms).
pub struct Slow {
    base: Box<dyn Bot>,
    ms: u64,
    first_ms: u64,
    jitter: u64,
    first: bool,
    rng: Rng64,
}

impl Slow {
    pub fn new(base: Box<dyn Bot>, ms: u64, first_ms: u64, jitter: u64, seed: u64) -> Slow {
        Slow {
            base,
            ms,
            first_ms,
            jitter,
            first: true,
            rng: Rng64::new(seed ^ 0x5157),
        }
    }

    fn delay(&mut self) {
        let mut ms = self.ms;
        if std::mem::take(&mut self.first) {
            ms += self.first_ms;
        }
        if self.jitter > 0 {
            ms += self.rng.below(self.jitter + 1);
        }
        if ms > 0 {
            std::thread::sleep(Duration::from_millis(ms));
        }
    }
}

impl Bot for Slow {
    fn name(&self) -> String {
        format!("slow-{}", self.base.name())
    }

    fn init(&mut self, ctx: &BotContext) {
        self.base.init(ctx);
    }

    fn act(&mut self, obs: &Observation, budget: Duration) -> Option<u8> {
        self.delay();
        self.base.act(obs, budget)
    }

    fn act_with_truth(&mut self, obs: &Observation, truth: &Game, budget: Duration) -> Option<u8> {
        self.delay();
        self.base.act_with_truth(obs, truth, budget)
    }

    fn note(&self) -> Option<String> {
        self.base.note()
    }
}
