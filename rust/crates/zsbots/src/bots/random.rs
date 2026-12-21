//! `random`: a uniformly random legal direction every tick.

use super::grid::{enterable, step_wrapped, DIRECTIONS};
use crate::bot::{Bot, BotContext};
use crate::obs::Observation;
use crate::rng::Rng64;
use std::time::Duration;

pub struct RandomBot {
    me: String,
    rng: Rng64,
    note: Option<String>,
}

impl RandomBot {
    pub fn new(seed: u64) -> RandomBot {
        RandomBot {
            me: String::new(),
            rng: Rng64::new(seed),
            note: None,
        }
    }
}

impl Bot for RandomBot {
    fn name(&self) -> String {
        "random".to_string()
    }

    fn init(&mut self, ctx: &BotContext) {
        self.me = ctx.me.clone();
    }

    fn act(&mut self, obs: &Observation, _budget: Duration) -> Option<u8> {
        let me = obs.animal(&self.me)?;
        let legal: Vec<u8> = DIRECTIONS
            .into_iter()
            .filter(|&d| {
                let (x, y) = step_wrapped(obs, me.x, me.y, d);
                enterable(obs, x, y)
            })
            .collect();
        if legal.is_empty() {
            self.note = Some("boxed in".to_string());
            return None;
        }
        let choice = legal[self.rng.below(legal.len() as u64) as usize];
        self.note = None;
        Some(choice)
    }

    fn note(&self) -> Option<String> {
        self.note.clone()
    }
}
