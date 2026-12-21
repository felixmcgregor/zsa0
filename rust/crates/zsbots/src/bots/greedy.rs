//! `greedy`: breadth-first search to the nearest pellet, power pellet or power-up (wrapping
//! through the map edges like animals do), using a held power-up immediately, and never stepping
//! onto a cell within `avoid` (default 1) of a zookeeper when a safer first step exists.
//!
//! Zookeepers move after animals within a tick, so a cell next to a zookeeper can be entered by
//! the zookeeper in the same tick: `avoid = 1` keeps the animal at distance >= 2 after its move.

use super::grid::{enterable, manhattan, nearest_zookeeper, step_wrapped, DIRECTIONS};
use crate::bot::{action, Bot, BotContext};
use crate::obs::Observation;
use std::collections::VecDeque;
use std::time::Duration;
use zooscape::engine::game::cell;

pub struct Greedy {
    me: String,
    avoid: i32,
    use_items: bool,
    note: Option<String>,
    // BFS scratch, reused between ticks.
    first_move: Vec<u8>,
    queue: VecDeque<(i32, i32)>,
}

const UNSEEN: u8 = 0;

impl Greedy {
    pub fn new(avoid: i32, use_items: bool) -> Greedy {
        Greedy {
            me: String::new(),
            avoid,
            use_items,
            note: None,
            first_move: Vec::new(),
            queue: VecDeque::new(),
        }
    }

    fn is_target(contents: u8, holding: bool) -> bool {
        match contents {
            cell::PELLET | cell::POWER_PELLET => true,
            cell::CHAMELEON_CLOAK | cell::SCAVENGER | cell::BIG_MOOSE_JUICE => !holding,
            _ => false,
        }
    }
}

impl Bot for Greedy {
    fn name(&self) -> String {
        "greedy".to_string()
    }

    fn init(&mut self, ctx: &BotContext) {
        self.me = ctx.me.clone();
    }

    fn act(&mut self, obs: &Observation, _budget: Duration) -> Option<u8> {
        let me = obs.animal(&self.me)?;
        if self.use_items && me.held.is_some() {
            self.note = Some("use item".to_string());
            return Some(action::USE_ITEM);
        }
        let holding = me.held.is_some();
        let start = (me.x, me.y);
        let avoid = self.avoid;
        let safe = |p: (i32, i32)| {
            obs.zookeepers
                .iter()
                .all(|z| manhattan(p, (z.x, z.y)) > avoid)
        };

        // First steps: enterable neighbours, the unsafe ones only if nothing else is left.
        let mut steps: Vec<(u8, (i32, i32))> = DIRECTIONS
            .into_iter()
            .map(|d| (d, step_wrapped(obs, me.x, me.y, d)))
            .filter(|&(_, p)| enterable(obs, p.0, p.1) && p != start)
            .collect();
        if steps.is_empty() {
            self.note = Some("boxed in".to_string());
            return None;
        }
        let safe_steps: Vec<(u8, (i32, i32))> =
            steps.iter().copied().filter(|&(_, p)| safe(p)).collect();
        let forced = safe_steps.is_empty();
        if !forced {
            steps = safe_steps;
        }

        // BFS from the first steps; every visited cell remembers which first step leads to it.
        let n = (obs.width * obs.height) as usize;
        self.first_move.clear();
        self.first_move.resize(n, UNSEEN);
        self.queue.clear();
        self.first_move[obs.index(start.0, start.1)] = 255; // never re-enter the start
        for &(d, p) in &steps {
            let i = obs.index(p.0, p.1);
            if self.first_move[i] == UNSEEN {
                self.first_move[i] = d;
                self.queue.push_back(p);
            }
        }
        let mut found: Option<(u8, (i32, i32))> = None;
        while let Some((x, y)) = self.queue.pop_front() {
            let first = self.first_move[obs.index(x, y)];
            if Self::is_target(obs.cell(x, y), holding) {
                found = Some((first, (x, y)));
                break;
            }
            for d in DIRECTIONS {
                let (nx, ny) = step_wrapped(obs, x, y, d);
                let i = obs.index(nx, ny);
                if self.first_move[i] == UNSEEN && enterable(obs, nx, ny) {
                    self.first_move[i] = first;
                    self.queue.push_back((nx, ny));
                }
            }
        }

        if let Some((d, target)) = found {
            self.note = Some(format!(
                "target ({},{}){}",
                target.0,
                target.1,
                if forced { " [no safe step]" } else { "" }
            ));
            return Some(d);
        }
        // Nothing to eat in reach: keep away from the zookeepers.
        let best = steps
            .iter()
            .max_by_key(|&&(_, p)| nearest_zookeeper(obs, p))
            .map(|&(d, _)| d);
        self.note = Some("no target, evading".to_string());
        best
    }

    fn note(&self) -> Option<String> {
        self.note.clone()
    }
}
