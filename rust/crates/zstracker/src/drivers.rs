//! Seeded driver bots for the tracker evaluation (`zs-tracker-eval`). They only see the
//! [`Observation`] (like real bots) and are built to push the tracker through its hard cases:
//! contested pellets, both kinds of capture, every power-up (scavenger scoring, Big Moose Juice
//! bonuses, cloaked animals the zookeepers drop), repeated commands ("send nothing"), moves into
//! walls, and animals idling in their cage.

use std::time::Duration;

use crate::dist::SplitMix;
use zooscape::engine::game::{action, cell};
use zsbots::bot::{Bot, BotContext};
use zsbots::obs::Observation;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverKind {
    /// Nearest pellet with some randomness, keeps away from zookeepers.
    Greedy,
    /// Collects power-ups and uses them (often next to zookeepers), sends `UseItem` without
    /// holding anything now and then, and stays silent after using an item.
    Items,
    /// Ignores zookeepers, sometimes even walks towards them (many captures).
    Reckless,
    /// Sits in its cage for a while (also after every capture), often sends nothing, and
    /// sometimes walks into walls.
    Idler,
}

impl DriverKind {
    pub const ALL: [DriverKind; 4] =
        [DriverKind::Greedy, DriverKind::Items, DriverKind::Reckless, DriverKind::Idler];

    pub fn name(self) -> &'static str {
        match self {
            DriverKind::Greedy => "greedy",
            DriverKind::Items => "items",
            DriverKind::Reckless => "reckless",
            DriverKind::Idler => "idler",
        }
    }
}

/// Breadth-first search over the cells an animal can walk (wrap-around).
struct Bfs {
    seen: Vec<u32>,
    stamp: u32,
    first: Vec<u8>,
    dist: Vec<u32>,
    queue: Vec<u32>,
}

impl Bfs {
    fn new() -> Bfs {
        Bfs { seen: Vec::new(), stamp: 0, first: Vec::new(), dist: Vec::new(), queue: Vec::new() }
    }

    /// First move and length of a shortest walk to the nearest cell with `target`, avoiding
    /// cells with `avoid` (except the start).
    fn search(
        &mut self,
        obs: &Observation,
        from: (i32, i32),
        order: [u8; 4],
        avoid: &dyn Fn(usize) -> bool,
        target: &dyn Fn(usize) -> bool,
        max_dist: u32,
    ) -> Option<(u8, u32)> {
        let (w, h) = (obs.width, obs.height);
        let n = (w * h) as usize;
        if self.seen.len() != n {
            self.seen = vec![0; n];
            self.first = vec![0; n];
            self.dist = vec![0; n];
            self.stamp = 0;
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.seen.iter_mut().for_each(|s| *s = 0);
            self.stamp = 1;
        }
        self.queue.clear();
        let walkable = |c: usize| !matches!(obs.cells[c], cell::WALL | cell::ANIMAL_SPAWN);
        let neighbour = |c: usize, d: u8| -> usize {
            let (x, y) = (c as i32 % w, c as i32 / w);
            let (nx, ny) = match d {
                action::UP => (x, (y + h - 1) % h),
                action::DOWN => (x, (y + 1) % h),
                action::LEFT => ((x + w - 1) % w, y),
                _ => ((x + 1) % w, y),
            };
            (ny * w + nx) as usize
        };
        let start = (from.1 * w + from.0) as usize;
        self.seen[start] = self.stamp;
        for d in order {
            let next = neighbour(start, d);
            if walkable(next) && !avoid(next) && self.seen[next] != self.stamp {
                self.seen[next] = self.stamp;
                self.first[next] = d;
                self.dist[next] = 1;
                self.queue.push(next as u32);
            }
        }
        let mut head = 0;
        while head < self.queue.len() {
            let c = self.queue[head] as usize;
            head += 1;
            if target(c) {
                return Some((self.first[c], self.dist[c]));
            }
            if self.dist[c] >= max_dist {
                continue;
            }
            for d in order {
                let next = neighbour(c, d);
                if walkable(next) && !avoid(next) && self.seen[next] != self.stamp {
                    self.seen[next] = self.stamp;
                    self.first[next] = self.first[c];
                    self.dist[next] = self.dist[c] + 1;
                    self.queue.push(next as u32);
                }
            }
        }
        None
    }
}

pub struct Driver {
    pub kind: DriverKind,
    rng: SplitMix,
    me: String,
    eps: f64,
    p_silent: f64,
    idle_until: i32,
    silent_until: i32,
    hunt_until: i32,
    last_sent: Option<u8>,
    last_captured: i32,
    bfs: Bfs,
}

impl Driver {
    pub fn new(kind: DriverKind, seed: u64) -> Driver {
        let mut rng = SplitMix::new(seed ^ 0x6472_6976_6572_7321);
        let eps = *rng.pick(&[0.0, 0.03, 0.08]);
        let p_silent = match kind {
            DriverKind::Idler => 0.3,
            _ => *rng.pick(&[0.0, 0.1, 0.3]),
        };
        let idle_until = match kind {
            DriverKind::Idler => rng.range(0, 400) as i32,
            _ => 0,
        };
        Driver {
            kind,
            rng,
            me: String::new(),
            eps,
            p_silent,
            idle_until,
            silent_until: 0,
            hunt_until: 0,
            last_sent: None,
            last_captured: 0,
            bfs: Bfs::new(),
        }
    }

    fn random_move(&mut self) -> u8 {
        action::UP + self.rng.below(4) as u8
    }

    fn decide(&mut self, obs: &Observation) -> Option<u8> {
        let me = obs.animal(&self.me)?.clone();
        let t = obs.tick;
        let pos = (me.x, me.y);
        let caged = pos == (me.spawn_x, me.spawn_y);
        if me.captured != self.last_captured {
            self.last_captured = me.captured;
            if self.kind == DriverKind::Idler {
                self.idle_until = t + self.rng.range(0, 60) as i32;
            }
        }
        if t < self.idle_until {
            return None;
        }
        if t < self.silent_until && !caged {
            return None;
        }
        let w = obs.width;
        let zk_dist = |c: usize| -> i32 {
            let (x, y) = (c as i32 % w, c as i32 / w);
            obs.zookeepers
                .iter()
                .map(|z| (z.x - x).abs() + (z.y - y).abs())
                .min()
                .unwrap_or(i32::MAX)
        };
        let me_cell = (me.y * w + me.x) as usize;
        let near_zk = zk_dist(me_cell);
        let held = me.held.is_some();
        match self.kind {
            DriverKind::Items => {
                let fire = held && (self.rng.chance(0.12) || (near_zk <= 5 && self.rng.chance(0.5)));
                if fire || (!held && self.rng.chance(0.02)) {
                    if fire && self.rng.chance(0.3) {
                        self.silent_until = t + 1 + self.rng.range(0, 5) as i32;
                    }
                    return Some(action::USE_ITEM);
                }
            }
            DriverKind::Reckless => {
                if held && self.rng.chance(0.08) {
                    return Some(action::USE_ITEM);
                }
                if t >= self.hunt_until && self.rng.chance(0.01) {
                    self.hunt_until = t + self.rng.range(5, 30) as i32;
                }
            }
            DriverKind::Greedy | DriverKind::Idler => {
                if held && self.rng.chance(0.04) {
                    return Some(action::USE_ITEM);
                }
            }
        }
        let avoid_radius = match self.kind {
            DriverKind::Reckless => -1,
            DriverKind::Idler => 3,
            DriverKind::Greedy => 2,
            DriverKind::Items => 2,
        };
        let mut order = [action::UP, action::DOWN, action::LEFT, action::RIGHT];
        order.rotate_left(self.rng.below(4) as usize);
        let avoid = |c: usize| avoid_radius >= 0 && zk_dist(c) <= avoid_radius;
        let no_avoid = |_c: usize| false;
        let pellet = |c: usize| matches!(obs.cells[c], cell::PELLET | cell::POWER_PELLET);
        let power_up = |c: usize| {
            matches!(obs.cells[c], cell::CHAMELEON_CLOAK | cell::SCAVENGER | cell::BIG_MOOSE_JUICE | cell::POWER_PELLET)
        };
        let zookeeper = |c: usize| zk_dist(c) == 0;
        let mut wanted = None;
        if self.kind == DriverKind::Reckless && t < self.hunt_until {
            wanted = self.bfs.search(obs, pos, order, &no_avoid, &zookeeper, 200).map(|r| r.0);
        }
        if wanted.is_none() && self.kind == DriverKind::Items && !held {
            wanted = self.bfs.search(obs, pos, order, &avoid, &power_up, 20).map(|r| r.0);
        }
        if wanted.is_none() {
            wanted = self.bfs.search(obs, pos, order, &avoid, &pellet, 400).map(|r| r.0);
        }
        if wanted.is_none() {
            wanted = self.bfs.search(obs, pos, order, &no_avoid, &pellet, 400).map(|r| r.0);
        }
        let mut choice = wanted.unwrap_or_else(|| self.random_move());
        if self.rng.chance(self.eps) {
            choice = self.random_move();
        }
        if self.kind == DriverKind::Idler && !caged && self.rng.chance(0.02) {
            // Walk into a wall on purpose (the move is blocked).
            let (h, wd) = (obs.height, obs.width);
            let blocked: Vec<u8> = [action::UP, action::DOWN, action::LEFT, action::RIGHT]
                .into_iter()
                .filter(|&d| {
                    let (nx, ny) = match d {
                        action::UP => (me.x, (me.y + h - 1) % h),
                        action::DOWN => (me.x, (me.y + 1) % h),
                        action::LEFT => ((me.x + wd - 1) % wd, me.y),
                        _ => ((me.x + 1) % wd, me.y),
                    };
                    matches!(obs.cell(nx, ny), cell::WALL | cell::ANIMAL_SPAWN)
                })
                .collect();
            if !blocked.is_empty() {
                choice = *self.rng.pick(&blocked);
            }
        }
        if !caged && Some(choice) == self.last_sent && self.rng.chance(self.p_silent) {
            return None;
        }
        Some(choice)
    }
}

impl Bot for Driver {
    fn name(&self) -> String {
        self.kind.name().to_string()
    }

    fn init(&mut self, ctx: &BotContext) {
        self.me = ctx.me.clone();
    }

    fn act(&mut self, obs: &Observation, _budget: Duration) -> Option<u8> {
        let choice = self.decide(obs);
        if choice.is_some() {
            self.last_sent = choice;
        }
        choice
    }
}
