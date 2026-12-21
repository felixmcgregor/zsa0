//! Command generators for lockstep games. They look at the Rust game's full state (they are
//! fuzzers, not bots) and are tuned to push the engine through its rare branches.

use crate::util::SplitMix;
use zooscape::engine::game::{action, cell, Game};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverKind {
    /// A uniformly random action with some probability per tick.
    Random,
    /// Walks to the nearest pellet (wrap-around aware), sometimes randomly.
    Greedy,
    /// Walks towards the nearest zookeeper to get captured.
    Hunter,
    /// Never sends a command, or exactly one, or very few.
    Idle,
    /// 0-4 random commands per tick, with occasional bursts that overflow the queue.
    Spam,
    /// Greedy, plus `UseItem` right after a pick-up and at random.
    UseItem,
    /// Walks to the nearest power-up and uses it in various ways (or hoards it).
    PowerUpHunter,
    /// Walks to the zookeeper spawn cell and stays there (pushing into a wall, if the cell has
    /// one next to it), to be in the way when a zookeeper spawns.
    Camper,
}

pub const DRIVER_NAMES: [(&str, DriverKind); 8] = [
    ("random", DriverKind::Random),
    ("greedy", DriverKind::Greedy),
    ("hunter", DriverKind::Hunter),
    ("idle", DriverKind::Idle),
    ("spam", DriverKind::Spam),
    ("useitem", DriverKind::UseItem),
    ("poweruphunter", DriverKind::PowerUpHunter),
    ("camper", DriverKind::Camper),
];

impl DriverKind {
    pub fn name(self) -> &'static str {
        DRIVER_NAMES
            .iter()
            .find(|(_, kind)| *kind == self)
            .map(|(name, _)| *name)
            .unwrap_or("?")
    }

    pub fn from_name(name: &str) -> Option<DriverKind> {
        DRIVER_NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, kind)| *kind)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Target {
    Pellet,
    PowerUp,
    Zookeeper,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ItemPolicy {
    /// Fire as soon as something is held.
    Immediately,
    /// Never fire; keeps walking over further power-ups (pick-up refused).
    Never,
    /// Carry it to a zookeeper and fire next to it (captures while a power-up is active).
    NearZookeeper,
    /// Fire at a random later tick.
    Random,
}

/// Breadth-first search over the cells an animal can walk (with wrap-around).
pub struct Bfs {
    seen: Vec<u32>,
    stamp: u32,
    first: Vec<u8>,
    queue: Vec<u32>,
}

impl Bfs {
    pub fn new() -> Bfs {
        Bfs {
            seen: Vec::new(),
            stamp: 0,
            first: Vec::new(),
            queue: Vec::new(),
        }
    }

    /// The first move of a shortest walk from `from` to the nearest other cell for which
    /// `is_target` holds.
    pub fn first_move(
        &mut self,
        game: &Game,
        from: (i32, i32),
        rng: &mut SplitMix,
        is_target: &dyn Fn(usize) -> bool,
    ) -> Option<u8> {
        let (width, height) = (game.width(), game.height());
        let cells = (width * height) as usize;
        if self.seen.len() != cells {
            self.seen = vec![0; cells];
            self.first = vec![0; cells];
            self.stamp = 0;
        }
        self.stamp += 1;
        self.queue.clear();
        let traversable = &game.shared.traversable;
        let mut order = [action::UP, action::DOWN, action::LEFT, action::RIGHT];
        order.rotate_left(rng.below(4) as usize);
        let neighbour = |index: usize, direction: u8| -> usize {
            let (x, y) = (index as i32 % width, index as i32 / width);
            let (nx, ny) = match direction {
                action::UP => (x, (y + height - 1) % height),
                action::DOWN => (x, (y + 1) % height),
                action::LEFT => ((x + width - 1) % width, y),
                _ => ((x + 1) % width, y),
            };
            (ny * width + nx) as usize
        };

        let start = (from.1 * width + from.0) as usize;
        self.seen[start] = self.stamp;
        for direction in order {
            let next = neighbour(start, direction);
            if traversable[next] && self.seen[next] != self.stamp {
                self.seen[next] = self.stamp;
                self.first[next] = direction;
                self.queue.push(next as u32);
            }
        }
        let mut head = 0;
        while head < self.queue.len() {
            let current = self.queue[head] as usize;
            head += 1;
            if is_target(current) {
                return Some(self.first[current]);
            }
            for direction in order {
                let next = neighbour(current, direction);
                if traversable[next] && self.seen[next] != self.stamp {
                    self.seen[next] = self.stamp;
                    self.first[next] = self.first[current];
                    self.queue.push(next as u32);
                }
            }
        }
        None
    }
}

/// The driver of one animal, with a per-game "personality".
pub struct AnimalDriver {
    pub kind: DriverKind,
    rng: SplitMix,
    /// Random: probability of sending a command in a tick.
    p_command: f64,
    /// Seekers: probability of a random move instead of the wanted one.
    eps: f64,
    /// Seekers: send the wanted move every tick (else only when it differs from the last
    /// command, which leaves the engine repeating that command).
    resend: bool,
    /// Idle: 0 = never, 1 = one command at `idle_tick`, 2 = a command now and then.
    idle_mode: u8,
    idle_tick: i32,
    item_policy: ItemPolicy,
    /// Send nothing until this tick (leaves `UseItem` as the repeated command).
    silent_until: i32,
}

impl AnimalDriver {
    fn new(kind: DriverKind, seed: u64) -> AnimalDriver {
        let mut rng = SplitMix::new(seed);
        let p_command = *rng.pick(&[0.05, 0.3, 0.7, 1.0]);
        let eps = *rng.pick(&[0.0, 0.02, 0.1, 0.3]);
        let resend = rng.chance(0.5);
        let idle_mode = rng.below(3) as u8;
        let idle_tick = rng.range(1, 150) as i32;
        let item_policy = *rng.pick(&[
            ItemPolicy::Immediately,
            ItemPolicy::Never,
            ItemPolicy::NearZookeeper,
            ItemPolicy::NearZookeeper,
            ItemPolicy::Random,
        ]);
        AnimalDriver {
            kind,
            rng,
            p_command,
            eps,
            resend,
            idle_mode,
            idle_tick,
            item_policy,
            silent_until: 0,
        }
    }

    fn describe(&self) -> String {
        match self.kind {
            DriverKind::Random => format!("random(p={})", self.p_command),
            DriverKind::Idle => format!("idle(mode={})", self.idle_mode),
            DriverKind::PowerUpHunter => {
                format!("poweruphunter({:?},resend={})", self.item_policy, self.resend)
            }
            kind => format!("{}(eps={},resend={})", kind.name(), self.eps, self.resend),
        }
    }

    fn random_move(&mut self) -> u8 {
        action::UP + self.rng.below(4) as u8
    }

    fn random_action(&mut self) -> u8 {
        action::UP + self.rng.below(5) as u8
    }

    /// Queues the move towards the nearest `target` (or a random one).
    fn seek(&mut self, game: &Game, me: usize, bfs: &mut Bfs, target: Target, out: &mut Vec<u8>) {
        let animal = &game.animals[me];
        let wanted = if self.rng.chance(self.eps) {
            Some(self.random_move())
        } else {
            let found = match target {
                Target::Pellet => bfs.first_move(game, (animal.x, animal.y), &mut self.rng, &|i| {
                    game.cells[i] == cell::PELLET
                }),
                Target::PowerUp => bfs
                    .first_move(game, (animal.x, animal.y), &mut self.rng, &|i| {
                        (cell::POWER_PELLET..=cell::BIG_MOOSE_JUICE).contains(&game.cells[i])
                    })
                    .or_else(|| {
                        bfs.first_move(game, (animal.x, animal.y), &mut self.rng, &|i| {
                            game.cells[i] == cell::PELLET
                        })
                    }),
                Target::Zookeeper => {
                    let width = game.width();
                    bfs.first_move(game, (animal.x, animal.y), &mut self.rng, &|i| {
                        game.zookeepers
                            .iter()
                            .any(|z| (z.y * width + z.x) as usize == i)
                    })
                }
            };
            found.or_else(|| Some(self.random_move()))
        };
        let Some(wanted) = wanted else { return };
        // What the engine will act on next if nothing is sent.
        let pending = out
            .last()
            .copied()
            .or_else(|| animal.queue.back().map(|c| c.action))
            .or_else(|| animal.last_cmd.map(|c| c.action));
        if self.resend || pending != Some(wanted) {
            out.push(wanted);
        }
    }

    /// This tick's commands for animal `me`, in the order they are to be enqueued.
    fn commands(&mut self, game: &Game, me: usize, bfs: &mut Bfs, out: &mut Vec<u8>) {
        let tick = game.tick + 1;
        let holding = game.animals[me].held.is_some();
        match self.kind {
            DriverKind::Random => {
                if self.rng.chance(self.p_command) {
                    out.push(self.random_action());
                }
            }
            DriverKind::Greedy => self.seek(game, me, bfs, Target::Pellet, out),
            DriverKind::Hunter => {
                if holding && self.rng.chance(0.2) {
                    out.push(action::USE_ITEM);
                }
                self.seek(game, me, bfs, Target::Zookeeper, out);
            }
            DriverKind::Idle => match self.idle_mode {
                0 => {}
                1 => {
                    if tick == self.idle_tick {
                        out.push(self.random_move());
                    }
                }
                _ => {
                    if self.rng.chance(0.01) {
                        out.push(self.random_action());
                    }
                }
            },
            DriverKind::Spam => {
                for _ in 0..self.rng.below(5) {
                    out.push(self.random_action());
                }
                if self.rng.chance(0.02) {
                    for _ in 0..15 {
                        out.push(self.random_action());
                    }
                }
            }
            DriverKind::UseItem => {
                if tick < self.silent_until {
                    return;
                }
                if holding {
                    if self.rng.chance(0.7) {
                        out.push(action::USE_ITEM);
                        if self.rng.chance(0.3) {
                            self.silent_until = tick + 1 + self.rng.below(8) as i32;
                            return;
                        }
                    }
                } else if self.rng.chance(0.03) {
                    out.push(action::USE_ITEM);
                }
                self.seek(game, me, bfs, Target::Pellet, out);
            }
            DriverKind::Camper => {
                let animal = &game.animals[me];
                let (width, height) = (game.width(), game.height());
                let (sx, sy) = game.shared.zookeeper_spawn;
                let spawn = (sy * width + sx) as usize;
                let wanted = if (animal.x, animal.y) == (sx, sy) {
                    // Stay: push into a neighbouring wall (the engine repeats the last
                    // command), or wander off and come back if there is none.
                    let wall = [action::UP, action::DOWN, action::LEFT, action::RIGHT]
                        .into_iter()
                        .find(|&direction| {
                            let (nx, ny) = match direction {
                                action::UP => (sx, (sy + height - 1) % height),
                                action::DOWN => (sx, (sy + 1) % height),
                                action::LEFT => ((sx + width - 1) % width, sy),
                                _ => ((sx + 1) % width, sy),
                            };
                            !game.shared.traversable[(ny * width + nx) as usize]
                        });
                    wall.or_else(|| Some(self.random_move()))
                } else if self.rng.chance(self.eps) {
                    Some(self.random_move())
                } else {
                    bfs.first_move(game, (animal.x, animal.y), &mut self.rng, &|i| i == spawn)
                        .or_else(|| Some(self.random_move()))
                };
                let pending = animal
                    .queue
                    .back()
                    .map(|c| c.action)
                    .or_else(|| animal.last_cmd.map(|c| c.action));
                if let Some(wanted) = wanted {
                    if self.resend || pending != Some(wanted) {
                        out.push(wanted);
                    }
                }
            }
            DriverKind::PowerUpHunter => {
                if tick < self.silent_until {
                    return;
                }
                let mut target = Target::PowerUp;
                if holding {
                    let animal = &game.animals[me];
                    let fire = match self.item_policy {
                        ItemPolicy::Immediately => true,
                        ItemPolicy::Never => false,
                        ItemPolicy::Random => self.rng.chance(0.1),
                        ItemPolicy::NearZookeeper => {
                            target = Target::Zookeeper;
                            game.zookeepers
                                .iter()
                                .any(|z| (z.x - animal.x).abs() + (z.y - animal.y).abs() <= 3)
                        }
                    };
                    // Not while a UseItem is still on its way.
                    let queued = animal.queue.iter().any(|c| c.action == action::USE_ITEM);
                    if fire && !queued {
                        out.push(action::USE_ITEM);
                        if self.rng.chance(0.15) {
                            self.silent_until = tick + 1 + self.rng.below(8) as i32;
                            return;
                        }
                    }
                }
                self.seek(game, me, bfs, target, out);
            }
        }
    }
}

/// The drivers of all animals of one game.
pub struct Drivers {
    animals: Vec<AnimalDriver>,
    bfs: Bfs,
    rng: SplitMix,
    per_animal: Vec<Vec<u8>>,
}

impl Drivers {
    /// `spec`: `mixed` (a random kind per animal), one kind for everybody, or a comma separated
    /// kind per animal. Everything else follows from `seed`.
    pub fn new(spec: &str, animal_count: usize, seed: u64) -> Result<Drivers, String> {
        let mut rng = SplitMix::new(seed ^ 0x5a5a_1234_9876_fedc);
        let kinds: Vec<DriverKind> = if spec == "mixed" {
            (0..animal_count)
                .map(|_| rng.pick(&DRIVER_NAMES).1)
                .collect()
        } else if let Some(kind) = DriverKind::from_name(spec) {
            vec![kind; animal_count]
        } else {
            let listed: Option<Vec<DriverKind>> =
                spec.split(',').map(DriverKind::from_name).collect();
            match listed {
                Some(kinds) if kinds.len() == animal_count => kinds,
                _ => {
                    return Err(format!(
                        "unknown driver '{spec}' (mixed, {}, or one per animal separated by commas)",
                        DRIVER_NAMES.map(|(name, _)| name).join(", ")
                    ))
                }
            }
        };
        let animals = kinds
            .into_iter()
            .map(|kind| AnimalDriver::new(kind, rng.next_u64()))
            .collect();
        Ok(Drivers {
            animals,
            bfs: Bfs::new(),
            rng,
            per_animal: vec![Vec::new(); animal_count],
        })
    }

    pub fn describe(&self) -> String {
        self.animals
            .iter()
            .map(AnimalDriver::describe)
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// This tick's `(animal, action)` list in arrival order: every animal decides on its own,
    /// then the animals' commands are interleaved at random (each animal's own order is kept).
    pub fn commands(&mut self, game: &Game) -> Vec<(usize, u8)> {
        let mut turns = Vec::new();
        for (me, driver) in self.animals.iter_mut().enumerate() {
            let out = &mut self.per_animal[me];
            out.clear();
            driver.commands(game, me, &mut self.bfs, out);
            turns.extend(std::iter::repeat_n(me, out.len()));
        }
        self.rng.shuffle(&mut turns);
        let mut taken = vec![0usize; self.animals.len()];
        turns
            .into_iter()
            .map(|me| {
                let action = self.per_animal[me][taken[me]];
                taken[me] += 1;
                (me, action)
            })
            .collect()
    }
}
