//! `refbot`: an exact port of the engine's `ReferenceBot` (`EC2025/ReferenceBot`,
//! `Services/BotService.cs` and `Algorithms/Pathfinding/AStar.cs`), so it can play in the arena
//! without a C# process. Checked action for action against the real bot behind
//! `dotnet/RefBridge` (`zs-arena shadow`).
//!
//! What the C# does, every state:
//!
//! 1. find its animal (`Animals.First(bot => bot.Id == _botId)`; throws, i.e. sends nothing, if
//!    it is missing);
//! 2. if it holds a power-up: `UseItem` (nothing else changes);
//! 3. otherwise re-target when it has no target, or `_ticksSinceRetarget >= 10`, or it stands on
//!    the target: the nearest power-up / power pellet by plain Manhattan distance (first in the
//!    payload's cell order on ties), else a random pellet `cells[_random.Next(count)]` from the
//!    `static Random _random = new(21)`; then `_ticksSinceRetarget++`;
//! 4. no target -> `Up`; else run its own A* to the target and send the direction of the first
//!    step, or `Up` when there is no path or the path has a single node.
//!
//! The payload's cell list is in the engine's wire order, `x` outer and `y` inner, and both the
//! power-up tie-break and the random pellet index depend on that order.
//!
//! Its A* is the engine's (same `HashSet` open set, re-sorted by F every iteration, same slot
//! reuse) except for the heuristic: the start node gets the Manhattan distance to the end, every
//! other node a *content* cost (`Pellet` 5, `Scavenger`/`ChameleonCloak`/`BigMooseJuice` 10,
//! `PowerPellet` 20, otherwise 0). So the search is far from shortest-path and the exact
//! tie-breaking decides the route. [`RefAStar`] reproduces the open-set order with a heap keyed by
//! `(F, order)`, where `order` encodes the position the C# collections give a node (see
//! [`RefAStar::first_step`]); [`refbot_astar_literal`] models the collections directly and the
//! tests check the two agree.
//!
//! The `static Random` is per process in C# (one bot per process in the competition); here every
//! `RefBot` has its own, which is the same thing.

use crate::bot::{action, Bot, BotContext};
use crate::obs::Observation;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::Duration;
use zooscape::engine::dotnet_random::DotNetRandom;
use zooscape::engine::game::cell;

/// `BotService._retargetInterval`.
const RETARGET_INTERVAL: i32 = 10;
/// `new Random(21)`.
const RANDOM_SEED: i32 = 21;

pub struct RefBot {
    me: String,
    /// `_ticksSinceRetarget`.
    ticks_since_retarget: i32,
    /// `_currentDestination` (only its X and Y are ever used).
    destination: Option<(i32, i32)>,
    /// `static Random _random = new(21)`.
    random: DotNetRandom,
    astar: RefAStar,
    note: Option<String>,
}

impl Default for RefBot {
    fn default() -> Self {
        RefBot::new()
    }
}

impl RefBot {
    pub fn new() -> RefBot {
        RefBot {
            me: String::new(),
            ticks_since_retarget: 0,
            destination: None,
            random: DotNetRandom::new(RANDOM_SEED),
            astar: RefAStar::default(),
            note: None,
        }
    }

    /// `BotService.ProcessState`. `None` where the C# throws or returns an action the bot's
    /// send loop filters out (outside `Up..UseItem`).
    pub fn process_state(&mut self, obs: &Observation) -> Option<u8> {
        // var animal = gameStateDTO.Animals.First(bot => bot.Id == _botId);   (Guid equality)
        let animal = obs
            .animals
            .iter()
            .find(|a| a.id.eq_ignore_ascii_case(&self.me))?;
        let (ax, ay) = (animal.x, animal.y);

        // Use power up
        if animal.held.is_some() {
            self.note = Some("use item".to_string());
            return Some(action::USE_ITEM);
        }

        let direction = self.calculate_bot_direction(obs, (ax, ay));
        // (BotAction)newDirection; the send loop drops anything outside Up..UseItem.
        (action::UP..=action::USE_ITEM)
            .contains(&direction)
            .then_some(direction)
    }

    /// `BotService.CalculateBotDirection`.
    fn calculate_bot_direction(&mut self, obs: &Observation, animal: (i32, i32)) -> u8 {
        if self.destination.is_none()
            || self.ticks_since_retarget >= RETARGET_INTERVAL
            || self.destination == Some(animal)
        {
            self.destination = self.pick_random_target_cell(obs, animal);
            self.ticks_since_retarget = 0;
        }

        self.ticks_since_retarget += 1;

        let Some(destination) = self.destination else {
            self.note = Some("no target".to_string());
            return DIR_UP;
        };

        // GetPathToDestination + GetDirectionFromPath
        let direction = match self.astar.first_step(obs, animal, destination) {
            None => DIR_UP,        // no path
            Some(None) => DIR_UP,  // path.Length < 2
            Some(Some(next)) => direction_to(animal, next),
        };
        self.note = Some(format!(
            "target ({},{}) t={}",
            destination.0, destination.1, self.ticks_since_retarget
        ));
        direction
    }

    /// `BotService.PickRandomTargetCell` over the payload's cells in wire order (x outer,
    /// y inner).
    fn pick_random_target_cell(
        &mut self,
        obs: &Observation,
        animal: (i32, i32),
    ) -> Option<(i32, i32)> {
        // cellsWithPowerUps.OrderBy(manhattan).First(): the first minimum in list order.
        let mut best: Option<((i32, i32), i32)> = None;
        for x in 0..obs.width {
            for y in 0..obs.height {
                if matches!(
                    obs.cell(x, y),
                    cell::SCAVENGER | cell::POWER_PELLET | cell::CHAMELEON_CLOAK | cell::BIG_MOOSE_JUICE
                ) {
                    let d = manhattan((x, y), animal);
                    if best.is_none_or(|(_, bd)| d < bd) {
                        best = Some(((x, y), d));
                    }
                }
            }
        }
        if let Some((p, _)) = best {
            return Some(p);
        }

        let mut pellets: Vec<(i32, i32)> = Vec::new();
        for x in 0..obs.width {
            for y in 0..obs.height {
                if obs.cell(x, y) == cell::PELLET {
                    pellets.push((x, y));
                }
            }
        }
        if pellets.is_empty() {
            return None;
        }
        let index = self.random.next_max(pellets.len() as i32);
        Some(pellets[index as usize])
    }
}

impl Bot for RefBot {
    fn name(&self) -> String {
        "refbot".to_string()
    }

    fn init(&mut self, ctx: &BotContext) {
        // SetBotId. Nothing else is reset: the C# Random is static.
        self.me = ctx.me.clone();
    }

    fn act(&mut self, obs: &Observation, _budget: Duration) -> Option<u8> {
        self.process_state(obs)
    }

    fn note(&self) -> Option<String> {
        self.note.clone()
    }
}

// `Direction` values (Idle = 0, Up = 1, Down = 2, Left = 3, Right = 4); identical to `BotAction`.
const DIR_IDLE: u8 = 0;
const DIR_UP: u8 = 1;
const DIR_DOWN: u8 = 2;
const DIR_LEFT: u8 = 3;
const DIR_RIGHT: u8 = 4;

/// `GridCoords.DirectionTo`.
fn direction_to(from: (i32, i32), to: (i32, i32)) -> u8 {
    let (dx, dy) = (to.0 - from.0, to.1 - from.1);
    if dx == 0 && dy == 0 {
        DIR_IDLE
    } else if dx == 0 {
        if dy > 0 {
            DIR_DOWN
        } else {
            DIR_UP
        }
    } else if dx > 0 {
        DIR_RIGHT
    } else {
        DIR_LEFT
    }
}

/// `GridCoords.ManhattanDistance` (C# int arithmetic is unchecked).
#[inline]
fn manhattan(a: (i32, i32), b: (i32, i32)) -> i32 {
    a.0.wrapping_sub(b.0)
        .wrapping_abs()
        .wrapping_add(a.1.wrapping_sub(b.1).wrapping_abs())
}

/// `AStar.CalculateHCost`.
#[inline]
fn content_cost(contents: u8) -> i32 {
    match contents {
        cell::PELLET => 5,
        cell::SCAVENGER | cell::CHAMELEON_CLOAK | cell::BIG_MOOSE_JUICE => 10,
        cell::POWER_PELLET => 20,
        _ => 0,
    }
}

/// `AStar.IsPointWalkable`: `IsPointInBounds && IsTraversable`. The bot's
/// `ConvertTo2DArray` builds `Cell[maxX + 1, maxY + 1]` and `IsPointInBounds` compares X with
/// `GetLength(1)` and Y with `GetLength(0)`, i.e. with the swapped dimensions; harmless because
/// every map the engine can run is square (`Game::try_new` rejects others).
#[inline]
fn walkable(obs: &Observation, x: i32, y: i32) -> bool {
    debug_assert_eq!(obs.width, obs.height);
    x >= 0 && x < obs.height && y >= 0 && y < obs.width && cell::is_traversable(obs.cell(x, y))
}

const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct RNode {
    x: i32,
    y: i32,
    g: i32,
    h: i32,
    parent: u32,
    /// Current open-set key; heap entries with another key are stale.
    key: (i32, i64),
    open: bool,
}

/// Reusable scratch space for the ReferenceBot's A* (see the module docs).
#[derive(Default)]
pub struct RefAStar {
    nodes: Vec<RNode>,
    /// Per cell: `(stamp, node id)` of the open node on it.
    open_at: Vec<(u32, u32)>,
    /// Per cell: stamp if closed.
    closed_at: Vec<u32>,
    stamp: u32,
    heap: BinaryHeap<Reverse<(i32, i64, u32)>>,
}

impl RefAStar {
    /// `AStar.PerformAStarSearch(world, start, end)` reduced to what the bot uses:
    /// `None` = no path (`null`), `Some(None)` = a one-node path, `Some(Some(p))` = the second
    /// node of the path.
    ///
    /// # How the open-set order is reproduced
    ///
    /// At the top of every iteration the C# open set is a fresh `ToHashSet()` of a stable sort by
    /// F, i.e. a sequence sorted by F, ties in the previous order. `Remove(First())` frees slot
    /// 0; the first neighbour that is newly added reuses it (so it goes to the very front of
    /// the pre-sort sequence), later new neighbours are appended at the back, and a node whose G
    /// is lowered keeps its place. After the stable re-sort, a node's position is therefore
    /// determined by `(F, order)` where `order` is: smaller than every existing order for the
    /// front-slot node, larger than every existing order for appended nodes (in add order), and
    /// for lowered nodes larger than every existing order too, assigned before the appended
    /// ones and in their previous sequence order (they all end up behind the unmodified nodes of
    /// their new F bucket, which precede them in the old sequence because the old sequence was
    /// sorted by their old, larger F).
    pub fn first_step(
        &mut self,
        obs: &Observation,
        start: (i32, i32),
        end: (i32, i32),
    ) -> Option<Option<(i32, i32)>> {
        // If the end point isn't even walkable, just skip.
        if !walkable(obs, end.0, end.1) {
            return None;
        }
        if !(start.0 >= 0 && start.0 < obs.width && start.1 >= 0 && start.1 < obs.height) {
            // Never happens (the animal is on the map); keep the literal semantics anyway.
            let path = refbot_astar_literal(obs, start, end)?;
            return Some(path.get(1).copied());
        }

        let n = (obs.width * obs.height) as usize;
        if self.open_at.len() != n {
            self.open_at = vec![(0, NONE); n];
            self.closed_at = vec![0; n];
            self.stamp = 0;
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.open_at.iter_mut().for_each(|e| *e = (0, NONE));
            self.closed_at.iter_mut().for_each(|e| *e = 0);
            self.stamp = 1;
        }
        let stamp = self.stamp;
        self.nodes.clear();
        self.heap.clear();

        let width = obs.width;
        let index = |x: i32, y: i32| (y * width + x) as usize;

        let start_h = manhattan(start, end);
        self.nodes.push(RNode {
            x: start.0,
            y: start.1,
            g: 0,
            h: start_h,
            parent: NONE,
            key: (start_h, 0),
            open: true,
        });
        self.open_at[index(start.0, start.1)] = (stamp, 0);
        self.heap.push(Reverse((start_h, 0, 0)));
        let mut front_order: i64 = 0;
        let mut back_order: i64 = 0;
        let mut modified: Vec<u32> = Vec::with_capacity(4);
        let mut appended: Vec<u32> = Vec::with_capacity(4);

        loop {
            // var currentNode = openSet.First();
            let current = loop {
                let Reverse((f, order, id)) = self.heap.pop()?;
                let node = &self.nodes[id as usize];
                if node.open && node.key == (f, order) {
                    break id;
                }
            };
            let (cx, cy, cg) = {
                let node = &self.nodes[current as usize];
                (node.x, node.y, node.g)
            };
            if (cx, cy) == end {
                if current == 0 {
                    return Some(None);
                }
                let mut id = current;
                loop {
                    let parent = self.nodes[id as usize].parent;
                    if parent == 0 {
                        let node = &self.nodes[id as usize];
                        return Some(Some((node.x, node.y)));
                    }
                    id = parent;
                }
            }
            // openSet.Remove(currentNode); closedSet.Add(currentNode);
            self.nodes[current as usize].open = false;
            self.open_at[index(cx, cy)] = (stamp, NONE);
            self.closed_at[index(cx, cy)] = stamp;

            let mut front: Option<u32> = None;
            modified.clear();
            appended.clear();
            // Neighbours: left, right, up, down (HashSet insertion order), walkable only.
            for (nx, ny) in [(cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)] {
                if !walkable(obs, nx, ny) {
                    continue;
                }
                let ci = index(nx, ny);
                if self.closed_at[ci] == stamp {
                    continue;
                }
                let g = cg + 1;
                let h = content_cost(obs.cell(nx, ny));
                let (open_stamp, open_id) = self.open_at[ci];
                if open_stamp != stamp || open_id == NONE {
                    // openSet.Add(neighbour) succeeded.
                    let id = self.nodes.len() as u32;
                    self.nodes.push(RNode {
                        x: nx,
                        y: ny,
                        g,
                        h,
                        parent: current,
                        key: (0, 0),
                        open: true,
                    });
                    self.open_at[ci] = (stamp, id);
                    if front.is_none() {
                        front = Some(id);
                    } else {
                        appended.push(id);
                    }
                } else {
                    let existing = &mut self.nodes[open_id as usize];
                    if g < existing.g {
                        existing.g = g;
                        existing.parent = current;
                        modified.push(open_id);
                    }
                }
            }

            // openSet = openSet.OrderBy(node => node.FCost).ToHashSet();
            if let Some(id) = front {
                front_order -= 1;
                self.rekey(id, front_order);
            }
            if modified.len() > 1 {
                let nodes = &self.nodes;
                modified.sort_by_key(|&id| nodes[id as usize].key);
            }
            for k in 0..modified.len() {
                back_order += 1;
                self.rekey(modified[k], back_order);
            }
            for k in 0..appended.len() {
                back_order += 1;
                self.rekey(appended[k], back_order);
            }
        }
    }

    fn rekey(&mut self, id: u32, order: i64) {
        let node = &mut self.nodes[id as usize];
        node.key = (node.g + node.h, order);
        self.heap.push(Reverse((node.key.0, order, id)));
    }
}

/// The ReferenceBot's `AStar.PerformAStarSearch` with the .NET collections modelled literally
/// (slot array with a LIFO free list, a stable sort into a fresh set every iteration). Slow;
/// the reference for [`RefAStar`] in tests. Returns the full path (start first) or `None`.
#[doc(hidden)]
pub fn refbot_astar_literal(
    obs: &Observation,
    start: (i32, i32),
    end: (i32, i32),
) -> Option<Vec<(i32, i32)>> {
    struct Node {
        x: i32,
        y: i32,
        parent: Option<usize>,
        g: i32,
        h: i32,
    }
    // HashSet<Node> enumeration order: slots in index order, freed slots reused LIFO.
    struct SlotSet {
        slots: Vec<Option<usize>>,
        free: Vec<usize>,
    }
    impl SlotSet {
        fn iter(&self) -> impl Iterator<Item = usize> + '_ {
            self.slots.iter().filter_map(|s| *s)
        }
        fn add(&mut self, item: usize) {
            match self.free.pop() {
                Some(slot) => self.slots[slot] = Some(item),
                None => self.slots.push(Some(item)),
            }
        }
        fn remove(&mut self, item: usize) {
            let slot = self.slots.iter().position(|s| *s == Some(item)).unwrap();
            self.slots[slot] = None;
            self.free.push(slot);
        }
        fn count(&self) -> usize {
            self.slots.len() - self.free.len()
        }
    }

    if !walkable(obs, end.0, end.1) {
        return None;
    }
    let mut nodes = vec![Node {
        x: start.0,
        y: start.1,
        parent: None,
        g: 0,
        h: manhattan(start, end),
    }];
    let mut open = SlotSet {
        slots: vec![Some(0)],
        free: Vec::new(),
    };
    let mut closed = std::collections::HashSet::new();
    while open.count() > 0 {
        let current = open.iter().next().unwrap();
        let (cx, cy, cg) = (nodes[current].x, nodes[current].y, nodes[current].g);
        if (cx, cy) == end {
            let mut path = vec![end];
            let mut node = nodes[current].parent;
            while let Some(id) = node {
                path.push((nodes[id].x, nodes[id].y));
                node = nodes[id].parent;
            }
            path.reverse();
            return Some(path);
        }
        open.remove(current);
        closed.insert((cx, cy));
        for (nx, ny) in [(cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)] {
            if !walkable(obs, nx, ny) {
                continue;
            }
            if closed.contains(&(nx, ny)) {
                continue;
            }
            let g = cg + 1;
            let h = content_cost(obs.cell(nx, ny));
            let existing: Option<usize> =
                open.iter().find(|&id| nodes[id].x == nx && nodes[id].y == ny);
            match existing {
                None => {
                    nodes.push(Node {
                        x: nx,
                        y: ny,
                        parent: Some(current),
                        g,
                        h,
                    });
                    open.add(nodes.len() - 1);
                }
                Some(id) => {
                    if g < nodes[id].g {
                        nodes[id].g = g;
                        nodes[id].parent = Some(current);
                    }
                }
            }
        }
        let mut ordered: Vec<usize> = open.iter().collect();
        ordered.sort_by_key(|&id| nodes[id].g + nodes[id].h); // stable
        open = SlotSet {
            slots: ordered.into_iter().map(Some).collect(),
            free: Vec::new(),
        };
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::obs::{animal_guid, Observation};
    use crate::rng::Rng64;
    use zooscape::engine::game::Game;
    use zooscape::engine::settings::Settings;

    fn observation(seed: i32) -> Observation {
        let game = Game::new(&Settings::competition(), seed);
        let ids: Vec<String> = (0..4).map(animal_guid).collect();
        let names: Vec<String> = (0..4).map(|i| format!("b{i}")).collect();
        Observation::from_game(&game, &ids, &names)
    }

    /// The heap-based search agrees with the literal model of the C# collections, on maps with
    /// random pellets / power-ups sprinkled in (so the content costs vary a lot).
    #[test]
    fn fast_astar_matches_literal_model() {
        let mut rng = Rng64::new(99);
        let mut searcher = RefAStar::default();
        let mut queries = 0;
        for seed in 1..=12 {
            let mut obs = observation(seed);
            let n = obs.cells.len();
            for _ in 0..3 {
                // Re-decorate: turn walkable cells into random contents.
                for i in 0..n {
                    if cell::is_traversable(obs.cells[i]) && obs.cells[i] != cell::ZOOKEEPER_SPAWN {
                        obs.cells[i] = match rng.below(10) {
                            0..=3 => cell::PELLET,
                            4 => [cell::POWER_PELLET, cell::SCAVENGER, cell::CHAMELEON_CLOAK, cell::BIG_MOOSE_JUICE]
                                [rng.below(4) as usize],
                            _ => cell::EMPTY,
                        };
                    }
                }
                for _ in 0..40 {
                    let s = (rng.below(obs.width as u64) as i32, rng.below(obs.height as u64) as i32);
                    let e = (rng.below(obs.width as u64) as i32, rng.below(obs.height as u64) as i32);
                    let literal = refbot_astar_literal(&obs, s, e);
                    let fast = searcher.first_step(&obs, s, e);
                    let expected = literal.as_ref().map(|p| p.get(1).copied());
                    assert_eq!(fast, expected, "seed {seed} {s:?} -> {e:?}");
                    if literal.is_some() {
                        queries += 1;
                    }
                }
            }
        }
        assert!(queries > 200, "too few reachable queries: {queries}");
    }

    #[test]
    fn picks_power_ups_first_and_random_pellets_otherwise() {
        let mut obs = observation(5);
        let mut bot = RefBot::new();
        bot.init(&BotContext {
            me: animal_guid(0),
            tick_ms: 200,
            settings: Settings::competition(),
        });
        // No power-ups on a fresh map: the first target is pellets[Random(21).Next(count)].
        let mut pellets = Vec::new();
        for x in 0..obs.width {
            for y in 0..obs.height {
                if obs.cell(x, y) == cell::PELLET {
                    pellets.push((x, y));
                }
            }
        }
        let mut r = DotNetRandom::new(21);
        let expected = pellets[r.next_max(pellets.len() as i32) as usize];
        bot.act(&obs, Duration::from_millis(1)).unwrap();
        assert_eq!(bot.destination, Some(expected));

        // A power-up appears: the next retarget (forced by clearing the target) picks it.
        let mut spot = None;
        'outer: for x in 0..obs.width {
            for y in 0..obs.height {
                if obs.cell(x, y) == cell::EMPTY || obs.cell(x, y) == cell::PELLET {
                    spot = Some((x, y));
                    break 'outer;
                }
            }
        }
        let (px, py) = spot.unwrap();
        let idx = obs.index(px, py);
        obs.cells[idx] = cell::SCAVENGER;
        bot.destination = None;
        bot.act(&obs, Duration::from_millis(1)).unwrap();
        assert_eq!(bot.destination, Some((px, py)));
    }
}
