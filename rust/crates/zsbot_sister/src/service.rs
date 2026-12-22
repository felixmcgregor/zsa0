//! Literal port of `BotService.ProcessState` (and `Search.GetAction`, `Models/ScoreStreak.cs`):
//! same state, same order of bookkeeping, same thresholds. Exceptions the C# throws out of
//! `ProcessState` are reproduced as [`Exc`]: the state updates made before the throw persist and
//! the bot sends nothing for that state, exactly as with the SignalR client (and BotBridge).

use crate::grid::{self, content, power, DeadEnds, Grid, Warps};
use crate::search::{self, AStarParams, BotRng, DijkstraParams, Exc, Scratch, SearchResult, Ties};
use crate::view::View;
use std::sync::Arc;

/// `BotAction.Wait`: "send nothing" (the bot's `Program.cs` never sends it).
pub const WAIT: u8 = 6;
pub const UP: u8 = 1;
pub const DOWN: u8 = 2;
pub const LEFT: u8 = 3;
pub const RIGHT: u8 = 4;
pub const USE_ITEM: u8 = 5;

/// `Models/ScoreStreak.cs` with `new ScoreStreak(1.1, 4.0, 3)`: the bot's own estimate of its
/// streak multiplier, from score changes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoreStreak {
    pub multiplier: f64,
    pub missed: i32,
}

impl Default for ScoreStreak {
    fn default() -> Self {
        ScoreStreak { multiplier: 1.0, missed: 0 }
    }
}

impl ScoreStreak {
    fn grow(&mut self) {
        self.multiplier = (self.multiplier + 1.1).min(4.0);
        self.missed = 0;
    }

    fn cool_down(&mut self) {
        self.missed += 1;
        if self.missed > 3 {
            self.reset();
        }
    }

    fn reset(&mut self) {
        self.multiplier = 1.0;
        self.missed = 0;
    }
}

/// Which branch produced the last decision (for notes and situation statistics).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Branch {
    #[default]
    None,
    /// Returned `Wait` because the position did not change (`numWait < 3`).
    Wait,
    /// `safePellets == 0`: `EscapeZookeeper`.
    Escape,
    /// `goForPowerPellet`: A* to the closest power-up.
    PowerUp,
    /// `safePellets < 100 && additionalPellets == 0`: A* to the closest pellet.
    AStar,
    Dijkstra,
    /// Threw (see [`Exc`]): nothing sent.
    Exception,
}

/// Static per-map data the C# computes once (dead ends in a background task, warp points on the
/// first call). Both depend on the walls only. Shared between clones.
#[derive(Clone, Debug)]
pub struct MapData {
    /// Fingerprint of the wall layout the data was computed for.
    pub walls: u64,
    pub dead_ends: Arc<DeadEnds>,
    pub warps: Arc<Warps>,
}

/// FNV-1a over the wall cells and the grid size.
pub fn wall_fingerprint(g: &Grid) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ ((g.rows as u64) << 32 | g.cols as u64);
    for (i, &c) in g.cells.iter().enumerate() {
        if c == content::WALL {
            h = (h ^ i as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Everything `BotService` keeps between states, plus the port's randomness. Cheap to clone
/// (static map data is behind `Arc`s): the opponent model clones it inside searches.
#[derive(Clone, Debug)]
pub struct SisterState {
    pub num_wait: i32,
    pub zookeeper_in_area_count: i32,
    pub last_score: i32,
    pub peak_pellets_in_area: i32,
    pub last_pos: Option<(i32, i32)>,
    pub second_last_pos: Option<(i32, i32)>,
    pub current_path: Vec<(i32, i32)>,
    /// `_deadEnds` (null until the background task has been picked up).
    pub dead_ends: Option<Arc<DeadEnds>>,
    /// `_deadEndsTask`: the result and the call number from which `IsCompleted` is true.
    pub dead_ends_task: Option<(Arc<DeadEnds>, u64)>,
    pub has_dead_end: bool,
    /// `_hasWarp` / `_warpPoints`.
    pub warps: Option<Arc<Warps>>,
    pub streak: ScoreStreak,
    pub current_direction: u8,
    /// Number of `ProcessState` calls so far.
    pub calls: u64,
    /// After how many further calls the dead-end task counts as completed (1: from the next
    /// state on, which is what happens on the real engine and in BotBridge).
    pub dead_end_delay: u64,
    pub ties: Ties,
    pub rng: BotRng,
    /// Diagnostics of the last call.
    pub last_branch: Branch,
    pub last_exc: Option<Exc>,
    pub last_target: i32,
    pub last_go_power: bool,
}

/// Situation features of the last call, for agreement statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Situation {
    /// Manhattan distance to the closest zookeeper (`i32::MAX` if none).
    pub zk_manhattan: i32,
    pub held: Option<u8>,
    pub active: Option<u8>,
}

impl SisterState {
    pub fn new(ties: Ties, rng: BotRng) -> SisterState {
        SisterState {
            num_wait: 0,
            zookeeper_in_area_count: 0,
            last_score: 0,
            peak_pellets_in_area: 0,
            last_pos: None,
            second_last_pos: None,
            current_path: Vec::new(),
            dead_ends: None,
            dead_ends_task: None,
            has_dead_end: true,
            warps: None,
            streak: ScoreStreak::default(),
            current_direction: WAIT,
            calls: 0,
            dead_end_delay: 1,
            ties,
            rng,
            last_branch: Branch::None,
            last_exc: None,
            last_target: 0,
            last_go_power: false,
        }
    }
}

/// Per-call buffers (not part of the bot's state).
#[derive(Default, Clone, Debug)]
pub struct Work {
    pub grid: Grid,
    pub power_ups: Vec<(i32, i32)>,
    pub search: Scratch,
    /// Precomputed map data to reuse (from an earlier call on the same map).
    pub map: Option<MapData>,
}

impl Work {
    /// The dead ends and warp points of the current grid's map (computed once per map).
    pub fn map_data(&mut self) -> MapData {
        let fp = wall_fingerprint(&self.grid);
        if let Some(m) = &self.map {
            if m.walls == fp {
                return m.clone();
            }
        }
        let m = MapData {
            walls: fp,
            dead_ends: Arc::new(grid::find_dead_ends(&self.grid)),
            warps: Arc::new(Warps::new(&self.grid, grid::check_warp(&self.grid))),
        };
        self.map = Some(m.clone());
        m
    }
}

#[inline]
fn path_get(path: &[(i32, i32)], i: usize) -> Result<(i32, i32), Exc> {
    path.get(i).copied().ok_or(Exc::PathIndex)
}

/// `Search.GetAction`.
fn get_action(
    path: &[(i32, i32)],
    my_pos: (i32, i32),
    g: &Grid,
    zookeepers: &[(i32, i32)],
    have_power_up: bool,
    rng: &mut BotRng,
) -> u8 {
    let rows = g.rows;
    let cols = g.cols;
    if path.len() < 2 {
        if have_power_up {
            return USE_ITEM;
        }
        let random_action = rng.next_range(1, 4) as u8;
        let mut valid: [u8; 4] = [0; 4];
        let mut n = 0;
        for (action, dy, dx) in [(UP, -1, 0), (DOWN, 1, 0), (LEFT, 0, -1), (RIGHT, 0, 1)] {
            let ny = (my_pos.0 + dy + rows) % rows;
            let nx = (my_pos.1 + dx + cols) % cols;
            if !g.in_bounds(ny, nx) {
                continue;
            }
            let c = g.at(ny, nx);
            if c != content::WALL && c != content::ANIMAL_SPAWN && !zookeepers.contains(&(ny, nx)) {
                valid[n] = action;
                n += 1;
            }
        }
        if n == 0 {
            return random_action;
        }
        return valid[rng.next_max(n as i32) as usize];
    }
    let next = path[1];
    let (dy, dx) = (next.0 - my_pos.0, next.1 - my_pos.1);
    if dy == 0 && dx == 1 {
        RIGHT
    } else if dy == 0 && dx == -1 {
        LEFT
    } else if dy == 1 && dx == 0 {
        DOWN
    } else if dy == -1 && dx == 0 {
        UP
    } else if dy == 0 && dx == -cols + 1 {
        RIGHT
    } else if dy == 0 && dx == cols - 1 {
        LEFT
    } else if dy == rows - 1 && dx == 0 {
        UP
    } else if dy == -rows + 1 && dx == 0 {
        DOWN
    } else {
        rng.next_range(1, 4) as u8
    }
}

impl SisterState {
    /// `BotService.ProcessState`: the action (1..=5, or [`WAIT`] for "send nothing"), or the
    /// exception the C# would throw (also "send nothing").
    pub fn process_state(&mut self, v: &View, w: &mut Work) -> Result<u8, Exc> {
        self.calls += 1;
        self.last_branch = Branch::None;
        self.last_exc = None;
        let r = self.process_inner(v, w);
        if let Err(e) = r {
            self.last_branch = Branch::Exception;
            self.last_exc = Some(e);
        }
        r
    }

    /// Situation features of a view (for statistics; not used by the bot).
    pub fn situation(v: &View) -> Situation {
        match v.me {
            Some(i) => {
                let a = v.animals[i];
                let (_, d) = grid::closest_zookeeper((a.y, a.x), &v.zookeepers);
                Situation { zk_manhattan: d, held: a.held, active: a.active }
            }
            None => Situation { zk_manhattan: i32::MAX, held: None, active: None },
        }
    }

    // Literal port: some C# if/else chains have identical branches.
    #[allow(clippy::if_same_then_else)]
    fn process_inner(&mut self, v: &View, w: &mut Work) -> Result<u8, Exc> {
        let pellet_count = w.grid.load(v.width, v.height, v.cells, &mut w.power_ups);
        let g = &w.grid;
        let mut go_for_power_pellet = false;
        let mut target_pellets = match pellet_count {
            i32::MIN..=99 => 1,
            100..=149 => 1,
            150..=199 => 2,
            200..=249 => 2,
            250..=299 => 3,
            300..=399 => 4,
            400..=499 => 5,
            500..=599 => 6,
            600..=699 => 7,
            700..=799 => 8,
            800..=899 => 8,
            _ => 10,
        };
        let mut my_pos = (-1, -1);
        let mut have_power_up = false;
        let mut current_score = 0;
        let mut active_power_up: Option<u8> = None;
        let mut held_power_up: Option<u8> = None;
        let mut closest_zk_dist = i32::MAX;
        let mut closest_zk = (-1, -1);
        let warps = self.warps.clone();
        if let Some(me) = v.me {
            let bot = v.animals[me];
            my_pos = (bot.y, bot.x);
            current_score = bot.score;
            have_power_up = bot.held.is_some();
            (closest_zk, closest_zk_dist) = grid::closest_zookeeper(my_pos, &v.zookeepers);
            // `heldPowerUp` is still null here, so `heldPowerUp != ChameleonCloak` holds.
            let states = if closest_zk_dist < 5 && self.zookeeper_in_area_count >= 3 {
                grid::POWER_STATES_CHASED
            } else {
                grid::POWER_STATES
            };
            let (closest_pos, closest_dist, is_warp) = grid::find_closest_end_state_warp(g, my_pos, states, warps.as_deref());
            let mut closest_competitor_dist = i32::MAX;
            if !w.power_ups.is_empty() {
                let mut is_closest = true;
                for &pellet in &w.power_ups {
                    let mut competitor = i32::MAX;
                    for (k, other) in v.animals.iter().enumerate() {
                        if k == me {
                            continue;
                        }
                        let d = grid::warp_distance((other.y, other.x), pellet, warps.as_deref());
                        if d < closest_dist {
                            is_closest = false;
                        }
                        if d < competitor {
                            competitor = d;
                        }
                    }
                    if competitor < closest_competitor_dist {
                        closest_competitor_dist = competitor;
                    }
                    if is_closest {
                        go_for_power_pellet = true;
                        break;
                    }
                }
                // A power-up cell exists, so the closest end state was found.
                let cp = closest_pos.expect("a power-up exists");
                if g.at(cp.0, cp.1) == content::POWER_PELLET
                    && have_power_up
                    && bot.held == Some(power::SCAVENGER)
                    && closest_competitor_dist.wrapping_add(5) >= closest_dist
                {
                    go_for_power_pellet = true;
                }
                if !go_for_power_pellet && closest_competitor_dist.wrapping_add(2) >= closest_dist && closest_dist > 2 {
                    go_for_power_pellet = true;
                }
                if !go_for_power_pellet && is_warp && closest_competitor_dist.wrapping_add(4) >= closest_dist && closest_dist > 4 {
                    go_for_power_pellet = true;
                }
            }
            active_power_up = bot.active;
            if have_power_up {
                held_power_up = bot.held;
            }
        }

        if self.last_score < current_score {
            self.streak.grow();
        } else {
            self.streak.cool_down();
        }
        self.last_score = current_score;

        if let Some(lp) = self.last_pos {
            let dist = (my_pos.0 - lp.0).abs() + (my_pos.1 - lp.1).abs();
            if dist > 2 && lp.0 != my_pos.0 && lp.1 != my_pos.1 {
                // "I was caught"
                self.streak.reset();
            }
        }

        if self.last_pos == Some(my_pos) && self.second_last_pos.is_some() && my_pos.0 != -1 && my_pos.1 != -1 {
            self.num_wait += 1;
            if self.num_wait < 3 {
                self.last_branch = Branch::Wait;
                return Ok(WAIT);
            }
        }

        // Dead ends: computed in a background Task started on the first state, picked up by the
        // first later state that finds it completed.
        if self.dead_ends_task.is_none() && self.dead_ends.is_none() {
            let d = w.map_data().dead_ends;
            self.dead_ends_task = Some((d, self.calls + self.dead_end_delay));
        }
        if let Some((d, ready)) = &self.dead_ends_task {
            if self.calls >= *ready {
                self.has_dead_end = d.count() > 0;
                self.dead_ends = Some(d.clone());
                self.dead_ends_task = None;
            }
        }
        if self.warps.is_none() {
            self.warps = Some(w.map_data().warps);
        }
        let g = &w.grid;

        let mut additional_pellets = 0;
        let mut respect_dead_ends = false;
        let mut pellets_in_area = 0;
        for i in my_pos.0 - 3..=my_pos.0 + 3 {
            for j in my_pos.1 - 3..=my_pos.1 + 3 {
                if g.in_bounds(i, j) && grid::END_STATES.contains(g.at(i, j)) {
                    pellets_in_area += 1;
                }
            }
        }
        let mut pellets_in_area5 = 0;
        let mut power_pellet_in_area5 = false;
        for i in my_pos.0 - 5..=my_pos.0 + 5 {
            for j in my_pos.1 - 5..=my_pos.1 + 5 {
                if !g.in_bounds(i, j) {
                    continue;
                }
                let c = g.at(i, j);
                if grid::END_STATES.contains(c) {
                    pellets_in_area5 += 1;
                }
                if c == content::POWER_PELLET {
                    power_pellet_in_area5 = true;
                    if active_power_up == Some(power::SCAVENGER) {
                        go_for_power_pellet = true;
                    }
                }
            }
        }
        if self.peak_pellets_in_area < pellets_in_area5 {
            self.peak_pellets_in_area = pellets_in_area5;
        }

        let mut safe_pellets = pellet_count;
        if closest_zk_dist < 5 {
            let moves = grid::moves_from_nearest_zookeeper(g, my_pos, closest_zk, &mut w.search.dist, &mut w.search.queue);
            self.zookeeper_in_area_count += 1;
            closest_zk_dist = moves;
            match (&self.dead_ends, self.has_dead_end) {
                (Some(d), true) => {
                    if moves < 5 {
                        respect_dead_ends = true;
                        for &c in &d.cells {
                            if grid::END_STATES.contains(g.cells[c as usize]) {
                                safe_pellets -= 1;
                            }
                        }
                    }
                }
                _ => {
                    if pellets_in_area > 2 && safe_pellets > 100 {
                        additional_pellets = pellets_in_area / 3;
                    } else if pellets_in_area > 2 && safe_pellets < 100 {
                        additional_pellets = pellets_in_area / 4;
                    } else {
                        target_pellets = 1;
                        additional_pellets = 0;
                    }
                }
            }
        } else {
            self.zookeeper_in_area_count = 0;
            if pellets_in_area > 2 {
                additional_pellets = pellets_in_area / 2;
            }
        }

        let dead = self.dead_ends.clone();
        if self.last_pos.is_none() || self.second_last_pos.is_none() {
            target_pellets = 1;
        } else if dead.as_ref().is_some_and(|d| d.count() > 0 && d.contains(g, my_pos)) {
            target_pellets = 1;
        } else {
            target_pellets += additional_pellets;
        }
        self.last_target = target_pellets;
        self.last_go_power = go_for_power_pellet;

        let is_backtracking = self.second_last_pos == Some(my_pos);
        let last = self.last_pos.unwrap_or((-1, -1));
        let second_last = self.second_last_pos.unwrap_or((-1, -1));
        let mut dist_of_path = 99;
        let result: SearchResult;
        if safe_pellets == 0 {
            self.last_branch = Branch::Escape;
            result = search::escape(g, my_pos, closest_zk, &mut self.ties, &mut w.search)?;
        } else if go_for_power_pellet {
            self.last_branch = Branch::PowerUp;
            let states = if closest_zk_dist < 5 && held_power_up != Some(power::CHAMELEON_CLOAK) && self.zookeeper_in_area_count >= 3 {
                grid::POWER_STATES_CHASED
            } else {
                grid::POWER_STATES
            };
            let p = AStarParams {
                end_states: states,
                last_pos: last,
                second_last_pos: second_last,
                respect_dead_ends,
                is_backtracking,
                max_steps: 5000,
            };
            result = search::astar(g, my_pos, &p, &v.zookeepers, dead.as_deref(), warps_ref(&self.warps), &mut self.ties, &mut w.search)?;
            self.num_wait = 0;
            dist_of_path = result.distance;
        } else {
            let cluster_boost3 = pellets_in_area > 2 && safe_pellets > 270;
            if safe_pellets < 100 && additional_pellets == 0 {
                self.last_branch = Branch::AStar;
                let p = AStarParams {
                    end_states: grid::END_STATES,
                    last_pos: last,
                    second_last_pos: second_last,
                    respect_dead_ends,
                    is_backtracking,
                    max_steps: 3000,
                };
                result = search::astar(g, my_pos, &p, &v.zookeepers, dead.as_deref(), warps_ref(&self.warps), &mut self.ties, &mut w.search)?;
            } else {
                self.last_branch = Branch::Dijkstra;
                // `directions.OrderBy(_ => random.Next())`: four draws, no effect on the result.
                self.rng.shuffle_draws();
                let p = DijkstraParams {
                    target_pellets,
                    last_pos: last,
                    second_last_pos: second_last,
                    respect_dead_ends,
                    use_cluster_boost3: cluster_boost3,
                    min_steps: if self.second_last_pos.is_none() { 1 } else { 500 },
                    is_backtracking,
                    max_pellets: 20,
                    max_search_steps: 3000,
                    penalize_missed_pellets: safe_pellets > 200,
                    moves_from_nearest_zookeeper: closest_zk_dist,
                };
                result = search::dijkstra(g, my_pos, &p, &v.animals, &v.zookeepers, dead.as_deref(), &mut self.ties, &mut w.search)?;
            }
            self.num_wait = 0;
        }
        let path = result.path;

        let command = get_action(&path, my_pos, g, &v.zookeepers, have_power_up, &mut self.rng);
        self.second_last_pos = self.last_pos;
        self.last_pos = Some(my_pos);
        self.current_path = path;
        let path = &self.current_path;

        // Power-up logic.
        if held_power_up == Some(power::CHAMELEON_CLOAK) {
            if closest_zk_dist < 2 && self.zookeeper_in_area_count > 2 {
                if self.current_direction == command {
                    return Ok(USE_ITEM);
                }
            } else if closest_zk_dist < 5 && self.zookeeper_in_area_count > 3 && self.current_direction == command {
                return Ok(USE_ITEM);
            }
        }
        if go_for_power_pellet {
            if dist_of_path < 6 && have_power_up && self.current_direction == command {
                return Ok(USE_ITEM);
            } else if dist_of_path < 3 && have_power_up {
                return Ok(USE_ITEM);
            }
        }
        if have_power_up && v.tick > 980 && self.current_direction == command && self.streak.multiplier >= 4.0 {
            return Ok(USE_ITEM);
        }
        if self.current_direction == command && self.streak.multiplier >= 4.0 {
            if held_power_up == Some(power::SCAVENGER) {
                if ((self.peak_pellets_in_area as f64 * 0.90) as i32) <= pellets_in_area5 {
                    return Ok(USE_ITEM);
                }
                if power_pellet_in_area5 {
                    return Ok(USE_ITEM);
                }
            } else if held_power_up == Some(power::BIG_MOOSE_JUICE) {
                let mut all = true;
                for i in 1..=5 {
                    let p = path_get(path, i)?;
                    if !grid::PELLET_STATES.contains(g.at(p.0, p.1)) {
                        all = false;
                        break;
                    }
                }
                if all {
                    return Ok(USE_ITEM);
                }
                let p0 = path_get(path, 0)?;
                if g.at(p0.0, p0.1) == content::POWER_PELLET {
                    return Ok(USE_ITEM);
                }
                let p1 = path_get(path, 1)?;
                if g.at(p1.0, p1.1) == content::POWER_PELLET {
                    return Ok(USE_ITEM);
                }
            }
        }
        self.current_direction = command;
        Ok(command)
    }
}

fn warps_ref(w: &Option<Arc<Warps>>) -> Option<&Warps> {
    w.as_deref()
}
