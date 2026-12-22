//! Exact port of the engine's game state and tick.
//!
//! C# sources mirrored here (all under `EC2025/`):
//! `Application/Services/WorkerService.cs` (`GameLoop`, `ApplyAnimalConsequences`,
//! `ApplyZookeeperConsequences`, `GameOver`), `GameStateService.cs`, `ZookeeperService.cs`,
//! `PowerUpService.cs`, `ObstacleService.cs`, `ScoreService.cs`, `Models/WinConditions.cs`,
//! `Domain/Models/{World,Animal,AnimalQueue,ScoreStreak,Zookeeper}.cs` and
//! `Domain/Utilities/GlobalSeededRandomizer.cs`.
//!
//! The code follows the C# statement by statement, oddities included; comments quote the C#
//! where the behaviour is surprising. It is differential-tested against the real engine by
//! `zs-verify game` (see `docs/ORACLE_PROTOCOL.md`).
//!
//! Three things are inputs here that the real engine takes from its environment:
//!
//! * **Command arrival order.** The engine orders a tick's commands by `DateTime.UtcNow` at
//!   arrival; here [`Game::enqueue`] hands out increasing sequence numbers.
//! * **Spawn-cell search length.** `GetRandomElement(source, predicate, 10)` retries until a
//!   valid cell is drawn *or 10 ms of wall-clock time have passed*. Here a search gives up after
//!   a given number of draws: [`Game::search_cap`], or per search when replaying the real engine
//!   ([`Game::tick_replay`]).
//! * **Animal enumeration order** (`Settings::animal_order`).

use super::astar::{AStarSearcher, FirstStep};
use super::csharp::{double_to_int, math_max, math_min, math_round};
use super::dotnet_random::DotNetRandom;
use super::mapgen::try_generate_map;
use super::dotnet_config::read_all_text;
use super::settings::{PowerUpParameters, PowerUpType, Settings, SpawnIntervals};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// `Zooscape.Domain.Enums.CellContents`.
pub mod cell {
    pub const EMPTY: u8 = 0;
    pub const WALL: u8 = 1;
    pub const PELLET: u8 = 2;
    pub const ZOOKEEPER_SPAWN: u8 = 3;
    pub const ANIMAL_SPAWN: u8 = 4;
    pub const POWER_PELLET: u8 = 5;
    pub const CHAMELEON_CLOAK: u8 = 6;
    pub const SCAVENGER: u8 = 7;
    pub const BIG_MOOSE_JUICE: u8 = 8;

    /// `ExtensionMethods.IsTraversable`: everything but walls and animal spawns (cages).
    #[inline]
    pub fn is_traversable(contents: u8) -> bool {
        matches!(
            contents,
            EMPTY | PELLET | ZOOKEEPER_SPAWN | SCAVENGER | POWER_PELLET | CHAMELEON_CLOAK
                | BIG_MOOSE_JUICE
        )
    }
}

/// `Zooscape.Domain.Enums.BotAction`.
pub mod action {
    pub const UP: u8 = 1;
    pub const DOWN: u8 = 2;
    pub const LEFT: u8 = 3;
    pub const RIGHT: u8 = 4;
    pub const USE_ITEM: u8 = 5;
}

/// `Zooscape.Domain.Enums.Direction` (the four moves share their values with [`action`]).
pub mod dir {
    pub const IDLE: u8 = 0;
    pub const UP: u8 = 1;
    pub const DOWN: u8 = 2;
    pub const LEFT: u8 = 3;
    pub const RIGHT: u8 = 4;
}

/// Bit flags in [`Game::events`]: which branches the last tick went through. Purely
/// diagnostic (coverage in the verifier, cheap signals for search code); nothing reads them
/// back.
pub mod events {
    pub const PELLET_EATEN: u64 = 1 << 0;
    pub const POWER_PELLET_EATEN: u64 = 1 << 1;
    /// The extra Big Moose Juice points were added to a score.
    pub const BMJ_BONUS: u64 = 1 << 2;
    pub const PICKUP_CLOAK: u64 = 1 << 3;
    pub const PICKUP_SCAVENGER: u64 = 1 << 4;
    pub const PICKUP_BMJ: u64 = 1 << 5;
    /// An animal stood on a power-up while already holding one; it stays on the map.
    pub const PICKUP_REFUSED: u64 = 1 << 6;
    pub const USE_CLOAK: u64 = 1 << 7;
    pub const USE_SCAVENGER: u64 = 1 << 8;
    pub const USE_BMJ: u64 = 1 << 9;
    /// `UseItem` without a held power-up.
    pub const USE_NOTHING: u64 = 1 << 10;
    /// An activation replaced a power-up that was still active.
    pub const USE_REPLACED_ACTIVE: u64 = 1 << 11;
    pub const EXPIRE_CLOAK: u64 = 1 << 12;
    pub const EXPIRE_SCAVENGER: u64 = 1 << 13;
    pub const EXPIRE_BMJ: u64 = 1 << 14;
    pub const SCAVENGER_SCORED: u64 = 1 << 15;
    /// Scavenger was processed for an animal sitting in its cage.
    pub const SCAVENGER_IN_CAGE: u64 = 1 << 16;
    /// An animal walked onto a zookeeper.
    pub const CAPTURE_ANIMAL_MOVED: u64 = 1 << 17;
    /// A zookeeper walked onto an animal.
    pub const CAPTURE_ZOOKEEPER_MOVED: u64 = 1 << 18;
    /// One zookeeper captured two or more animals in one tick.
    pub const CAPTURE_MULTI: u64 = 1 << 19;
    pub const CAPTURE_WHILE_ACTIVE: u64 = 1 << 20;
    pub const ZK_TARGET_PICKED: u64 = 1 << 21;
    /// Two or more viable animals were equally near: no target.
    pub const ZK_TARGET_TIE: u64 = 1 << 22;
    pub const ZK_TARGET_NOT_VIABLE: u64 = 1 << 23;
    /// ... and that target had an active Chameleon Cloak.
    pub const ZK_TARGET_CLOAKED: u64 = 1 << 24;
    /// The retarget interval ran out.
    pub const ZK_TARGET_EXPIRED: u64 = 1 << 25;
    /// A* returned no path (e.g. the target was captured earlier in the same tick).
    pub const ZK_NO_PATH: u64 = 1 << 26;
    pub const ZK_SPAWNED: u64 = 1 << 27;
    pub const WRAP_UP: u64 = 1 << 28;
    pub const WRAP_DOWN: u64 = 1 << 29;
    pub const WRAP_LEFT: u64 = 1 << 30;
    pub const WRAP_RIGHT: u64 = 1 << 31;
    pub const MOVE_BLOCKED: u64 = 1 << 32;
    pub const POWER_UP_SPAWNED: u64 = 1 << 33;
    pub const POWER_UP_SEARCH_FAILED: u64 = 1 << 34;
    pub const OBSTACLE_SEARCH: u64 = 1 << 35;
    pub const OBSTACLE_SEARCH_FAILED: u64 = 1 << 36;
    pub const PELLET_RESPAWNED: u64 = 1 << 37;
    /// A pellet was due but its cell was occupied (not empty, or an animal on it).
    pub const PELLET_RESPAWN_BLOCKED: u64 = 1 << 38;
    /// The streak multiplier fell back to 1 because the grace period ran out.
    pub const STREAK_RESET: u64 = 1 << 39;
    /// An animal acted on its remembered last command (empty queue).
    pub const COMMAND_REPEATED: u64 = 1 << 40;
    /// ... and that command was `UseItem`.
    pub const USE_ITEM_REPEATED: u64 = 1 << 41;
    pub const ENDED_NO_PELLETS: u64 = 1 << 42;
    pub const ENDED_MAX_TICKS: u64 = 1 << 43;
    /// An animal without any command sat in its cage this tick.
    pub const NO_COMMAND: u64 = 1 << 44;
    /// A zookeeper stood on its target's cell already (one-node path). Believed unreachable:
    /// an animal and a zookeeper never share a cell when zookeepers pick their direction (both
    /// kinds of collision capture at once, and cages are not walkable); kept as a tripwire.
    pub const ZK_ARRIVED: u64 = 1 << 45;
    /// An animal was captured in its own consequences without having moved this tick (a
    /// zookeeper spawned on the cell it stood on).
    pub const CAPTURE_WITHOUT_MOVING: u64 = 1 << 46;
    /// A power-up spawned on a pellet, which disappears.
    pub const POWER_UP_ON_PELLET: u64 = 1 << 47;

    pub const NAMES: [(u64, &str); 48] = [
        (PELLET_EATEN, "pellet_eaten"),
        (POWER_PELLET_EATEN, "power_pellet_eaten"),
        (BMJ_BONUS, "bmj_bonus"),
        (PICKUP_CLOAK, "pickup_cloak"),
        (PICKUP_SCAVENGER, "pickup_scavenger"),
        (PICKUP_BMJ, "pickup_bmj"),
        (PICKUP_REFUSED, "pickup_refused"),
        (USE_CLOAK, "use_cloak"),
        (USE_SCAVENGER, "use_scavenger"),
        (USE_BMJ, "use_bmj"),
        (USE_NOTHING, "use_nothing"),
        (USE_REPLACED_ACTIVE, "use_replaced_active"),
        (EXPIRE_CLOAK, "expire_cloak"),
        (EXPIRE_SCAVENGER, "expire_scavenger"),
        (EXPIRE_BMJ, "expire_bmj"),
        (SCAVENGER_SCORED, "scavenger_scored"),
        (SCAVENGER_IN_CAGE, "scavenger_in_cage"),
        (CAPTURE_ANIMAL_MOVED, "capture_animal_moved"),
        (CAPTURE_ZOOKEEPER_MOVED, "capture_zookeeper_moved"),
        (CAPTURE_MULTI, "capture_multi"),
        (CAPTURE_WHILE_ACTIVE, "capture_while_active"),
        (ZK_TARGET_PICKED, "zk_target_picked"),
        (ZK_TARGET_TIE, "zk_target_tie"),
        (ZK_TARGET_NOT_VIABLE, "zk_target_not_viable"),
        (ZK_TARGET_CLOAKED, "zk_target_cloaked"),
        (ZK_TARGET_EXPIRED, "zk_target_expired"),
        (ZK_NO_PATH, "zk_no_path"),
        (ZK_SPAWNED, "zk_spawned"),
        (WRAP_UP, "wrap_up"),
        (WRAP_DOWN, "wrap_down"),
        (WRAP_LEFT, "wrap_left"),
        (WRAP_RIGHT, "wrap_right"),
        (MOVE_BLOCKED, "move_blocked"),
        (POWER_UP_SPAWNED, "power_up_spawned"),
        (POWER_UP_SEARCH_FAILED, "power_up_search_failed"),
        (OBSTACLE_SEARCH, "obstacle_search"),
        (OBSTACLE_SEARCH_FAILED, "obstacle_search_failed"),
        (PELLET_RESPAWNED, "pellet_respawned"),
        (PELLET_RESPAWN_BLOCKED, "pellet_respawn_blocked"),
        (STREAK_RESET, "streak_reset"),
        (COMMAND_REPEATED, "command_repeated"),
        (USE_ITEM_REPEATED, "use_item_repeated"),
        (ENDED_NO_PELLETS, "ended_no_pellets"),
        (ENDED_MAX_TICKS, "ended_max_ticks"),
        (NO_COMMAND, "no_command"),
        (ZK_ARRIVED, "zk_arrived"),
        (CAPTURE_WITHOUT_MOVING, "capture_without_moving"),
        (POWER_UP_ON_PELLET, "power_up_on_pellet"),
    ];
}

/// `World` insists on exactly four animal spawn points, so at most four animals can register.
pub const MAX_ANIMALS: usize = 4;

/// Draws a spawn-cell search makes before giving up when no per-search cap is given.
///
/// The real limit is 10 ms of wall-clock time, so the number of draws a *failing* search makes
/// (and with it the RNG stream from then on) depends on the machine and its load: the one input
/// of the engine that is not in its settings, seed and commands. Given the draw counts
/// ([`Game::tick_replay`], read from the oracle's RNG log) the port is exact; [`Game::tick`]
/// uses [`Game::search_cap`] instead. On the development machine a search that ran into the
/// timeout made about 40-1100 draws with the competition settings, median about 240 (measured
/// with the oracle, see `docs/ORACLE_PROTOCOL.md`); a search that succeeds is unaffected.
pub const DEFAULT_SEARCH_CAP: u32 = 240;

/// Why the engine could not be started with the given settings (the C# throws in these cases),
/// or would fail later in the game.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GameError {
    /// `GameSettings.WorldMap` cannot be read or generated.
    WorldMap(String),
    /// The map is rejected by the `World` / `GameStateService` constructors.
    Map(String),
    /// Settings with which the engine throws at start-up or during the game.
    Settings(String),
}

impl fmt::Display for GameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GameError::WorldMap(m) => write!(f, "world map: {m}"),
            GameError::Map(m) => write!(f, "map error: {m}"),
            GameError::Settings(m) => write!(f, "settings: {m}"),
        }
    }
}

impl std::error::Error for GameError {}

/// An exception the engine throws inside its game loop: the C# `WorkerService` logs it and
/// stops, without a final ranking. Only settings or maps that no competition uses get here
/// (they are accepted at start-up like the engine accepts them). [`Game::failure`] holds it;
/// the game is then over, in the middle of the tick that threw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineFailure {
    /// `KeyNotFoundException`: `PowerUps.Types` (or `PowerUpService._powerUpValues`) has no
    /// entry for this type. Thrown when an animal eats a pellet (`BigMooseJuice` is looked up),
    /// eats a power pellet (`PowerPellet`), or scavenges either.
    MissingPowerUpType(PowerUpType),
    /// `ArgumentException` from `PowerUpService.GetActivePowerUp`: an animal uses a power-up
    /// (picked up from the initial map) whose type is not in `PowerUps.Types`.
    UnknownActivePowerUp,
    /// `ArgumentException` from `GlobalSeededRandomizer.NextWeightedValue`: a power-up is about
    /// to be placed but no type has a positive `RarityWeight`.
    NoPositiveWeights,
    /// `OverflowException` from the checked `Sum()` in `NextWeightedValue`: the positive
    /// weights add up to more than `int.MaxValue`.
    WeightSumOverflow,
    /// `ArgumentOutOfRangeException` from `GetRandomElement`: the first spawn-cell search on a
    /// map without `Empty`/`Pellet` cells (`list[Next(0, 0)]`, after one draw).
    NoSpawnCells,
}

impl EngineFailure {
    /// The full name of the .NET exception type.
    pub fn exception_type(self) -> &'static str {
        match self {
            EngineFailure::MissingPowerUpType(_) => {
                "System.Collections.Generic.KeyNotFoundException"
            }
            EngineFailure::UnknownActivePowerUp | EngineFailure::NoPositiveWeights => {
                "System.ArgumentException"
            }
            EngineFailure::WeightSumOverflow => "System.OverflowException",
            EngineFailure::NoSpawnCells => "System.ArgumentOutOfRangeException",
        }
    }

    /// The exception's `Message`.
    pub fn message(self) -> String {
        match self {
            EngineFailure::MissingPowerUpType(kind) => format!(
                "The given key '{}' was not present in the dictionary.",
                kind.name()
            ),
            // $"Unknown power up type: {nameof(type)}"
            EngineFailure::UnknownActivePowerUp => "Unknown power up type: type".to_string(),
            EngineFailure::NoPositiveWeights => {
                "No options with weights > 0 have been provided".to_string()
            }
            EngineFailure::WeightSumOverflow => {
                "Arithmetic operation resulted in an overflow.".to_string()
            }
            EngineFailure::NoSpawnCells => "Index was out of range. Must be non-negative and less than the size of the collection. (Parameter 'index')".to_string(),
        }
    }
}

impl fmt::Display for EngineFailure {
    /// The first line of the exception's `ToString()`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.exception_type(), self.message())
    }
}

/// `AnimalCommand`: an action plus its arrival stamp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Command {
    /// A [`action`] value.
    pub action: u8,
    /// Stands in for `AnimalCommand.TimeStamp`: commands of one tick are processed in
    /// ascending order of this number.
    pub seq: u64,
}

/// `ActivePowerUp`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActivePowerUp {
    pub kind: PowerUpType,
    pub ticks_remaining: i32,
    /// A double in the engine; always holds the integer `PowerUpParameters.Value`.
    pub value: f64,
}

/// `Animal` together with its `AnimalQueue` and `ScoreStreak`.
#[derive(Debug, PartialEq)]
pub struct Animal {
    pub x: i32,
    pub y: i32,
    pub spawn_x: i32,
    pub spawn_y: i32,
    /// `CurrentDirection` (a [`dir`] value). NOT reset by a capture.
    pub dir: u8,
    pub score: i32,
    /// `CapturedCounter`.
    pub captured: i32,
    /// `DistanceCovered`.
    pub distance: i32,
    /// `IsViable`: only refreshed in the animal phase of a tick, so it is stale (still `true`)
    /// for the rest of the tick in which a zookeeper walked onto the animal.
    pub viable: bool,
    pub ticks_on_spawn: i32,
    pub held: Option<PowerUpType>,
    pub active: Option<ActivePowerUp>,
    /// `ScoreStreak.Multiplier`.
    pub streak_mult: f64,
    /// `ScoreStreak.MissedPellets`.
    pub streak_missed: i32,
    pub power_ups_used: i32,
    /// `AnimalQueue._actionQueue`, front first.
    pub queue: VecDeque<Command>,
    /// `AnimalQueue._lastCommand`: repeated (with its original stamp) while the queue is empty.
    pub last_cmd: Option<Command>,
    /// `FirstCommandTimeStamp` as a sequence number.
    pub first_cmd_seq: Option<u64>,
}

impl Clone for Animal {
    fn clone(&self) -> Animal {
        Animal {
            x: self.x,
            y: self.y,
            spawn_x: self.spawn_x,
            spawn_y: self.spawn_y,
            dir: self.dir,
            score: self.score,
            captured: self.captured,
            distance: self.distance,
            viable: self.viable,
            ticks_on_spawn: self.ticks_on_spawn,
            held: self.held,
            active: self.active,
            streak_mult: self.streak_mult,
            streak_missed: self.streak_missed,
            power_ups_used: self.power_ups_used,
            queue: self.queue.clone(),
            last_cmd: self.last_cmd,
            first_cmd_seq: self.first_cmd_seq,
        }
    }

    /// Reuses the queue's buffer.
    fn clone_from(&mut self, source: &Animal) {
        let Animal {
            x,
            y,
            spawn_x,
            spawn_y,
            dir,
            score,
            captured,
            distance,
            viable,
            ticks_on_spawn,
            held,
            active,
            streak_mult,
            streak_missed,
            power_ups_used,
            queue,
            last_cmd,
            first_cmd_seq,
        } = self;
        *x = source.x;
        *y = source.y;
        *spawn_x = source.spawn_x;
        *spawn_y = source.spawn_y;
        *dir = source.dir;
        *score = source.score;
        *captured = source.captured;
        *distance = source.distance;
        *viable = source.viable;
        *ticks_on_spawn = source.ticks_on_spawn;
        *held = source.held;
        *active = source.active;
        *streak_mult = source.streak_mult;
        *streak_missed = source.streak_missed;
        *power_ups_used = source.power_ups_used;
        queue.clone_from(&source.queue);
        *last_cmd = source.last_cmd;
        *first_cmd_seq = source.first_cmd_seq;
    }
}

impl Animal {
    fn new(spawn: (i32, i32)) -> Animal {
        Animal {
            x: spawn.0,
            y: spawn.1,
            spawn_x: spawn.0,
            spawn_y: spawn.1,
            dir: dir::IDLE,
            score: 0,
            captured: 0,
            distance: 0,
            viable: false,
            ticks_on_spawn: 0,
            held: None,
            active: None,
            streak_mult: 1.0,
            streak_missed: 0,
            power_ups_used: 0,
            queue: VecDeque::new(),
            last_cmd: None,
            first_cmd_seq: None,
        }
    }

    #[inline]
    pub fn on_spawn(&self) -> bool {
        self.x == self.spawn_x && self.y == self.spawn_y
    }

    /// `AnimalQueue.Dequeue`: the next queued command, else the last one handed out.
    fn next_command(&mut self) -> Option<(Command, bool)> {
        match self.queue.pop_front() {
            None => self.last_cmd.map(|c| (c, true)),
            Some(command) => {
                self.last_cmd = Some(command);
                Some((command, false))
            }
        }
    }

    /// `ScoreStreak.Reset`.
    fn reset_streak(&mut self) {
        self.streak_mult = 1.0;
        self.streak_missed = 0;
    }

    /// `Animal.Capture`: location and queue only; direction, power-ups and `IsViable` stay.
    fn capture(&mut self) {
        self.captured = self.captured.wrapping_add(1);
        self.x = self.spawn_x;
        self.y = self.spawn_y;
        // AnimalQueue.Clear also forgets the last command.
        self.queue.clear();
        self.last_cmd = None;
        self.reset_streak();
    }
}

/// `Zookeeper`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Zookeeper {
    pub x: i32,
    pub y: i32,
    /// `CurrentDirection`: the direction of the last tick's A* step (set even if unused).
    pub dir: u8,
    /// `CurrentTarget` as an animal index.
    pub target: Option<usize>,
    /// `TicksSinceTargetCalculated`.
    pub ticks_since_target: i32,
}

/// One pellet waiting in `PelletsToRespawn`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Respawn {
    /// The tick in which the pellet comes back.
    pub tick: i32,
    /// Cell index (`y * width + x`).
    pub cell: u32,
}

/// Everything about a game that never changes after start-up. Shared by all clones of a
/// [`Game`], so cloning copies only the dynamic state.
pub struct Shared {
    pub settings: Settings,
    /// `World.Width` / `World.Height`. Always equal: the engine cannot start on a non-square map.
    pub width: i32,
    pub height: i32,
    /// The map at start-up, `cells[y * width + x]`.
    pub initial_cells: Vec<u8>,
    /// `IsTraversable` per cell. Static: walls and spawn cells never change, and everything a
    /// cell can turn into during a game (empty, pellet, power-ups) is traversable.
    pub traversable: Vec<bool>,
    /// `GameStateService._objectSpawnCells`: the cells that were `Empty` or `Pellet` at start-up,
    /// in row-major order.
    pub spawn_cells: Vec<u32>,
    /// `(x, y)` of each entry of [`spawn_cells`](Self::spawn_cells).
    pub spawn_xy: Vec<(i32, i32)>,
    /// `World._animalSpawnPoints`: the four cages ordered by x, then y.
    pub animal_spawns: Vec<(i32, i32)>,
    pub zookeeper_spawn: (i32, i32),
    /// See `Settings::animal_order`.
    pub animal_order: Vec<usize>,
    /// `PowerUpService._powerUpValues`, indexed by `PowerUpType` (all zero for a type that is
    /// not in [`power_up_known`](Self::power_up_known)).
    pub power_up_params: [PowerUpParameters; 4],
    /// Which types `PowerUps.Types` has; using a missing one fails the game
    /// ([`EngineFailure`]).
    pub power_up_known: [bool; 4],
    /// What `NextWeightedValue` iterates over: the types with a positive weight, stably sorted
    /// by weight (ties keep the dictionary order).
    pub weighted_types: Vec<(PowerUpType, i32)>,
    pub weight_total: i32,
    /// What `NextWeightedValue` throws instead of drawing, if the weights do not allow a draw.
    pub weights_failure: Option<EngineFailure>,
    first_steps: FirstStepCache,
}

impl fmt::Debug for Shared {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Shared")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("spawn_cells", &self.spawn_cells.len())
            .finish_non_exhaustive()
    }
}

/// Memo of the zookeepers' A* first steps.
///
/// The engine re-runs A* from every zookeeper to its target every tick and uses only the first
/// step. Walkability never changes, so that step is a pure function of (from, to); it is
/// computed with the exact A* port on first use and shared by all clones of the game.
struct FirstStepCache {
    /// Cell index -> index among the traversable cells, or `NOT_TRAVERSABLE`.
    compact: Vec<u32>,
    count: usize,
    /// `count * count` entries, or empty if that would be too large (then nothing is cached).
    table: Vec<AtomicU8>,
}

const NOT_TRAVERSABLE: u32 = u32::MAX;
const STEP_UNKNOWN: u8 = 0;
const STEP_NO_PATH: u8 = 1;
/// `STEP_DIR_BASE + direction` (`dir::IDLE` for a one-node path).
const STEP_DIR_BASE: u8 = 2;
const MAX_CACHE_ENTRIES: usize = 64 << 20;

impl FirstStepCache {
    fn new(traversable: &[bool]) -> FirstStepCache {
        let mut count = 0usize;
        let compact = traversable
            .iter()
            .map(|&t| {
                if t {
                    count += 1;
                    (count - 1) as u32
                } else {
                    NOT_TRAVERSABLE
                }
            })
            .collect();
        let entries = count.saturating_mul(count);
        let table = if entries <= MAX_CACHE_ENTRIES {
            (0..entries).map(|_| AtomicU8::new(STEP_UNKNOWN)).collect()
        } else {
            Vec::new()
        };
        FirstStepCache {
            compact,
            count,
            table,
        }
    }
}

impl Shared {
    #[inline]
    pub fn index(&self, x: i32, y: i32) -> usize {
        (y * self.width + x) as usize
    }

    #[inline]
    pub fn coords(&self, index: usize) -> (i32, i32) {
        (index as i32 % self.width, index as i32 / self.width)
    }

    /// `World.IsPointInBounds`.
    #[inline]
    pub fn in_bounds(&self, x: i32, y: i32) -> bool {
        x >= 0 && x < self.width && y >= 0 && y < self.height
    }

    /// The direction a zookeeper at `from` takes towards `to`:
    /// `GetDirectionFromPath(AStar.PerformAStarSearch(world, from, to))`, or `None` where the
    /// search returns `null` (target cell not walkable or unreachable). Memoised.
    pub fn zookeeper_step(&self, from: (i32, i32), to: (i32, i32)) -> Option<u8> {
        let cache = &self.first_steps;
        let mut slot = None;
        if !cache.table.is_empty()
            && self.in_bounds(from.0, from.1)
            && self.in_bounds(to.0, to.1)
        {
            let f = cache.compact[self.index(from.0, from.1)];
            let t = cache.compact[self.index(to.0, to.1)];
            if f != NOT_TRAVERSABLE && t != NOT_TRAVERSABLE {
                slot = Some(f as usize * cache.count + t as usize);
            }
        }
        if let Some(slot) = slot {
            // Relaxed is enough: every writer stores the same value for a slot.
            match cache.table[slot].load(Ordering::Relaxed) {
                STEP_UNKNOWN => {}
                STEP_NO_PATH => return None,
                encoded => return Some(encoded - STEP_DIR_BASE),
            }
        }
        let step = self.zookeeper_step_uncached(from, to);
        if let Some(slot) = slot {
            let encoded = match step {
                None => STEP_NO_PATH,
                Some(direction) => STEP_DIR_BASE + direction,
            };
            cache.table[slot].store(encoded, Ordering::Relaxed);
        }
        step
    }

    /// Memory taken by the zookeeper first-step memo of this map (0 if the map is too large to
    /// memoise).
    pub fn first_step_cache_bytes(&self) -> usize {
        self.first_steps.table.len() * std::mem::size_of::<AtomicU8>()
            + self.first_steps.compact.len() * std::mem::size_of::<u32>()
    }

    /// [`zookeeper_step`](Self::zookeeper_step) straight from the A* port, bypassing the memo.
    pub fn zookeeper_step_uncached(&self, from: (i32, i32), to: (i32, i32)) -> Option<u8> {
        thread_local! {
            static SEARCHER: RefCell<Option<AStarSearcher>> = const { RefCell::new(None) };
        }
        let width = self.width;
        let traversable = &self.traversable;
        let walkable = |x: i32, y: i32| traversable[(y * width + x) as usize];
        let step = SEARCHER.with(|slot| {
            let mut slot = slot.borrow_mut();
            let searcher = match &mut *slot {
                Some(s) if s.width() == self.width && s.height() == self.height => s,
                other => other.insert(AStarSearcher::new(self.width, self.height)),
            };
            searcher.first_step(&walkable, from, to)
        })?;
        Some(match step {
            // GetDirectionFromPath: "if (path.Length < 2) return Direction.Idle;"
            FirstStep::Arrived => dir::IDLE,
            // GridCoords.DirectionTo
            FirstStep::Next((nx, ny)) => {
                let (dx, dy) = (nx - from.0, ny - from.1);
                if dx == 0 && dy == 0 {
                    dir::IDLE
                } else if dx == 0 {
                    if dy > 0 {
                        dir::DOWN
                    } else {
                        dir::UP
                    }
                } else if dx > 0 {
                    dir::RIGHT
                } else {
                    dir::LEFT
                }
            }
        })
    }
}

/// `GridCoords + Direction`.
#[inline]
fn step(x: i32, y: i32, direction: u8) -> (i32, i32) {
    match direction {
        dir::UP => (x, y - 1),
        dir::DOWN => (x, y + 1),
        dir::LEFT => (x - 1, y),
        dir::RIGHT => (x + 1, y),
        _ => (x, y),
    }
}

/// `GlobalSeededRandomizer.NormalNextDouble`: Box-Muller, clipped to `[min, max]`.
fn normal_next_double(rng: &mut DotNetRandom, interval: &SpawnIntervals) -> f64 {
    let u1 = 1.0 - rng.next_double();
    let u2 = 1.0 - rng.next_double();
    let rand_std_normal = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).sin();
    let rand_normal = interval.mean as f64 + interval.std_dev * rand_std_normal;
    math_max(math_min(rand_normal, interval.max as f64), interval.min as f64)
}

/// `PowerUpService.GetTimeToNextPowerUp` / `ObstacleService.GetTimeToNextObstacle`:
/// `(int)Math.Round(...)`, i.e. banker's rounding.
fn rounded_interval(rng: &mut DotNetRandom, interval: &SpawnIntervals) -> i32 {
    double_to_int(math_round(normal_next_double(rng, interval)))
}

/// `GetTicksUntilNextZookeeper` / the delay in `GetTicksUntilPelletRespawn`: `(int)` truncates.
fn truncated_interval(rng: &mut DotNetRandom, interval: &SpawnIntervals) -> i32 {
    double_to_int(normal_next_double(rng, interval))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SearchKind {
    PowerUp,
    Obstacle,
}

/// What can disqualify a candidate cell in one spawn-cell search (see
/// [`Game::is_valid_spawn_cell`]).
struct SpawnFilter {
    /// `IsWithinDistanceOfAnimal`: `distance * distance` (C# `int` arithmetic).
    dist_squared: i32,
    /// `IsWithinDistanceOfCellContents` distance.
    box_distance: i32,
    width: i32,
    height: i32,
}

/// Per-thread scratch space of the spawn-cell search, so a search does not allocate.
#[derive(Default)]
struct SearchScratch {
    /// Cells holding the contents the box check looks for.
    blockers: Vec<(i32, i32)>,
    /// 2-D prefix sums of the blocker cells, `(width + 1) * (height + 1)`, built only for long
    /// searches (see [`Game::pick_spawn_cell`]); `prefix_ready` says whether it is current.
    prefix: Vec<u32>,
    prefix_ready: bool,
}

thread_local! {
    static SEARCH_SCRATCH: RefCell<SearchScratch> = RefCell::new(SearchScratch::default());
}

/// A search that has failed this many draws and has more than [`PREFIX_MIN_BLOCKERS`] blocker
/// cells switches from scanning the blocker list to 2-D prefix sums (O(1) per draw).
const PREFIX_AFTER_DRAWS: u32 = 8;
const PREFIX_MIN_BLOCKERS: usize = 12;

/// Where the draw limits of a tick's spawn-cell searches come from.
struct Caps<'a> {
    replay: &'a [u32],
    next: usize,
    default: u32,
}

impl Caps<'_> {
    fn take(&mut self) -> u32 {
        let cap = self.replay.get(self.next).copied().unwrap_or(self.default);
        self.next += 1;
        cap
    }
}

/// 2-D prefix sums of the blocker cells of a search: `prefix[(y + 1) * (w + 1) + x + 1]` is the
/// number of blockers in `[0, x] x [0, y]`.
fn build_prefix(filter: &SpawnFilter, scratch: &mut SearchScratch) {
    let (w, h) = (filter.width as usize, filter.height as usize);
    let stride = w + 1;
    let SearchScratch {
        blockers,
        prefix,
        prefix_ready,
    } = scratch;
    prefix.clear();
    prefix.resize(stride * (h + 1), 0);
    for &(bx, by) in blockers.iter() {
        prefix[(by as usize + 1) * stride + bx as usize + 1] += 1;
    }
    for y in 1..=h {
        let mut row = 0u32;
        for x in 1..=w {
            row += prefix[y * stride + x];
            prefix[y * stride + x] = prefix[(y - 1) * stride + x] + row;
        }
    }
    *prefix_ready = true;
}

/// The complete dynamic state of a game. `clone()` copies exactly this; the static per-map
/// data sits behind [`Game::shared`]. `clone_from()` reuses the target's buffers, so copying
/// into a scratch game that is kept around does not allocate.
#[derive(Debug)]
pub struct Game {
    pub shared: Arc<Shared>,
    /// `GameStateService.TickCounter`: number of completed ticks.
    pub tick: i32,
    /// `World.Cells` as [`cell`] values, `cells[y * width + x]`.
    pub cells: Vec<u8>,
    /// Number of `Pellet` cells (the game ends when it reaches zero). Kept by [`Game::set_cell`].
    pub pellet_count: u32,
    /// Animals in registration order (animal `i` sits on the `i`-th spawn point).
    pub animals: Vec<Animal>,
    /// Zookeepers in spawn order (the engine's dictionary enumeration order).
    pub zookeepers: Vec<Zookeeper>,
    /// `_ticksUntilNextPowerUpSpawn`.
    pub ticks_until_powerup: i32,
    /// `_ticksUntilNextObstacleSpawn`.
    pub ticks_until_obstacle: i32,
    /// `_ticksUntilNextZookeeperSpawn`; only counts down while fewer than the maximum exist.
    pub ticks_until_zookeeper: i32,
    /// `PelletsToRespawn`, sorted by tick; pellets of the same tick in insertion order.
    pub respawn: Vec<Respawn>,
    /// The engine's `GlobalSeededRandomizer`.
    pub rng: DotNetRandom,
    /// The stamp the next enqueued command gets.
    pub next_seq: u64,
    /// The game loop has returned; further ticks do nothing.
    pub game_over: bool,
    /// Draw limit of a spawn-cell search in [`Game::tick`] (see [`DEFAULT_SEARCH_CAP`]).
    pub search_cap: u32,
    /// [`events`] flags of the last tick.
    pub events: u64,
    /// The exception that ended the game, if the engine threw one ([`game_over`] is then set,
    /// and the state is the one at the throw, part way through the tick).
    ///
    /// [`game_over`]: Self::game_over
    pub failure: Option<EngineFailure>,
}

impl Clone for Game {
    fn clone(&self) -> Game {
        Game {
            shared: self.shared.clone(),
            tick: self.tick,
            cells: self.cells.clone(),
            pellet_count: self.pellet_count,
            animals: self.animals.clone(),
            zookeepers: self.zookeepers.clone(),
            ticks_until_powerup: self.ticks_until_powerup,
            ticks_until_obstacle: self.ticks_until_obstacle,
            ticks_until_zookeeper: self.ticks_until_zookeeper,
            respawn: self.respawn.clone(),
            rng: self.rng.clone(),
            next_seq: self.next_seq,
            game_over: self.game_over,
            search_cap: self.search_cap,
            events: self.events,
            failure: self.failure,
        }
    }

    fn clone_from(&mut self, source: &Game) {
        let Game {
            shared,
            tick,
            cells,
            pellet_count,
            animals,
            zookeepers,
            ticks_until_powerup,
            ticks_until_obstacle,
            ticks_until_zookeeper,
            respawn,
            rng,
            next_seq,
            game_over,
            search_cap,
            events,
            failure,
        } = self;
        if !Arc::ptr_eq(shared, &source.shared) {
            *shared = source.shared.clone();
        }
        *tick = source.tick;
        cells.clone_from(&source.cells);
        *pellet_count = source.pellet_count;
        animals.clone_from(&source.animals);
        zookeepers.clone_from(&source.zookeepers);
        *ticks_until_powerup = source.ticks_until_powerup;
        *ticks_until_obstacle = source.ticks_until_obstacle;
        *ticks_until_zookeeper = source.ticks_until_zookeeper;
        respawn.clone_from(&source.respawn);
        rng.clone_from(&source.rng);
        *next_seq = source.next_seq;
        *game_over = source.game_over;
        *search_cap = source.search_cap;
        *events = source.events;
        *failure = source.failure;
    }
}

impl Game {
    /// Starts a game exactly like the engine does for `GlobalSeededRandomizer(seed)`.
    ///
    /// Panics where [`Game::try_new`] returns an error.
    pub fn new(settings: &Settings, seed: i32) -> Game {
        match Game::try_new(settings, seed) {
            Ok(game) => game,
            Err(e) => panic!("Game::new: {e}"),
        }
    }

    /// The engine's start-up sequence: `new GlobalSeededRandomizer(seed)`, the
    /// `GameStateService` constructor (map, then the three spawn timers), registration of
    /// `NumberOfBots` animals, and `WorkerService`'s first `AddZookeeper()`.
    pub fn try_new(settings: &Settings, seed: i32) -> Result<Game, GameError> {
        let mut rng = DotNetRandom::new(seed);

        // --- GameStateService constructor ---
        // var mapConfig = _gameSettings.WorldMap.Split(':');
        let mut map_config = settings.world_map.split(':');
        let kind = map_config.next().unwrap_or("");
        let argument = map_config.next();
        let missing = || GameError::WorldMap(format!("'{}' has no ':' part", settings.world_map));
        let map_string = match kind {
            "file" => {
                let path = argument.ok_or_else(missing)?;
                // File.ReadAllText: a byte order mark is dropped (the starter worlds have one).
                let bytes = std::fs::read(path)
                    .map_err(|e| GameError::WorldMap(format!("cannot read {path}: {e}")))?;
                read_all_text(&bytes)
            }
            "string" => argument.ok_or_else(missing)?.to_string(),
            // "generate" => GenerateMap(mapConfig[1], _globalRandomizer.Next())
            "generate" => {
                let values = argument.ok_or_else(missing)?;
                generate_map_string(values, rng.next())?
            }
            _ => return Err(GameError::WorldMap("Error reading world map".to_string())),
        };

        // --- World constructor ---
        let (width, height, initial_cells) = map_from_string(&map_string)?;
        let at = |x: i32, y: i32| initial_cells[(y * width + x) as usize];
        // Both lists are built with x in the outer loop and y in the inner one.
        let mut zookeeper_spawns = Vec::new();
        let mut animal_spawns = Vec::new();
        for x in 0..width {
            for y in 0..height {
                match at(x, y) {
                    cell::ZOOKEEPER_SPAWN => zookeeper_spawns.push((x, y)),
                    cell::ANIMAL_SPAWN => animal_spawns.push((x, y)),
                    _ => {}
                }
            }
        }
        if zookeeper_spawns.len() != 1 {
            return Err(GameError::Map(
                "Exactly one zookeeper spawn point required".to_string(),
            ));
        }
        if animal_spawns.len() != 4 {
            return Err(GameError::Map(
                "Exactly four animal spawn points required".to_string(),
            ));
        }
        // `World` stores the cells as [width, height] but reports Width = GetLength(1) and
        // Height = GetLength(0), and `_objectSpawnCells` indexes them the other way round, so
        // the GameStateService constructor throws IndexOutOfRange for every non-square map.
        if width != height {
            return Err(GameError::Map(format!(
                "the engine cannot start on a non-square map ({width}x{height})"
            )));
        }

        // _objectSpawnCells: row outer, column inner.
        let spawn_cells: Vec<u32> = (0..initial_cells.len() as u32)
            .filter(|&i| matches!(initial_cells[i as usize], cell::EMPTY | cell::PELLET))
            .collect();
        // An empty list is accepted; the first spawn search throws (EngineFailure::NoSpawnCells).

        // --- PowerUpService constructor / what its methods need ---
        let mut power_up_params = [None; 4];
        for (kind, params) in &settings.power_ups.types {
            if power_up_params[*kind as usize].replace(*params).is_some() {
                return Err(GameError::Settings(format!(
                    "power-up type {} listed twice",
                    kind.name()
                )));
            }
        }
        // The engine looks the types up while playing (BigMooseJuice whenever a pellet is
        // eaten, PowerPellet for a power pellet, a held type when it is used) and throws then
        // if one is missing (EngineFailure::MissingPowerUpType / UnknownActivePowerUp).
        let power_up_known = power_up_params.map(|p| p.is_some());
        let params = power_up_params.map(|p| p.unwrap_or_default());
        // NextWeightedValue: .Where(kv => kv.Value > 0).OrderBy(v => v.Value) (a stable sort)
        let mut weighted_types: Vec<(PowerUpType, i32)> = settings
            .power_ups
            .types
            .iter()
            .filter(|(_, p)| p.rarity_weight > 0)
            .map(|(kind, p)| (*kind, p.rarity_weight))
            .collect();
        weighted_types.sort_by_key(|&(_, weight)| weight);
        // Thrown by NextWeightedValue when a power-up is about to be placed.
        let total = weighted_types
            .iter()
            .try_fold(0i32, |sum, &(_, weight)| sum.checked_add(weight));
        let (weight_total, weights_failure) = match total {
            _ if weighted_types.is_empty() => (0, Some(EngineFailure::NoPositiveWeights)),
            None => (0, Some(EngineFailure::WeightSumOverflow)),
            Some(total) => (total, None),
        };

        // --- animals ---
        if !(0..=MAX_ANIMALS as i32).contains(&settings.number_of_bots) {
            return Err(GameError::Settings(format!(
                "NumberOfBots must be 0..=4 (a map has four animal spawn points), got {}",
                settings.number_of_bots
            )));
        }
        let animal_count = settings.number_of_bots as usize;
        let animal_order = settings.effective_animal_order();
        let mut seen = [false; MAX_ANIMALS];
        let is_permutation = animal_order.len() == animal_count
            && animal_order
                .iter()
                .all(|&i| i < animal_count && !std::mem::replace(&mut seen[i], true));
        if !is_permutation {
            return Err(GameError::Settings(format!(
                "animal_order {animal_order:?} is not a permutation of 0..{animal_count}"
            )));
        }

        // _ticksUntilNextPowerUpSpawn = _powerUpService.GetTimeToNextPowerUp();
        // _ticksUntilNextObstacleSpawn = _obstacleService.GetTimeToNextObstacle();
        // _ticksUntilNextZookeeperSpawn = GetTicksUntilNextZookeeper();
        let ticks_until_powerup = rounded_interval(&mut rng, &settings.power_ups.spawn_interval);
        let ticks_until_obstacle = rounded_interval(&mut rng, &settings.obstacles.spawn_interval);
        let ticks_until_zookeeper =
            truncated_interval(&mut rng, &settings.zookeepers.spawn_interval);

        // World.AddAnimal: the i-th animal gets _animalSpawnPoints[i].
        let animals = animal_spawns[..animal_count]
            .iter()
            .map(|&spawn| Animal::new(spawn))
            .collect();
        // WorkerService.ExecuteAsync: "Add one zookeeper to game world for a start"
        let zookeeper_spawn = zookeeper_spawns[0];
        let zookeepers = vec![Zookeeper {
            x: zookeeper_spawn.0,
            y: zookeeper_spawn.1,
            dir: dir::IDLE,
            target: None,
            ticks_since_target: 0,
        }];

        let traversable: Vec<bool> = initial_cells
            .iter()
            .map(|&c| cell::is_traversable(c))
            .collect();
        let pellet_count = initial_cells.iter().filter(|&&c| c == cell::PELLET).count() as u32;
        let spawn_xy = spawn_cells
            .iter()
            .map(|&i| (i as i32 % width, i as i32 / width))
            .collect();
        let shared = Shared {
            settings: settings.clone(),
            width,
            height,
            first_steps: FirstStepCache::new(&traversable),
            traversable,
            spawn_cells,
            spawn_xy,
            animal_spawns,
            zookeeper_spawn,
            animal_order,
            power_up_params: params,
            power_up_known,
            weighted_types,
            weight_total,
            weights_failure,
            initial_cells: initial_cells.clone(),
        };
        Ok(Game {
            shared: Arc::new(shared),
            tick: 0,
            cells: initial_cells,
            pellet_count,
            animals,
            zookeepers,
            ticks_until_powerup,
            ticks_until_obstacle,
            ticks_until_zookeeper,
            respawn: Vec::new(),
            rng,
            next_seq: 0,
            game_over: false,
            search_cap: DEFAULT_SEARCH_CAP,
            events: 0,
            failure: None,
        })
    }

    #[inline]
    pub fn width(&self) -> i32 {
        self.shared.width
    }

    #[inline]
    pub fn height(&self) -> i32 {
        self.shared.height
    }

    #[inline]
    pub fn settings(&self) -> &Settings {
        &self.shared.settings
    }

    /// `World.GetCellContents(x, y)`.
    #[inline]
    pub fn cell(&self, x: i32, y: i32) -> u8 {
        self.cells[self.shared.index(x, y)]
    }

    /// `World.SetCellContents`, keeping [`pellet_count`](Self::pellet_count) in step.
    #[inline]
    pub fn set_cell(&mut self, index: usize, contents: u8) {
        let old = std::mem::replace(&mut self.cells[index], contents);
        debug_assert_eq!(
            cell::is_traversable(old),
            cell::is_traversable(contents),
            "walkability is assumed static (zookeeper step memo)"
        );
        if old == cell::PELLET {
            self.pellet_count -= 1;
        }
        if contents == cell::PELLET {
            self.pellet_count += 1;
        }
    }

    /// `BotHub.BotCommand` + `GameStateService.EnqueueCommand` + `Animal.AddCommand`.
    ///
    /// Returns the queue length after the command was added, or `None` if it was not: unknown
    /// animal, undefined action (dropped by the hub before it reaches the game), or a full
    /// queue. Calls are stamped in call order, which is the order ties are broken in when
    /// several animals act in one tick.
    pub fn enqueue(&mut self, animal: usize, action: u8) -> Option<usize> {
        // if (!Enum.IsDefined(typeof(BotAction), botCommand.Action)) return;
        if !(action::UP..=action::USE_ITEM).contains(&action) {
            return None;
        }
        let max_actions = self.shared.settings.command_queue_size;
        let animal = self.animals.get_mut(animal)?;
        // new AnimalCommand(botId, action): TimeStamp = DateTime.UtcNow
        let command = Command {
            action,
            seq: self.next_seq,
        };
        self.next_seq += 1;
        // FirstCommandTimeStamp ??= command.TimeStamp;   (before the capacity check)
        animal.first_cmd_seq.get_or_insert(command.seq);
        // AnimalQueue.Enqueue: "if (_actionQueue.Count > _maxActions) return error", so the
        // queue takes one command more than CommandQueueSize.
        if animal.queue.len() as i64 > max_actions as i64 {
            return None;
        }
        animal.queue.push_back(command);
        Some(animal.queue.len())
    }

    /// One engine tick (one iteration of `WorkerService.GameLoop`). Every spawn-cell search
    /// gives up after [`search_cap`](Self::search_cap) draws. Returns `true` once the game is
    /// over.
    pub fn tick(&mut self) -> bool {
        self.tick_replay(&[])
    }

    /// [`tick`](Self::tick) with a draw limit per spawn-cell search of this tick, in the order
    /// the searches happen (power-up first, then obstacle), as read from the real engine's RNG
    /// log. Searches beyond the list fall back to [`search_cap`](Self::search_cap).
    ///
    /// If the engine throws in this tick ([`EngineFailure`]), the tick stops there,
    /// [`failure`](Self::failure) is set and the game is over.
    pub fn tick_replay(&mut self, search_caps: &[u32]) -> bool {
        if self.game_over {
            return true;
        }
        self.events = 0;
        let mut caps = Caps {
            replay: search_caps,
            next: 0,
            default: self.search_cap,
        };
        if let Err(failure) = self.tick_body(&mut caps) {
            self.failure = Some(failure);
            self.game_over = true;
        }
        self.game_over
    }

    /// `WorkerService.GameLoop`, one iteration.
    fn tick_body(&mut self, caps: &mut Caps) -> Result<(), EngineFailure> {

        self.tick = self.tick.wrapping_add(1);

        // Step 1: Pop first command off each animal's queue
        let blank = Command { action: 0, seq: 0 };
        let mut commands = [(blank, 0usize); MAX_ANIMALS];
        let mut command_count = 0;
        let mut without_commands = [0usize; MAX_ANIMALS];
        let mut without_count = 0;
        for k in 0..self.shared.animal_order.len() {
            let i = self.shared.animal_order[k];
            match self.animals[i].next_command() {
                None => {
                    without_commands[without_count] = i;
                    without_count += 1;
                }
                Some((command, repeated)) => {
                    commands[command_count] = (command, i);
                    command_count += 1;
                    if repeated {
                        self.events |= events::COMMAND_REPEATED;
                        if command.action == action::USE_ITEM {
                            self.events |= events::USE_ITEM_REPEATED;
                        }
                    }
                }
            }
        }

        // Step 2: Sort all commands by time. (List.Sort is an insertion sort for so few
        // elements, hence stable; stamps are unique here anyway.)
        commands[..command_count].sort_by_key(|&(command, _)| command.seq);

        // Step 3: Iterate over animal command
        for &(command, i) in &commands[..command_count] {
            if command.action == action::USE_ITEM {
                // Step 4a: Use active power up. The animal still moves below, in the
                // direction it already had.
                self.activate_power_up(i)?;
            } else {
                // Step 4b: Set direction
                self.animals[i].dir = command.action;
            }
            // Step 5: Set new position
            let before = (self.animals[i].x, self.animals[i].y);
            self.move_animal(i);
            let moved = before != (self.animals[i].x, self.animals[i].y);
            // Step 6: Apply consequences of movement
            self.apply_animal_consequences(i, moved)?;
            // Step 7: Update viability
            self.animals[i].viable = !self.animals[i].on_spawn();
            // Step 8: Process power ups
            self.process_power_ups(i)?;
        }

        // Step 3b: Iterate over animals for which no command was received
        for &i in &without_commands[..without_count] {
            self.events |= events::NO_COMMAND;
            self.apply_animal_consequences(i, false)?;
            self.animals[i].viable = !self.animals[i].on_spawn();
            self.process_power_ups(i)?;
        }

        // Step 9: Iterate over zookeepers
        for z in 0..self.zookeepers.len() {
            // Step 10: Calculate new direction
            let direction = self.calculate_zookeeper_direction(z);
            self.zookeepers[z].dir = direction;
            // Step 11: Set new position
            self.move_zookeeper(z);
            // Step 12: Apply consequences
            self.apply_zookeeper_consequences(z);
        }

        // Step 13: Process spawning
        self.process_spawning(caps)?;

        // Step 14: Check end conditions
        if self.pellet_count == 0 {
            self.events |= events::ENDED_NO_PELLETS;
            self.game_over = true;
        }
        if self.tick >= self.shared.settings.max_ticks {
            self.events |= events::ENDED_MAX_TICKS;
            self.game_over = true;
        }
        Ok(())
    }

    /// `PowerUps.Types[kind]` / `_powerUpValues[kind]`.
    #[inline]
    fn power_up_param(&self, kind: PowerUpType) -> Result<PowerUpParameters, EngineFailure> {
        if self.shared.power_up_known[kind as usize] {
            Ok(self.shared.power_up_params[kind as usize])
        } else {
            Err(EngineFailure::MissingPowerUpType(kind))
        }
    }

    // ---- animals ------------------------------------------------------------------------------

    /// `GameStateService.ActivatePowerUp`.
    fn activate_power_up(&mut self, i: usize) -> Result<(), EngineFailure> {
        let Some(kind) = self.animals[i].held else {
            self.events |= events::USE_NOTHING;
            return Ok(());
        };
        // PowerUpService.GetActivePowerUp: TryGetValue, else ArgumentException.
        if !self.shared.power_up_known[kind as usize] {
            return Err(EngineFailure::UnknownActivePowerUp);
        }
        let animal = &mut self.animals[i];
        if animal.active.is_some() {
            self.events |= events::USE_REPLACED_ACTIVE;
        }
        self.events |= match kind {
            PowerUpType::ChameleonCloak => events::USE_CLOAK,
            PowerUpType::Scavenger => events::USE_SCAVENGER,
            PowerUpType::BigMooseJuice => events::USE_BMJ,
            PowerUpType::PowerPellet => 0,
        };
        // PowerUpService.GetActivePowerUp
        let params = self.shared.power_up_params[kind as usize];
        animal.active = Some(ActivePowerUp {
            kind,
            ticks_remaining: params.duration,
            value: params.value as f64,
        });
        animal.held = None;
        animal.power_ups_used = animal.power_ups_used.wrapping_add(1);
        Ok(())
    }

    /// `GameStateService.MoveAnimal` + `Animal.SetLocation`.
    fn move_animal(&mut self, i: usize) {
        let (width, height) = (self.shared.width, self.shared.height);
        let animal = &self.animals[i];
        let (raw_x, raw_y) = step(animal.x, animal.y, animal.dir);
        // Wrap around if the map allows it
        let mut new_x = (raw_x + width) % width;
        let mut new_y = (raw_y + height) % height;
        if !cell::is_traversable(self.cells[(new_y * width + new_x) as usize]) {
            new_x = animal.x;
            new_y = animal.y;
            if animal.dir != dir::IDLE {
                self.events |= events::MOVE_BLOCKED;
            }
        } else if (new_x, new_y) != (raw_x, raw_y) {
            self.events |= match animal.dir {
                dir::UP => events::WRAP_UP,
                dir::DOWN => events::WRAP_DOWN,
                dir::LEFT => events::WRAP_LEFT,
                _ => events::WRAP_RIGHT,
            };
        }
        let animal = &mut self.animals[i];
        if new_x != animal.x || new_y != animal.y {
            animal.distance = animal.distance.wrapping_add(1);
        }
        animal.x = new_x;
        animal.y = new_y;
    }

    /// `Animal.AddToScore` + `ScoreStreak.Grow`.
    fn add_to_score(&mut self, i: usize, points: i32, multiplier: f64) {
        let streak = self.shared.settings.score_streak;
        let animal = &mut self.animals[i];
        if matches!(animal.active, Some(active) if active.kind == PowerUpType::BigMooseJuice) {
            // Score += (int)(points * multiplier);  -- on top of the normal points below
            animal.score = animal
                .score
                .wrapping_add(double_to_int(points as f64 * multiplier));
            self.events |= events::BMJ_BONUS;
        }
        animal.score = animal
            .score
            .wrapping_add(double_to_int(points as f64 * animal.streak_mult));
        animal.streak_mult = math_min(
            animal.streak_mult + streak.multiplier_growth_factor,
            streak.max,
        );
        animal.streak_missed = 0;
    }

    /// `GameStateService.GetPowerPelletScore`.
    fn power_pellet_score(&self) -> Result<i32, EngineFailure> {
        let power_pellet = self.power_up_param(PowerUpType::PowerPellet)?;
        Ok(self
            .shared
            .settings
            .points_per_pellet
            .wrapping_mul(power_pellet.value))
    }

    /// The score after a capture: `(int)(Score * (100 - ScoreLossPercentage) / 100.0)`
    /// (an `int` product, divided as a double, truncated).
    fn score_after_capture(&self, score: i32) -> i32 {
        let kept = 100i32.wrapping_sub(self.shared.settings.score_loss_percentage);
        double_to_int(score.wrapping_mul(kept) as f64 / 100.0)
    }

    /// `WorkerService.ApplyAnimalConsequences`. `moved` only feeds [`events`].
    fn apply_animal_consequences(&mut self, i: usize, moved: bool) -> Result<(), EngineFailure> {
        // Is the animal on its spawn point?
        if self.animals[i].on_spawn() {
            self.animals[i].ticks_on_spawn = self.animals[i].ticks_on_spawn.wrapping_add(1);
            return Ok(());
        }

        let (x, y) = (self.animals[i].x, self.animals[i].y);
        let index = self.shared.index(x, y);
        let contents = self.cells[index];

        // Did the animal collect a pellet?
        if contents == cell::PELLET {
            // _gameSettings.PowerUps.Types["BigMooseJuice"].Value
            let big_moose_juice = self.power_up_param(PowerUpType::BigMooseJuice)?;
            self.events |= events::PELLET_EATEN;
            let points = self.shared.settings.points_per_pellet;
            self.add_to_score(i, points, big_moose_juice.value as f64);
            self.set_cell(index, cell::EMPTY);

            // adding pellet to list to be respawned
            let interval = self.shared.settings.pellet_respawn.spawn_interval;
            let respawn_tick = self
                .tick
                .wrapping_add(truncated_interval(&mut self.rng, &interval));
            // Sorted by tick, behind the pellets already waiting for the same tick.
            let position = self.respawn.partition_point(|r| r.tick <= respawn_tick);
            self.respawn.insert(
                position,
                Respawn {
                    tick: respawn_tick,
                    cell: index as u32,
                },
            );
        } else {
            // ScoreStreak.CoolDown: every tick off the cage that is not a pellet counts,
            // including standing still and eating a power pellet.
            let grace = self.shared.settings.score_streak.reset_grace;
            let animal = &mut self.animals[i];
            animal.streak_missed = animal.streak_missed.wrapping_add(1);
            if animal.streak_missed > grace {
                if animal.streak_mult != 1.0 {
                    self.events |= events::STREAK_RESET;
                }
                animal.reset_streak();
            }
        }

        // Did the animal collect a power pellet?
        if contents == cell::POWER_PELLET {
            // GetPowerPelletScore() is evaluated first and throws for a missing PowerPellet.
            let points = self.power_pellet_score()?;
            let power_pellet = self.power_up_param(PowerUpType::PowerPellet)?;
            self.events |= events::POWER_PELLET_EATEN;
            self.add_to_score(i, points, power_pellet.value as f64);
            self.set_cell(index, cell::EMPTY);
        }

        if matches!(
            contents,
            cell::SCAVENGER | cell::CHAMELEON_CLOAK | cell::BIG_MOOSE_JUICE
        ) {
            if self.animals[i].held.is_none() {
                self.events |= match contents {
                    cell::SCAVENGER => events::PICKUP_SCAVENGER,
                    cell::CHAMELEON_CLOAK => events::PICKUP_CLOAK,
                    _ => events::PICKUP_BMJ,
                };
                self.animals[i].held = PowerUpType::from_cell(contents);
                self.set_cell(index, cell::EMPTY);
            } else {
                self.events |= events::PICKUP_REFUSED;
            }
        }

        // Did the animal run into a zookeeper?
        if self.zookeepers.iter().any(|z| z.x == x && z.y == y) {
            self.events |= events::CAPTURE_ANIMAL_MOVED;
            if !moved {
                self.events |= events::CAPTURE_WITHOUT_MOVING;
            }
            if self.animals[i].active.is_some() {
                self.events |= events::CAPTURE_WHILE_ACTIVE;
            }
            self.animals[i].score = self.score_after_capture(self.animals[i].score);
            self.animals[i].capture();
        }
        Ok(())
    }

    /// `GameStateService.ProcessPowerUps`.
    fn process_power_ups(&mut self, i: usize) -> Result<(), EngineFailure> {
        let Some(active) = self.animals[i].active else {
            return Ok(());
        };
        match active.kind {
            PowerUpType::Scavenger => self.process_scavenger(i, active)?,
            // ProcessChameleonCloak
            PowerUpType::ChameleonCloak => self.animals[i].viable = false,
            PowerUpType::BigMooseJuice => {}
            PowerUpType::PowerPellet => {
                // The C# deactivates and throws ("not processable"). Unreachable through the
                // game rules: a power pellet is never held, so it is never activated.
                self.animals[i].active = None;
                return Ok(());
            }
        }

        let animal = &mut self.animals[i];
        if let Some(active) = &mut animal.active {
            active.ticks_remaining = active.ticks_remaining.wrapping_sub(1);
            if active.ticks_remaining <= 0 {
                self.events |= match active.kind {
                    PowerUpType::ChameleonCloak => events::EXPIRE_CLOAK,
                    PowerUpType::Scavenger => events::EXPIRE_SCAVENGER,
                    _ => events::EXPIRE_BMJ,
                };
                animal.active = None;
            }
        }
        Ok(())
    }

    /// `GameStateService.ProcessScavenger`: every pellet and power pellet in the box around
    /// the animal is *scored*, each as its own `AddToScore` (so the streak grows per pellet),
    /// and all of them stay on the map.
    fn process_scavenger(&mut self, i: usize, active: ActivePowerUp) -> Result<(), EngineFailure> {
        let value = double_to_int(active.value);
        let (width, height) = (self.shared.width, self.shared.height);
        let (x, y) = (self.animals[i].x, self.animals[i].y);
        if self.animals[i].on_spawn() {
            self.events |= events::SCAVENGER_IN_CAGE;
        }
        let start_x = 0.max(x.wrapping_sub(value));
        let end_x = (width - 1).min(x.wrapping_add(value));
        let start_y = 0.max(y.wrapping_sub(value));
        let end_y = (height - 1).min(y.wrapping_add(value));

        let points_per_pellet = self.shared.settings.points_per_pellet;
        // x outer, y inner: the order matters because each pellet is truncated separately at
        // a growing multiplier. Both kinds use the Big Moose Juice value as multiplier (no
        // effect, since the active power-up is the scavenger); the lookups happen per cell,
        // GetPowerPelletScore() before Types["BigMooseJuice"].
        for cx in start_x..=end_x {
            for cy in start_y..=end_y {
                match self.cells[(cy * width + cx) as usize] {
                    cell::PELLET => {
                        let multiplier = self.power_up_param(PowerUpType::BigMooseJuice)?.value;
                        self.add_to_score(i, points_per_pellet, multiplier as f64);
                        self.events |= events::SCAVENGER_SCORED;
                    }
                    cell::POWER_PELLET => {
                        let points = self.power_pellet_score()?;
                        let multiplier = self.power_up_param(PowerUpType::BigMooseJuice)?.value;
                        self.add_to_score(i, points, multiplier as f64);
                        self.events |= events::SCAVENGER_SCORED;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    // ---- zookeepers ---------------------------------------------------------------------------

    /// `ZookeeperService.CalculateZookeeperDirection`.
    fn calculate_zookeeper_direction(&mut self, z: usize) -> u8 {
        // zookeeper.CurrentTarget ??= PickTargetAnimal(zookeeper, world, animals);
        if self.zookeepers[z].target.is_none() {
            self.zookeepers[z].target = self.pick_target_animal(z);
            if self.zookeepers[z].target.is_some() {
                self.events |= events::ZK_TARGET_PICKED;
            }
        }
        let Some(target) = self.zookeepers[z].target else {
            return dir::IDLE;
        };
        let animal = &self.animals[target];
        if !animal.viable {
            // The retarget counter keeps its value here.
            self.events |= events::ZK_TARGET_NOT_VIABLE;
            if matches!(animal.active, Some(a) if a.kind == PowerUpType::ChameleonCloak) {
                self.events |= events::ZK_TARGET_CLOAKED;
            }
            self.zookeepers[z].target = None;
            return dir::IDLE;
        }

        let from = (self.zookeepers[z].x, self.zookeepers[z].y);
        let Some(direction) = self.shared.zookeeper_step(from, (animal.x, animal.y)) else {
            // Can't calculate a path to target, so we should pick another target.
            self.events |= events::ZK_NO_PATH;
            self.zookeepers[z].target = None;
            return dir::IDLE;
        };
        if direction == dir::IDLE {
            self.events |= events::ZK_ARRIVED;
        }

        let retarget = self.shared.settings.ticks_between_zookeeper_retarget;
        let zookeeper = &mut self.zookeepers[z];
        zookeeper.ticks_since_target = zookeeper.ticks_since_target.wrapping_add(1);
        if zookeeper.ticks_since_target >= retarget {
            self.events |= events::ZK_TARGET_EXPIRED;
            zookeeper.target = None;
            zookeeper.ticks_since_target = 0;
        }
        direction
    }

    /// `ZookeeperService.PickTargetAnimal`: the viable animal with the strictly smallest
    /// Manhattan distance; no target when the smallest distance is shared.
    fn pick_target_animal(&mut self, z: usize) -> Option<usize> {
        let (zx, zy) = (self.zookeepers[z].x, self.zookeepers[z].y);
        let mut valid = [0usize; MAX_ANIMALS];
        let mut count = 0;
        for &i in &self.shared.animal_order {
            if self.animals[i].viable {
                valid[count] = i;
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        if count == 1 {
            return Some(valid[0]);
        }
        let animals = &self.animals;
        let distance = |i: usize| ((zx - animals[i].x).abs() + (zy - animals[i].y).abs()) as f64;
        // validAnimals.OrderBy(distance).First(): the first of the nearest ones.
        let mut first = valid[0];
        for &i in &valid[1..count] {
            if distance(i) < distance(first) {
                first = i;
            }
        }
        // "If there is a tie for first place, we don't pick one."  (FloatingPoint.RoughlyEqual)
        let nearest = distance(first);
        let ties = valid[..count]
            .iter()
            .filter(|&&i| (distance(i) - nearest).abs() < 1e-10)
            .count();
        if ties > 1 {
            self.events |= events::ZK_TARGET_TIE;
            return None;
        }
        Some(first)
    }

    /// `GameStateService.MoveZookeeper`: no wrap-around for zookeepers.
    fn move_zookeeper(&mut self, z: usize) {
        let zookeeper = &self.zookeepers[z];
        let (new_x, new_y) = step(zookeeper.x, zookeeper.y, zookeeper.dir);
        if self.shared.in_bounds(new_x, new_y)
            && cell::is_traversable(self.cells[self.shared.index(new_x, new_y)])
        {
            let zookeeper = &mut self.zookeepers[z];
            zookeeper.x = new_x;
            zookeeper.y = new_y;
        }
    }

    /// `WorkerService.ApplyZookeeperConsequences`: every animal on the zookeeper's cell is
    /// captured. `IsViable` is not touched here.
    fn apply_zookeeper_consequences(&mut self, z: usize) {
        let (zx, zy) = (self.zookeepers[z].x, self.zookeepers[z].y);
        let mut captured = 0;
        for k in 0..self.shared.animal_order.len() {
            let i = self.shared.animal_order[k];
            if self.animals[i].x != zx || self.animals[i].y != zy {
                continue;
            }
            captured += 1;
            if self.animals[i].active.is_some() {
                self.events |= events::CAPTURE_WHILE_ACTIVE;
            }
            self.animals[i].score = self.score_after_capture(self.animals[i].score);
            self.animals[i].capture();
            // animal.IncrementTimeOnSpawn();  (only on this path, not when the animal moved)
            self.animals[i].ticks_on_spawn = self.animals[i].ticks_on_spawn.wrapping_add(1);
        }
        if captured >= 1 {
            self.events |= events::CAPTURE_ZOOKEEPER_MOVED;
        }
        if captured >= 2 {
            self.events |= events::CAPTURE_MULTI;
        }
    }

    // ---- spawning -----------------------------------------------------------------------------

    /// `GameStateService.ProcessSpawning`.
    fn process_spawning(&mut self, caps: &mut Caps) -> Result<(), EngineFailure> {
        self.process_power_up_spawning(caps)?;
        self.process_obstacle_spawning(caps)?;
        if !self.respawn.is_empty() {
            self.process_pellet_spawning();
        }
        if self.zookeepers.len() as i64 >= self.shared.settings.zookeepers.max as i64 {
            return Ok(());
        }
        self.process_zookeeper_spawning();
        Ok(())
    }

    fn process_power_up_spawning(&mut self, caps: &mut Caps) -> Result<(), EngineFailure> {
        self.ticks_until_powerup = self.ticks_until_powerup.wrapping_sub(1);
        if self.ticks_until_powerup > 0 {
            return Ok(());
        }
        let interval = self.shared.settings.power_ups.spawn_interval;
        let Some(spawn_point) = self.pick_spawn_cell(SearchKind::PowerUp, caps.take())? else {
            // "Spawning power up failed."
            self.events |= events::POWER_UP_SEARCH_FAILED;
            self.ticks_until_powerup = rounded_interval(&mut self.rng, &interval);
            return Ok(());
        };
        let power_up = self.spawn_power_up()?;
        if self.cells[spawn_point] == cell::PELLET {
            self.events |= events::POWER_UP_ON_PELLET;
        }
        self.set_cell(spawn_point, power_up.cell());
        self.events |= events::POWER_UP_SPAWNED;
        self.ticks_until_powerup = rounded_interval(&mut self.rng, &interval);
        Ok(())
    }

    /// Obstacles are not implemented in the engine ("TODO: Spawn obstacle."), but the timer
    /// and the cell search run and draw random numbers.
    fn process_obstacle_spawning(&mut self, caps: &mut Caps) -> Result<(), EngineFailure> {
        self.ticks_until_obstacle = self.ticks_until_obstacle.wrapping_sub(1);
        if self.ticks_until_obstacle > 0 {
            return Ok(());
        }
        self.events |= events::OBSTACLE_SEARCH;
        if self
            .pick_spawn_cell(SearchKind::Obstacle, caps.take())?
            .is_none()
        {
            self.events |= events::OBSTACLE_SEARCH_FAILED;
        }
        let interval = self.shared.settings.obstacles.spawn_interval;
        self.ticks_until_obstacle = rounded_interval(&mut self.rng, &interval);
        Ok(())
    }

    /// `GameStateService.ProcessPelletSpawning`: only the entry of exactly this tick.
    fn process_pellet_spawning(&mut self) {
        let tick = self.tick;
        let begin = self.respawn.partition_point(|r| r.tick < tick);
        let end = self.respawn.partition_point(|r| r.tick <= tick);
        for k in begin..end {
            let index = self.respawn[k].cell as usize;
            let (x, y) = self.shared.coords(index);
            // Zookeepers do not block a respawn, animals (also caged ones) do.
            if self.cells[index] == cell::EMPTY
                && self.animals.iter().all(|a| a.x != x || a.y != y)
            {
                self.set_cell(index, cell::PELLET);
                self.events |= events::PELLET_RESPAWNED;
            } else {
                self.events |= events::PELLET_RESPAWN_BLOCKED;
            }
        }
        self.respawn.drain(begin..end);
    }

    fn process_zookeeper_spawning(&mut self) {
        self.ticks_until_zookeeper = self.ticks_until_zookeeper.wrapping_sub(1);
        if self.ticks_until_zookeeper > 0 {
            return;
        }
        // World.AddZookeeper
        let (x, y) = self.shared.zookeeper_spawn;
        self.zookeepers.push(Zookeeper {
            x,
            y,
            dir: dir::IDLE,
            target: None,
            ticks_since_target: 0,
        });
        self.events |= events::ZK_SPAWNED;
        let interval = self.shared.settings.zookeepers.spawn_interval;
        self.ticks_until_zookeeper = truncated_interval(&mut self.rng, &interval);
    }

    /// `PowerUpService.SpawnPowerUp` / `GlobalSeededRandomizer.NextWeightedValue`.
    fn spawn_power_up(&mut self) -> Result<PowerUpType, EngineFailure> {
        let shared = &*self.shared;
        if let Some(failure) = shared.weights_failure {
            return Err(failure);
        }
        let choice = self.rng.next_range(0, shared.weight_total);
        let mut cursor = 0i32;
        for &(kind, weight) in &shared.weighted_types {
            cursor = cursor.wrapping_add(weight);
            // ">=", not ">": the first (rarest) type gets one extra value of `choice`, the
            // last one loses one.
            if cursor >= choice {
                return Ok(kind);
            }
        }
        Ok(shared.weighted_types[0].0)
    }

    /// `PickPowerUpCoords` / `PickObstacleCoords`:
    /// `GetRandomElement(_objectSpawnCells, IsValid...SpawnPoint, 10)`, with the 10 ms timeout
    /// replaced by a draw limit. Like the C# do-while it draws at least once. Returns the
    /// cell index.
    ///
    /// Nothing changes during a search, so the cells the box check looks for are collected
    /// once instead of scanning the box for every draw, and a search that keeps failing switches
    /// to 2-D prefix sums for that check. The answers are those of the literal predicates below
    /// (`tests/engine_game.rs` compares them on many states).
    fn pick_spawn_cell(
        &mut self,
        kind: SearchKind,
        cap: u32,
    ) -> Result<Option<usize>, EngineFailure> {
        if self.shared.spawn_cells.is_empty() {
            // list[Next(0, 0)]: the draw happens, the indexer throws.
            self.rng.next_range(0, 0);
            return Err(EngineFailure::NoSpawnCells);
        }
        Ok(SEARCH_SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let filter = self.spawn_filter(kind, &mut scratch);
            let count = self.shared.spawn_cells.len() as i32;
            let mut draws = 0u32;
            loop {
                // GetRandomElement(IList): list[Next(0, list.Count)]
                let drawn = self.rng.next_range(0, count) as usize;
                let index = self.shared.spawn_cells[drawn] as usize;
                let (x, y) = self.shared.spawn_xy[drawn];
                if self.is_valid_spawn_cell(&filter, &scratch, index, x, y) {
                    return Some(index);
                }
                draws += 1;
                if draws >= cap {
                    return None;
                }
                if draws == PREFIX_AFTER_DRAWS && scratch.blockers.len() > PREFIX_MIN_BLOCKERS {
                    build_prefix(&filter, &mut scratch);
                }
            }
        }))
    }

    /// Sets up one spawn-cell search: the distances, and the cells the box check looks for
    /// (power-up cells for a power-up, the four cages for an obstacle).
    fn spawn_filter(&self, kind: SearchKind, scratch: &mut SearchScratch) -> SpawnFilter {
        let shared = &*self.shared;
        let (player_distance, box_distance) = match kind {
            SearchKind::PowerUp => (
                shared.settings.power_ups.distance_from_players,
                shared.settings.power_ups.distance_from_other_power_ups,
            ),
            SearchKind::Obstacle => (
                shared.settings.obstacles.distance_from_players,
                shared.settings.obstacles.distance_from_player_spawn_points,
            ),
        };
        scratch.blockers.clear();
        scratch.prefix_ready = false;
        match kind {
            // IsValidPowerUpSpawnPoint checks PowerPellet, Scavenger, ChameleonCloak and
            // BigMooseJuice cells, i.e. every cell with contents 5..=8.
            SearchKind::PowerUp => {
                let width = shared.width as usize;
                for (index, &contents) in self.cells.iter().enumerate() {
                    if (cell::POWER_PELLET..=cell::BIG_MOOSE_JUICE).contains(&contents) {
                        scratch
                            .blockers
                            .push(((index % width) as i32, (index / width) as i32));
                    }
                }
            }
            // IsValidObstacleSpawnPoint checks AnimalSpawn cells: the four cages, which never
            // change.
            SearchKind::Obstacle => scratch.blockers.extend_from_slice(&shared.animal_spawns),
        }
        SpawnFilter {
            // IsWithinDistanceOfAnimal: var distSquared = distance * distance;
            dist_squared: player_distance.wrapping_mul(player_distance),
            box_distance,
            width: shared.width,
            height: shared.height,
        }
    }

    /// `IsValidPowerUpSpawnPoint` / `IsValidObstacleSpawnPoint` for the spawn cell at `index`
    /// = `(x, y)`, with C# `int` arithmetic throughout.
    fn is_valid_spawn_cell(
        &self,
        filter: &SpawnFilter,
        scratch: &SearchScratch,
        index: usize,
        x: i32,
        y: i32,
    ) -> bool {
        if !matches!(self.cells[index], cell::EMPTY | cell::PELLET) {
            return false;
        }
        // IsWithinDistanceOfAnimal (every animal, caged ones included)
        if self.animals.iter().any(|a| {
            let (dx, dy) = (a.x.wrapping_sub(x), a.y.wrapping_sub(y));
            dx.wrapping_mul(dx).wrapping_add(dy.wrapping_mul(dy)) <= filter.dist_squared
        }) {
            return false;
        }
        // IsWithinDistanceOfCellContents: the box [x - d, x + d] x [y - d, y + d] clamped to
        // the map, bounds computed in wrapping int arithmetic like the C#.
        let d = filter.box_distance;
        let begin_x = x.wrapping_sub(d).max(0);
        let end_x = x.wrapping_add(d).min(filter.width - 1);
        let begin_y = y.wrapping_sub(d).max(0);
        let end_y = y.wrapping_add(d).min(filter.height - 1);
        if begin_x > end_x || begin_y > end_y {
            return true; // the C# loops do not run
        }
        if scratch.prefix_ready {
            let stride = filter.width as usize + 1;
            let (x0, x1) = (begin_x as usize, end_x as usize + 1);
            let (y0, y1) = (begin_y as usize, end_y as usize + 1);
            let p = &scratch.prefix;
            // number of blockers in the box == 0
            p[y1 * stride + x1] + p[y0 * stride + x0] == p[y0 * stride + x1] + p[y1 * stride + x0]
        } else {
            !scratch.blockers.iter().any(|&(bx, by)| {
                begin_x <= bx && bx <= end_x && begin_y <= by && by <= end_y
            })
        }
    }

    // ---- literal spawn-point predicates (reference for `pick_spawn_cell`) -----------------------

    /// `GameStateService.IsWithinDistanceOfAnimal`.
    fn is_within_distance_of_animal(&self, x: i32, y: i32, distance: i32) -> bool {
        let dist_squared = distance.wrapping_mul(distance);
        self.animals.iter().any(|a| {
            // GridCoords.EuclideanDistanceSquared
            let (dx, dy) = (a.x.wrapping_sub(x), a.y.wrapping_sub(y));
            dx.wrapping_mul(dx).wrapping_add(dy.wrapping_mul(dy)) <= dist_squared
        })
    }

    /// `GameStateService.IsWithinDistanceOfCellContents` (unchecked `int` arithmetic, like the
    /// C#: an overflowing bound wraps around).
    fn is_within_distance_of_cell_contents(
        &self,
        x: i32,
        y: i32,
        contents: u8,
        distance: i32,
    ) -> bool {
        let begin_x = x.wrapping_sub(distance).max(0);
        let end_x = x.wrapping_add(distance).min(self.shared.width - 1);
        let begin_y = y.wrapping_sub(distance).max(0);
        let end_y = y.wrapping_add(distance).min(self.shared.height - 1);
        for cx in begin_x..=end_x {
            for cy in begin_y..=end_y {
                if self.cell(cx, cy) == contents {
                    return true;
                }
            }
        }
        false
    }

    /// `GameStateService.IsValidPowerUpSpawnPoint`, as written in the C#.
    pub fn is_valid_power_up_spawn_point_literal(&self, x: i32, y: i32) -> bool {
        let power_ups = &self.shared.settings.power_ups;
        let current = self.cell(x, y);
        if current != cell::EMPTY && current != cell::PELLET {
            return false;
        }
        if self.is_within_distance_of_animal(x, y, power_ups.distance_from_players) {
            return false;
        }
        for contents in [
            cell::POWER_PELLET,
            cell::SCAVENGER,
            cell::CHAMELEON_CLOAK,
            cell::BIG_MOOSE_JUICE,
        ] {
            if self.is_within_distance_of_cell_contents(
                x,
                y,
                contents,
                power_ups.distance_from_other_power_ups,
            ) {
                return false;
            }
        }
        true
    }

    /// `GameStateService.IsValidObstacleSpawnPoint`, as written in the C#.
    pub fn is_valid_obstacle_spawn_point_literal(&self, x: i32, y: i32) -> bool {
        let obstacles = &self.shared.settings.obstacles;
        matches!(self.cell(x, y), cell::EMPTY | cell::PELLET)
            && !self.is_within_distance_of_animal(x, y, obstacles.distance_from_players)
            && !self.is_within_distance_of_cell_contents(
                x,
                y,
                cell::ANIMAL_SPAWN,
                obstacles.distance_from_player_spawn_points,
            )
    }

    /// The spawn cells the next power-up (`obstacle == false`) or obstacle search would accept
    /// right now, by the predicate the tick uses. For tests.
    pub fn valid_spawn_cells(&self, obstacle: bool) -> Vec<usize> {
        self.valid_spawn_cells_with(obstacle, false)
    }

    /// [`valid_spawn_cells`](Self::valid_spawn_cells); `prefix` selects which of the search's
    /// two box checks (blocker list or prefix sums) is used. For tests.
    pub fn valid_spawn_cells_with(&self, obstacle: bool, prefix: bool) -> Vec<usize> {
        let kind = if obstacle {
            SearchKind::Obstacle
        } else {
            SearchKind::PowerUp
        };
        SEARCH_SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let filter = self.spawn_filter(kind, &mut scratch);
            if prefix {
                build_prefix(&filter, &mut scratch);
            }
            let shared = &*self.shared;
            (0..shared.spawn_cells.len())
                .filter(|&k| {
                    let (x, y) = shared.spawn_xy[k];
                    self.is_valid_spawn_cell(&filter, &scratch, shared.spawn_cells[k] as usize, x, y)
                })
                .map(|k| shared.spawn_cells[k] as usize)
                .collect()
        })
    }

    // ---- results ------------------------------------------------------------------------------

    /// `WorkerService.GameOver`: `Animals.Values.OrderBy(animal => animal.Score).Reverse()`,
    /// best first. Equal scores come out in reverse enumeration order.
    pub fn ranking(&self) -> Vec<usize> {
        let mut order = self.shared.animal_order.clone();
        order.sort_by_key(|&i| self.animals[i].score); // stable, like OrderBy
        order.reverse();
        order
    }

    /// `ScoreService.OrderedWinners` over the animals in registration order: highest score,
    /// then fewest captures, least time on spawn, farthest travelled, earliest first command.
    /// `None` where the C# throws ("There is no single winner ..."): animals that are equal
    /// in everything and never sent a command, or no animals at all.
    pub fn ordered_winners(&self) -> Option<Vec<usize>> {
        let mut remaining: Vec<usize> = (0..self.animals.len()).collect();
        let mut ordered = Vec::with_capacity(remaining.len());
        while remaining.len() >= 2 {
            let winner = self.determine_winner(&remaining)?;
            ordered.push(winner);
            remaining.retain(|&i| i != winner);
        }
        ordered.push(*remaining.first()?);
        Some(ordered)
    }

    /// `ScoreService.DetermineWinner`.
    fn determine_winner(&self, animals: &[usize]) -> Option<usize> {
        let a = &self.animals;
        let mut winners = animals.to_vec();
        for condition in 0..5 {
            let keep: Vec<usize> = match condition {
                // HighestScore
                0 => {
                    let best = winners.iter().map(|&i| a[i].score).max()?;
                    winners.iter().copied().filter(|&i| a[i].score == best).collect()
                }
                // LeastDeaths
                1 => {
                    let best = winners.iter().map(|&i| a[i].captured).min()?;
                    winners.iter().copied().filter(|&i| a[i].captured == best).collect()
                }
                // LeastTimeInCage
                2 => {
                    let best = winners.iter().map(|&i| a[i].ticks_on_spawn).min()?;
                    winners
                        .iter()
                        .copied()
                        .filter(|&i| a[i].ticks_on_spawn == best)
                        .collect()
                }
                // FarthestTraveled
                3 => {
                    let best = winners.iter().map(|&i| a[i].distance).max()?;
                    winners.iter().copied().filter(|&i| a[i].distance == best).collect()
                }
                // FirstCommand: Min over DateTime? skips nulls (null if all are null), and
                // null == null holds, so animals that never sent a command only tie with each
                // other.
                _ => {
                    let best = winners.iter().filter_map(|&i| a[i].first_cmd_seq).min();
                    winners
                        .iter()
                        .copied()
                        .filter(|&i| a[i].first_cmd_seq == best)
                        .collect()
                }
            };
            winners = keep;
            if winners.len() == 1 {
                return Some(winners[0]);
            }
        }
        // "There is no single winner after all win conditons have been applied"
        None
    }
}

/// `GameStateService.GenerateMap(values, seed)`.
fn generate_map_string(values: &str, seed: i32) -> Result<String, GameError> {
    let parts: Vec<&str> = values.split('|').collect();
    if parts.len() < 4 {
        return Err(GameError::WorldMap(format!(
            "Invalid generator format: {values}"
        )));
    }
    if seed == 0 {
        return Err(GameError::WorldMap(format!("Invalid seed: {seed}")));
    }
    let bad_number = || {
        GameError::WorldMap(format!(
            "Invalid generator format, non number value given: {values}"
        ))
    };
    let size: i32 = parts[0].trim().parse().map_err(|_| bad_number())?;
    let teleports: i32 = parts[1].trim().parse().map_err(|_| bad_number())?;
    let smoothness: f64 = parts[2].trim().parse().map_err(|_| bad_number())?;
    let openness: f64 = parts[3].trim().parse().map_err(|_| bad_number())?;
    if size % 2 == 0 {
        return Err(GameError::WorldMap(format!(
            "Invalid generator format, given size ({size}) is not odd."
        )));
    }
    try_generate_map(size, teleports, smoothness, openness, seed)
        .map_err(|e| GameError::WorldMap(e.to_string()))
}

/// `World.MapFromString`: `(width, height, cells[y * width + x])`.
fn map_from_string(input: &str) -> Result<(i32, i32, Vec<u8>), GameError> {
    // input.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries)
    let lines: Vec<&[u8]> = input
        .split(['\r', '\n'])
        .filter(|line| !line.is_empty())
        .map(str::as_bytes)
        .collect();
    let Some(first) = lines.first() else {
        return Err(GameError::Map("the map is empty".to_string()));
    };
    let (width, height) = (first.len(), lines.len());
    if width > 1024 || height > 1024 {
        return Err(GameError::Map(format!(
            "map of {width}x{height} is too large"
        )));
    }
    let mut cells = Vec::with_capacity(width * height);
    for (y, line) in lines.iter().enumerate() {
        if line.len() < width {
            return Err(GameError::Map(format!(
                "row {y} is shorter than row 0 ({} < {width})",
                line.len()
            )));
        }
        for &byte in &line[..width] {
            // cells[x, y] = (CellContents)(lines[y][x] - '0'); values beyond the enum are inert,
            // non-traversable cells in the C#.
            if !byte.is_ascii_digit() {
                return Err(GameError::Map(format!(
                    "row {y} contains '{}', expected digits only",
                    byte as char
                )));
            }
            cells.push(byte - b'0');
        }
    }
    Ok((width as i32, height as i32, cells))
}
