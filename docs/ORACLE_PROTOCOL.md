# Oracle protocol

The **oracle** (`dotnet/Oracle`) is a small C# console app that runs the *unmodified* Zooscape
engine classes from the `EC2025` repo (`WorkerService.GameLoop`, `GameStateService`,
`ZookeeperService`, `PowerUpService`, `ObstacleService`, `AStar`, `MapGenerator`, …) with the
network, timers-as-inputs and logging replaced by a deterministic stdin/stdout driver.

It is the ground truth the Rust port (`rust/crates/zooscape`) is differential-tested against.
Nothing in `EC2025` is modified; the oracle only *references* its projects.

All commands print to **stdout**; diagnostics go to **stderr**. All JSON is UTF-8, one object per
line (no pretty-printing).

Environment for every dotnet invocation:

```sh
export PATH="$HOME/.dotnet:$PATH" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 HUSKY=0
```

`HUSKY=0` is mandatory: the EC2025 csproj files run `dotnet husky install` (installs git hooks in
EC2025) on restore unless it is set.

The path to the EC2025 checkout is an MSBuild property `EC2025Dir` defaulting to
`../../../EC2025` relative to `dotnet/Oracle` (i.e. `/home/felix/personal/EC2025`).

Build and run (`oracle` below stands for `dotnet dotnet/out/oracle/Oracle.dll`):

```sh
dotnet/Oracle/build.sh            # publishes Release to dotnet/out/oracle (--clean: from scratch)
dotnet dotnet/out/oracle/Oracle.dll <mode> ...
python3 dotnet/Oracle/smoke_test.py   # self-checks of all modes, see its docstring
```

`build.sh` passes `--artifacts-path dotnet/artifacts/oracle`, so the referenced EC2025 projects
build there too and nothing is written into the EC2025 checkout; `Oracle.csproj` refuses to
build without an artifacts path or without `HUSKY=0`.

Exit codes of every mode: `0` ok, `2` bad arguments / bad input (message on stderr), `1` anything
unexpected (exception text on stderr). stdout only ever carries the output described here.

## Conventions shared by all modes

* Coordinates are `(x, y)`; `x` grows right, `y` grows down, exactly as `GridCoords` in the engine.
* Actions / directions are the engine's integers: `1=Up 2=Down 3=Left 4=Right 5=UseItem`;
  direction `0=Idle`.
* Cell contents are the engine's integers: `0 Empty, 1 Wall, 2 Pellet, 3 ZookeeperSpawn,
  4 AnimalSpawn, 5 PowerPellet, 6 ChameleonCloak, 7 Scavenger, 8 BigMooseJuice`.
* Power-up types: `0 PowerPellet, 1 ChameleonCloak, 2 Scavenger, 3 BigMooseJuice`.
* A **map string** is rows separated by `\n`; row `y`, column `x` is the digit of the cell content
  at `(x, y)` (this is exactly `Map.ToString()` / what `World.MapFromString` parses).
* Animals are always reported in **registration order** (index 0..3). The oracle registers
  animal `i` with the fixed GUID `00000000-0000-0000-0000-00000000000{i+1}` unless `--guids` is
  given. (The engine's own iteration order over its `ConcurrentDictionary` is reported separately
  as `engine_animal_order`.)

## `oracle rng <seed> <n>`

Golden vectors for `System.Random(seed)` (the legacy seeded algorithm). Prints one JSON object:

```json
{"seed": 42,
 "next": [n ints from Next()],
 "next_double_bits": [n u64 as decimal: BitConverter.DoubleToUInt64Bits(NextDouble())],
 "next_max": [[max, value], ...]   // n calls of Next(max), max cycling over MAXES below
 "next_range": [[min, max, value], ...] // n calls of Next(min,max), cycling over RANGES below
 "mixed": [[kind, arg, value], ...] // n calls interleaving all four kinds, see below
}
```

Each array uses a **fresh** `new Random(seed)`.
`MAXES = [1, 2, 3, 4, 7, 10, 22, 100, 1289, 65536, 2147483647]`,
`RANGES = [(0,1), (0,4), (1,13), (0,1289), (-5,5), (0,2147483647), (-2147483648,2147483647)]`
(the last one exercises the large-range path).
`mixed[i]`: `i % 4 == 0` → `["n", 0, Next()]`; `1` → `["d", 0, bits(NextDouble())]`;
`2` → `["m", MAXES[i % len], Next(max)]`; `3` → `["r", i % len(RANGES), Next(min,max)]`.

The object is one line. `<seed>` is any 32-bit integer. Batch form: `oracle rng - <n>` reads seeds
from stdin, one per line, and prints one such line per seed.

## `oracle map <seed> <spec>`

`spec` is the part after `generate:` in `GameSettings.WorldMap`, e.g. `"51|6|0.0|0.5"`
(`size|teleports|smoothness|openness`). Prints exactly
`new Zooscape.MapGenerator.Map(size, smoothness, openness, teleports, seed).ToString()` followed
by a newline. NOTE: in the engine the map seed is **not** `GameSettings.Seed`; it is the first
`Next()` of `GlobalSeededRandomizer(GameSettings.Seed)`. This mode takes the map seed directly.

The call goes through the engine's own (private) `GameStateService.GenerateMap(spec, seed)`, i.e.
the same parsing and checks as for `WorldMap = "generate:<spec>"`. What that method rejects is
rejected here with exit code 2: seed `0` (`Map` would pick a random seed), an even size, fewer than
four `|`-separated parts, non-numeric parts.

Batch form: `oracle map - <spec>` reads map seeds from stdin, one per line, and prints one JSON
line `{"seed": <seed>, "map": "<map string>"}` per seed.

## `oracle astar`

Reads one JSON object from stdin:

```json
{"map": "<map string>", "queries": [[sx, sy, ex, ey], ...]}
```

Builds a real `World` from the map (same constructor the engine uses) and runs the real
`AStar.PerformAStarSearch(world, start, end)` for every query. Prints one JSON object:

```json
{"results": [null | [[x,y], [x,y], ...], ...]}
```

Each non-null result is the full path, start node first, end node last (i.e. `Path.Nodes` in order).

* The `World` constructor insists on exactly one zookeeper spawn (`3`) and exactly four animal
  spawns (`4`) in the map; other maps are rejected (exit code 2).
* Coordinates are any 32-bit integers. The engine only checks that the **end** is in bounds and
  traversable (otherwise `null`); the start cell itself is never looked at, so a start inside a
  wall or outside the map still yields a path if one of its neighbours leads to the end.
* Queries are answered in parallel; the search has no state outside one call, so this does not
  change any result.

## `oracle game` — lockstep full game

```
oracle game --seed <int> [--map <WorldMap string>] [--max-ticks <int>]
            [--settings <path to json>] [--guids g1,g2,g3,g4] [--tick-ms <int, default 1>]
            [--search-cap <int>] [--raw-rng]
```

* Settings start from the `GameSettings` section of `EC2025/Zooscape/appsettings.json`, bound with
  the same `Microsoft.Extensions.Configuration` binder the engine uses (so dictionary ordering of
  `PowerUps.Types` etc. is identical). `--settings` is a JSON file with the same shape as that
  section (partial; overrides on top). `--seed`, `--map`, `--max-ticks` override last.
  * The appsettings file that is read is the copy `engine.appsettings.json` that `build.sh` places
    next to `Oracle.dll` (rebuild after editing the engine's file). The layers are merged as
    configuration providers and bound **once** onto a default `GameSettings`, like
    `services.Configure<GameSettings>(section)` does.
  * `--tick-ms` is `GameSettings.TickDuration` (minimum 1: `PeriodicTimer` rejects less).
  * `--seed` is passed to `GlobalSeededRandomizer` as given (the engine host would replace a seed
    `<= 0` by a random one).
  * Known engine quirk, kept: appsettings.json says `TicksBetweenZookeeperRecalculate`, the class
    property is `TicksBetweenZookeeperRetarget`, so the binder ignores the file's value and the
    class default `20` applies. An overlay must use the property name to change it.
  * The binder fills `PowerUps.Types` in the order of the configuration keys (sorted,
    case-insensitive), not in file order: `BigMooseJuice, ChameleonCloak, PowerPellet, Scavenger`.
* `--search-cap <n>` (optional, default 0 = off, not part of the engine): the instrumented RNG
  stalls for 10 ms on the n-th consecutive `Next(0, max)` call with the same `max`, so a
  spawn-cell search that keeps failing gives up after exactly `n` draws instead of after a
  wall-clock dependent number (see `rng_log` below), and a search never makes more than `n`
  draws. With it a game is a pure function of seed, settings and commands as long as `n` draws
  fit into the engine's 10 ms. Normally dozens to hundreds fit (see below), but nothing can stop
  the real timeout: a search cut short by it shows as a failed search with a run shorter than
  `n`, and a driver that relies on the cap must check for that (with `n = 10` on a loaded
  machine, 2 of 15 pairs of 2000-tick games contained such a search, among several thousand
  capped timeouts). In this mode the oracle first runs a few
  spawn searches on a throwaway engine instance, because JIT-compiling the search code alone can
  exceed 10 ms and end a game's first search after a single draw. The warm-up then clears the
  engine's static `Helpers._timespans`. Before this was done, a warm-up search that threw (a map
  without spawn cells) left an empty entry there, and the real game threw "Sequence contains no
  elements" at game over.
* `--raw-rng` (diagnostic): the engine's own `Random` is left in place; `rng_calls` is `-1` and
  `rng_log` is `""`. Used to show that instrumenting the RNG does not change the game.
* Construction mirrors `Program.cs` + `WorkerService.ExecuteAsync`:
  `new GlobalSeededRandomizer(seed)` → `PowerUpService`, `ObstacleService`, `AnimalFactory`,
  `GameStateService` (this generates the map and draws the initial spawn timers) → register 4
  animals (in index order; precisely `NumberOfBots` of them) → `AddZookeeper()` →
  `WorkerService.GameLoop`. All engine loggers are null loggers, except that `GameStateService`
  gets a silent one that only notices the two "Spawning … failed." messages (`failed_searches`
  below). The log-state dispatchers are switched off (`FullLogsEnabled`/`DiffLogsEnabled` false).
* The game loop that runs is the **real** `WorkerService.GameLoop`; the oracle only supplies mock
  event dispatchers. Commands are injected from the mock SignalR dispatcher (which the loop awaits
  at the end of every tick), exactly like `ZooscapeTests/GameplayTests.cs` does.
* Commands are enqueued through the real `GameStateService.EnqueueCommand`. The oracle guarantees
  strictly increasing `AnimalCommand.TimeStamp`s in the order given (it waits for
  `DateTime.UtcNow` to advance between enqueues), so arrival order == list order.
* The `GlobalSeededRandomizer`'s private `Random` is replaced (reflection) by a counting wrapper
  that delegates every call to `new Random(seed)`, so the stream is unchanged but observable.

### Wire protocol

1. Oracle prints the **init** line:

   ```json
   {"type": "init", "seed": 42, "settings": { ...effective GameSettings... },
    "map": "<initial map string>", "spawn_cells": <count of _objectSpawnCells>,
    "engine_animal_order": [2,0,3,1],
    "state": <STATE>}
   ```

   * `settings` is the bound `GameSettings` object serialized with `System.Text.Json` defaults:
     keys are the C# property names (`WorldMap`, `StartGameTimeout`, `TickDuration`, `MaxTicks`,
     `NumberOfBots`, `CommandQueueSize`, `TicksBetweenZookeeperRetarget`, `PointsPerPellet`,
     `ScoreLossPercentage`, `ScoreStreak{MultiplierGrowthFactor,Max,ResetGrace}`,
     `Zookeepers{SpawnInterval{Mean,StdDev,Min,Max},Max}`,
     `PowerUps{SpawnInterval,DistanceFromPlayers,DistanceFromOtherPowerUps,Types{<name>:{RarityWeight,Value,Duration}}}`,
     `Obstacles{SpawnInterval,DistanceFromPlayers,DistanceFromPlayerSpawnPoints,DistanceFromOtherObstacles}`,
     `PelletRespawn{SpawnInterval}`, `Seed`), doubles without a fractional part print as integers
     (`"StdDev": 5`). One extra key is appended: `"power_up_types_order": [names]`, the
     enumeration order of the `PowerUps.Types` dictionary (the `Types` object is written in that
     order too, but JSON readers need not preserve it). The same list is repeated as a top-level
     key of the init line.
   * Non-finite doubles in `settings` (an overlay may set NaN or Infinity, and the engine accepts
     them) are written as the strings `"NaN"`, `"Infinity"` and `"-Infinity"`. The same applies to
     `streak_mult` in states.
   * `spawn_cells` = number of `Empty`/`Pellet` cells of the initial map (fixed for the game);
     `_objectSpawnCells[i]` is the i-th such cell in row-major order (`y` outer, `x` inner).
   * `engine_animal_order` is the order in which the tick iterates over the animals
     (`GameStateService.Animals`): the enumeration order of the world's
     `ConcurrentDictionary<Guid, IAnimal>`, i.e. ascending bucket
     `(uint)guid.GetHashCode() % buckets`, later registrations first within a bucket
     (`Guid.GetHashCode()` is the XOR of its four 32-bit words). With .NET 8 and at most 37
     logical CPUs there are 37 buckets; with more CPUs there are more (the next prime in the
     runtime's table at or above the CPU count), so the order depends on the GUIDs **and on the
     machine**; take it from this line. The default GUIDs give `[3,0,1,2]` with up to 37 CPUs
     and e.g. `[3,2,1,0]` with 64 (reproducible here with `DOTNET_PROCESSOR_COUNT=64`).
   * Further keys (extras): `"rng_log"` for the calls made during construction (`"n d*6"` for a
     generated map: map seed, then the power-up, obstacle and zookeeper timers; `"d*6"` for
     `file:`/`string:` maps), `"guids"` (the registered GUIDs), `"search_cap"`.

2. Loop: the driver writes one line to the oracle's stdin

   ```json
   {"cmds": [[animal_index, action], ...]}
   ```

   (possibly empty list; several commands for the same animal are allowed and are enqueued in
   order). The oracle enqueues them, lets the engine process exactly **one** tick, then prints

   ```json
   {"type": "tick", "state": <STATE>, "rng_log": "<RLE string>", "enqueue": [queue_len_or_-1, ...]}
   ```

   `enqueue[i]` is the result of the i-th `EnqueueCommand` (`-1` if it was rejected).
   When that tick ended the game, `"type"` is `"end"` instead and the object additionally has
   `"ranking": [animal_index, ...]` (the engine's `GameOver` ordering:
   `OrderBy(Score).Reverse()`) and `"winners": [animal_index, ...]`
   (`new ScoreService().OrderedWinners(...)`, or `null` if it throws). The oracle then exits 0.

   * Key order of a tick/end line is `type, state, rng_log, enqueue[, ranking, winners]`, then
     extras. One extra exists: `"failed_searches"`, a list with `"powerup"` and/or `"obstacle"`
     when that spawn-cell search of this tick gave up (the engine logged "Spawning power up
     failed." / "Spawning obstacle failed."); normally `[]`.
   * `ranking` is recorded from the placements `WorkerService.GameOver()` itself reports (the
     `UpdatePlayerEvent`s to the cloud dispatcher). Equal scores come out in reverse
     `engine_animal_order`.
   * `winners`: `OrderedWinners` is given the animals in registration order. Its last tie-break is
     the earliest first command, which in the oracle is the earliest command in the stream.
   * A command line that is not `{"cmds": [[animal_index, action], ...]}` with a valid index and
     an action in `1..5` ends the oracle with exit code 2 before anything of that line is enqueued
     (the real hub drops undefined actions before they reach the game).

3. EOF on stdin at any point: the oracle exits 0.
4. The engine throws during a tick, for example a power-up type missing from the settings, no
   positive rarity weight, or no spawn cell: the oracle prints no line for that tick. It writes
   `oracle: unexpected failure: <ExceptionType>: <message>` to stderr and exits 1. The Rust engine
   reproduces these as `Game::failure` at the same tick. zs-verify counts a game as agreeing only
   if both sides fail in the same tick with the identical `Type: message`. When both sides refuse
   to start, it compares the messages too.

Timing: the game loop is paced by the engine's `PeriodicTimer`; with `--tick-ms 1` a tick takes
about 2.1 ms on Linux (measured with a driver that answers immediately), so a 2000-tick game
takes about 4.2 s, plus 10 ms for every spawn-cell search that times out, plus 0.3–0.6 s of
process start.

### `<STATE>` — full internal engine state

```json
{
  "tick": 12,
  "cells": ["1111...", "..."],
  "animals": [
    {"x": 1, "y": 1, "spawn_x": 1, "spawn_y": 1, "dir": 0,
     "score": 0, "captured": 0, "distance": 0, "viable": false, "ticks_on_spawn": 3,
     "held": null, "active": null,
     "streak_mult": 1.0, "streak_missed": 0, "power_ups_used": 0,
     "queue": [4, 4], "last_cmd": null, "has_first_cmd": false}
  ],
  "zookeepers": [
    {"x": 25, "y": 25, "dir": 0, "target": null, "ticks_since_target": 0}
  ],
  "ticks_until_powerup": 47, "ticks_until_obstacle": 52, "ticks_until_zookeeper": 251,
  "respawn": [[112, [[3, 1], [4, 1]]], [118, [[7, 9]]]],
  "rng_calls": 9
}
```

* The keys of `<STATE>`, of an animal and of a zookeeper are exactly the ones shown, in this
  order; extras are only ever added outside `<STATE>`.
* `cells[y]` is a string of digits, char `x` = contents of `(x, y)`.
* `held` is `null` or a power-up type int; `active` is `null` or
  `{"type": t, "ticks": TicksRemaining, "value": Value}`. `Value` is a double in the engine but
  always holds the integer `PowerUpParameters.Value`; it is printed without a fractional part
  (`5`).
* `streak_mult` is `ScoreStreak.Multiplier` (a double, emitted round-trippable). It always carries
  a fractional part or exponent (`1.0`, `2.1`, `3.2`, `4.0`), shortest round-trip digits. A
  non-finite value is written as the string `"NaN"`, `"Infinity"` or `"-Infinity"`.
* `queue` is the pending command actions (front first); `last_cmd` is the action of the queue's
  remembered `_lastCommand` (or `null`); `has_first_cmd` is `FirstCommandTimeStamp != null`.
* zookeepers are in the engine's `Dictionary` enumeration order (= spawn order); `target` is the
  **animal index** of `CurrentTarget` or `null`.
* `ticks_until_*` are the private countdown fields of `GameStateService`.
* `respawn` is `PelletsToRespawn` sorted by tick; each coordinate list is in insertion order.
* `rng_calls` is the cumulative number of calls made on the global `Random` (each of `Next()`,
  `Next(min,max)`, `NextDouble()` counts 1).

### `rng_log`

The global-RNG calls made **during that tick**, in order, encoded as space-separated tokens with
run-length compression: `n` = `Next()`, `d` = `NextDouble()`, `r<max>` = `Next(0, max)`
(other `min` values never occur in the engine); a run of `k > 1` identical tokens is written
`<token>*<k>`. Example: `"d*4 r1289*3 r22 d*2 r1289 d*2"`.

Why it matters: `GlobalSeededRandomizer.GetRandomElement(source, predicate, timeout)` keeps
drawing until the predicate passes **or 10 ms of wall-clock time elapse**. The number of draws in
a failed search is therefore not a function of the seed. The Rust verifier reads the run lengths
of the `r<spawn_cells>` runs from `rng_log` and passes them to the Rust engine as per-tick attempt
caps, which makes the comparison exact even across timeouts.

What a tick's log looks like (`S` = `spawn_cells`, `W` = sum of the positive `RarityWeight`s, 22
with the competition settings):

* `d*2` per pellet eaten in this tick (its respawn delay), in the order the animals were processed;
* if the power-up timer was due (`ticks_until_powerup <= 1` in the previous state):
  `rS*k rW d*2` when the k-th drawn cell was valid (cell, type, next timer), or `rS*k d*2` when
  the search gave up after k draws (`failed_searches` has `"powerup"`);
* if the obstacle timer was due: `rS*m d*2` whether or not a cell was found (nothing is spawned
  either way; `failed_searches` has `"obstacle"` if not);
* `d*2` if a zookeeper was spawned (its next timer).

So a tick has at most two `rS` runs, power-up first, always separated by a `d` run. Only if
`W == S` does the type draw merge into the power-up run (`rS*(k+1)`); used as an attempt cap that
is still correct for a successful search. Tokens for calls the engine never makes would be
`m<max>` for `Next(max)` and `R<min>:<max>` for `Next(min, max)` with `min != 0`.

Measured with `dotnet/Oracle/smoke_test.py` on the development machine (14 cores, Release build,
other jobs running; 2000-tick games, 5 seeds, pellet-greedy random walkers):

* Competition settings: 13–34 timed-out searches per game (about 1.2 % of ticks), nearly all of
  them power-up searches: once a few power-ups lie on the map every cell is within 20 of one.
  The first one usually came between tick 200 and 360 (earlier in the cold-start case below).
  A timed-out search made roughly 40–1100 draws, median 220–240 (one predicate evaluation scans
  up to four 41×41 boxes with a boxing `Enum.Equals`, and how much of that is needed depends on
  the cell).
* Power-ups every ~5 ticks: about 19 % of ticks have a timed-out search (≈ 375 per game), 20–1305
  draws, median 240–290. With `DistanceFromOtherPowerUps = 3` the predicate is cheap and a
  timed-out search makes 1800–4900 draws.
* The first power-up search and the first obstacle search of a process also pay for JIT-compiling
  the search code. If the first drawn cell is not valid that can use up the 10 ms, and the search
  fails after **one** draw. This happened in 2 of 30 full games, and in a separate batch of 40
  short games on the loaded machine in 7 (each time the obstacle search, at ticks 43–53).

After the first timed-out search two runs of the same game with the same commands differ (the
RNG stream is shifted), unless `--search-cap` is used.

## `oracle selftest [seeds] [calls]`

Checks the RNG instrumentation: for each seed two `GlobalSeededRandomizer`s are driven through
the same random sequence of `Next()`, `NextDouble()`, `Next(0, max)`, `NormalNextDouble`,
`NextWeightedValue` and `GetRandomElement` calls, one untouched and one with the counting wrapper
swapped in. Prints one JSON line `{"ok": true, "seeds": …, "rng_calls_compared": …,
"value_mismatches": 0, "count_mismatches": 0, "log_mismatches": 0,
"engine_random_is_system_random": true}`; exit code 0 only if `ok`. Defaults: 200 seeds
(edge seeds first), 20000 calls each.
