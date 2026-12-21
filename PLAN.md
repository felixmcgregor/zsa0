# Could an MCTS-type bot have beaten sisterbottina? — plan

Question: in the Entelect Challenge 2025 (Zooscape), would an MCTS-type bot have done better
than the heuristic Dijkstra/A* bot that was submitted (`EC2025_submit/ec-bot-2025`,
nickname `sisterbottina`)?

To answer it this repo needs four things, in this order:

1. a simulator that is **exactly** the competition engine,
2. an MCTS bot that plays well in it (and a fair way to measure it against sisterbottina),
3. a training pipeline (self-play → network → better search) and an inference pipeline where the
   two bots can be watched playing each other,
4. the best bot running against the **real** engine, the same way the EC2025 experiments ran.

## Ground truth

* Reference engine: the C# engine in `/home/felix/personal/EC2025`
  (branch `plan2butsearch`). Its game logic is upstream **v2025.2.1**; the only local edits are
  a syntax tweak in `World.MapFromString` and the port (5001). Upstream v2025.2.2 changed no
  game logic (culture-invariant parsing, test hooks, a `Connect` message), so this is the final
  rule set.
* Competition settings: `EC2025/Zooscape/appsettings.json` — 51×51 generated map
  (`generate:51|6|0.0|0.5`), 4 animals, 2000 ticks, 200 ms ticks, 64 points per pellet, streak
  multiplier +1.1 per pellet up to ×4 with a 3-tick grace, 10 % score loss on capture, up to 4
  zookeepers (one extra roughly every 250 ticks) retargeting every 20 ticks, pellets respawning
  ~100 ticks after being eaten, a power-up roughly every 50 ticks.
* The bot to beat: `EC2025_submit/ec-bot-2025` at its HEAD.

### Engine behaviours the port must reproduce (found while reading the C#)

These are easy to get wrong and all matter for exactness:

* **Tick order** (`WorkerService.GameLoop`): pop one command per animal → sort by receive
  timestamp → per command: `UseItem` activates the held power-up, otherwise set direction; then
  move, apply consequences, recompute viability, process the active power-up → animals with no
  command only get consequences/viability/power-up processing → each zookeeper: direction, move,
  capture → spawning (power-up, obstacle, pellet respawn, zookeeper) → end check.
* **Continuous movement is "repeat the last command"**, including its *original timestamp*, so
  ordering between animals is decided by when each animal's currently repeating command arrived.
  A repeated `UseItem` re-activates every tick while still moving in the current direction.
* The queue accepts 11 commands (`Count > max` check), is cleared on capture, and capture also
  forgets the last command (the animal sits in its cage until a new command arrives).
* Animals wrap around the map edges; zookeepers do not. Cages (`AnimalSpawn`) are not
  traversable, so nobody can re-enter one.
* **Scoring**: `Score += (int)(points * streak)`; under Big Moose Juice an *extra*
  `(int)(points * multiplier)` is added first, where `multiplier` is 3 for pellets and 10 for
  power pellets. The streak grows on every scoring event and cools down on every tick the animal
  is off its spawn and not on a pellet.
* **Scavenger does not remove pellets**: for 5 ticks it scores every pellet (and power pellet) in
  the 11×11 box around the animal each tick and leaves them on the board. This is worth tens of
  thousands of points and any search with an exact model will find it.
* **Chameleon Cloak** just forces `IsViable = false` while active; walking into a zookeeper still
  captures.
* **Capture** happens both when an animal walks onto a zookeeper and when a zookeeper walks onto
  an animal: `score = (int)(score * 90 / 100.0)`, back to the cage, streak reset.
* **Zookeeper**: picks the viable animal with the strictly smallest Manhattan distance (ties →
  no target), re-runs A* to it every tick, drops the target after 20 ticks or as soon as it is
  not viable. A* is a `HashSet<Node>` that is re-sorted by F-cost every iteration; the path it
  returns among equal-length paths depends on .NET `HashSet` slot reuse and LINQ's stable sort,
  which the port must mimic exactly.
* **Randomness**: one `System.Random(seed)` drives map seed, spawn timers (Box–Muller normal,
  clamped; `(int)` truncation for pellets/zookeepers, banker's `Math.Round` for power-ups and
  obstacles), power-up type (weighted, with a `>=` off-by-one) and spawn cell. Obstacles never
  spawn but still consume random numbers.
* **Not deterministic in the real engine**: picking a spawn cell retries until a valid cell is
  found *or 10 ms of wall-clock time passes*. The simulator takes the retry count as an input
  when replaying the real engine, and uses a fixed cap otherwise.
* Bots only see cells, animals (position, score, captures, distance, viability, held/active
  power-up) and zookeeper positions. Streak state, zookeeper targets, command queues, respawn
  schedule and timers are hidden and must be tracked/inferred by a bot.

## Repository layout (target)

```
PLAN.md                      this file
docs/ORACLE_PROTOCOL.md      stdin/stdout contract between the C# oracle and the Rust verifier
dotnet/Oracle/               C# harness running the unmodified engine classes in lockstep
dotnet/BotBridge/            C# stdio wrapper around sisterbottina's BotService (unmodified source)
dotnet/RefBridge/            C# stdio wrapper around the engine's ReferenceBot (unmodified source)
dotnet/SignalRShim/          C# SignalR client that lets a stdio bot play on the real engine
dotnet/out/                  published builds: oracle, engine, sisterbottina, botbridge, shim, refbot (gitignored)
rust/crates/zooscape/        the exact engine port (one crate, no bot code)
    src/engine/              rng, map generator, A*, settings, state + tick, oracle STATE dump
    src/bin/zs-verify        lockstep differential tester against the oracle
rust/crates/zsbots/          observation type + Bot trait, baseline bots, stdio serving,
                             external-bot driver, the arena library + zs-arena / zs-bot binaries
rust/crates/zstracker/       hidden-state tracker: observation stream -> full Game for search
rust/crates/zssearch/        search bots (MCTS variants), phase 2b
rust/src/                    PyO3 bridge (zsa0_rust) — rebuilt on top of the new crates in phase 3
src/zsa0/                    Python: network, training loop, evaluation
src/zsa0/viewer/             self-contained HTML replay viewer (docs/REPLAY_FORMAT.md)
scripts/                     entry points: verify.sh, engine_match.py (real-engine batches), stdio_bots/
runs/                        generated output: verification failures, arena results, replays (gitignored)
```

Each bot-side component is its own crate so that parallel work on one cannot break the build of
another; crates that add bots ship their own arena binary built on `zsbots::arena` with an
extended bot registry, and every bot can also run as a stdio process (arena or real engine).

The old single-player toy (`rust/src/zootopia.rs`, `mcts.rs`, `self_play.rs`) stays in place
until phase 3 replaces it.

## Phase 1 — exact simulator

1. **Oracle** (`dotnet/Oracle`): console app referencing the EC2025 engine projects. Modes
   `rng`, `map`, `astar`, `game` (see `docs/ORACLE_PROTOCOL.md`). `game` runs the real
   `WorkerService.GameLoop` with mock dispatchers, takes commands on stdin, and dumps the full
   internal state (including private fields via reflection) after every tick.
2. **Rust port** (`rust/crates/zooscape/src/engine`):
   `dotnet_random.rs` (seeded `System.Random`), `mapgen.rs` (`MapGenerator`), `astar.rs`
   (exact tie-breaking), `settings.rs`, `game.rs` (state + tick), `dump.rs` (same JSON as the
   oracle).
3. **Verification** (`zs-verify`), all of which must report **zero** mismatches:
   * RNG: golden vectors for ≥1000 seeds including edge seeds.
   * Maps: byte-identical maps for ≥1000 seeds × several generator settings.
   * A*: identical full paths for ≥100k random start/end pairs over many maps.
   * Lockstep games: full internal state compared after every tick, for thousands of games with
     fuzzed command streams (random walks, greedy pellet eaters, zookeeper huggers, queue
     stuffing, idle animals, `UseItem` spam) and perturbed settings (small maps, fast power-up /
     zookeeper spawns) to force the rare branches.
   * Adversarial review: independent readers compare C# and Rust line by line and must turn
     every suspected difference into a failing lockstep scenario or drop it.
   * Stretch: replay the real tournament logs in `EC2025_submit` (commands inferred from
     movement, random spawns taken from the log) to confirm the tournament engine matched.

Exit criterion: the lockstep suite is clean and a single Rust game runs ≥100× faster than
real time per core.

## Phase 2 — an MCTS bot that works well

1. **Bot bridge** (`dotnet/BotBridge`): sisterbottina's unmodified `BotService` behind a
   JSON-lines stdio protocol, so it can play inside the Rust simulator.
2. **Arena** (`zs-arena`): N games in parallel, any mix of in-process Rust bots and external
   stdio bots, bots only receive what the real engine would send them, per-tick time budget
   enforced, results as JSON lines (score, placement, captures), optional replay files.
3. **Tracker**: rebuilds the hidden state (directions, streaks, zookeeper targets and retarget
   timers, respawn estimates) from the observation stream by running a shadow copy of the exact
   simulator and reconciling it with each observation.
4. **Search**: open-loop MCTS over the bot's own actions on the exact simulator — opponents
   driven by a cheap policy, zookeepers exact via a cached A* first-step table, rollouts with a
   pellet-greedy/safety-aware policy, value = discounted score gain with capture penalty. Several
   variants are built independently against the same `Bot` trait and selected by arena results
   (UCT with rollouts, decoupled-UCT for the four simultaneous movers, beam search as a non-MCTS
   control).
5. **Baselines**: random, greedy-nearest-pellet, the engine's `ReferenceBot`, sisterbottina.

Exit criterion: the best search bot is ahead of sisterbottina on mean placement over ≥200 arena
games at a per-move budget that fits the 200 ms tick, with a confidence interval that excludes
"no difference" — or a clear, measured statement that it is not.

## Phase 3 — training and inference pipelines

1. **Self-play data**: `zs-arena` in self-play mode writes (features, search policy, outcome)
   samples; features are stacked 51×51 planes (walls, pellets, each power-up, own/other animals,
   zookeepers and their targets) plus scalars (streak, held/active power-up, tick).
2. **Network + training** (`src/zsa0`): policy + value net trained on those samples, generation
   loop (self-play → train → gate against the previous generation in the arena). No GPU on this
   machine, so the net is small and exported for Rust-side inference.
3. **Network-guided search**: priors and leaf values from the net replace/augment rollouts;
   compared against the phase-2 bot at equal time budget.
4. **Watching games**: a self-contained HTML replay viewer fed by arena replay files, plus the
   official visualiser when playing on the real engine.

## Phase 4 — the real engine

1. `dotnet/SignalRShim`: the starter bot's SignalR client loop with the decision delegated to a
   stdio child process (`zs-bot`), so the Rust bot joins a real `Zooscape.dll` game.
2. `scripts/engine_match.sh`: same shape as `EC2025/srun2_2.sh` — start the published engine with
   a seed and map, start the MCTS bot and sisterbottina instances, collect scores.
3. Report: placements and scores over a batch of real-engine games, timing (missed ticks), and
   the answer to the question.

## How the work is checked

* The simulator is only called exact when the differential suite says so; every divergence found
  becomes a permanent regression scenario.
* Bot strength claims come from arena batches with seeds and confidence intervals, not single
  games; the same seeds are replayed for each bot under comparison.
* Real-engine results are reported separately from simulator results.

## Findings so far (2026-12-21)

* **The real engine is not fully deterministic.** Picking a spawn cell stops after 10 ms of
  wall-clock time; with competition settings about 1.2 % of ticks hit that timeout (20-34 per
  game, 40-1100 draws each), and a process's very first search can time out after a single draw
  while the JIT compiles it. The oracle logs every random draw (`rng_log`) so the Rust port can
  replay those ticks exactly; `--search-cap N` makes oracle games fully reproducible.
* **Animal processing order depends on the machine**: it is the enumeration order of a
  `ConcurrentDictionary<Guid, …>` (GUIDs and logical CPU count). The port takes it as an input.
* **Commands can lag a tick on the real engine.** The engine pops one command per animal per
  tick; when two commands sit in the queue (typically after the slow first tick) every later
  command is applied a tick late until a capture or a tick without a command. Native
  sisterbottina has 1-3 % of its commands applied late, the ReferenceBot ~7.5 %. The arena
  models this with a virtual clock fed by measured think times.
* **sisterbottina is not deterministic** (unseeded `Random`, identity-hash tie breaks): 8.8 % of
  its actions differ between two identical replays. Comparisons need many games.
* **Scores**: on the real engine at competition settings one sisterbottina scored 678,764 against
  three ReferenceBots (67k / 49k / 17k, each captured 33-67 times). Power-ups dominate: in a
  200-tick test the one bot that used a Scavenger scored 131,730, the other three ~45k.
* **Tournament logs** in `EC2025_submit`: 21 of 24 are from an early engine (49×49, one
  zookeeper, no power-ups); only the two June-6 logs use the final rules. Match-log tick T+1 holds
  the positions bots received as tick T.

## Status

- [ ] Phase 1 — exact simulator: oracle ✔, RNG/map/A* ports ✔, engine tick port ✔ — lockstep
      suite (`scripts/verify.sh`, ~40 min) 2026-12-21: 1560 games / 2,206,194 ticks compared with
      the full internal state, 0 mismatches (300 competition games, 50 per driver, 100 per settings
      overlay, random GUID orders, capped and timed-out spawn searches); `cargo test -p zooscape`
      replays 8 golden traces without dotnet. Speed: ~1.3 µs per tick on a warm cache, 0.5 µs per
      `Game::clone`, no heap allocation per tick. Independent adversarial review in progress.
- [ ] Phase 2 — MCTS bot that works well: observation/Bot interface ✔, BotBridge ✔, replay
      viewer ✔, arena ✔ (sisterbottina's arena scores match the real engine within noise; the
      Rust ReferenceBot agrees with the real one on 63,968/63,968 decisions; in-process and
      stdio bots score alike), tracker nearly done. Search bots in progress (2026-12-21): three
      independent designs — open-loop UCT (`zsbot_uct`), MCTS over macro-actions (`zsbot_macro`),
      beam/nested Monte Carlo search as a control (`zsbot_beam`) — plus a Rust port of
      sisterbottina (`zsbot_sister`) as opponent model, then a tournament (`zsbot_tournament`).
- [ ] Phase 3 — training + inference pipelines
- [ ] Phase 4 — real engine: SignalR shim ✔ and `scripts/engine_match.py` ✔ (verified with
      native, bridged and Python bots); final MCTS-vs-sisterbottina runs pending
