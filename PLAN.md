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

## Phase 3 — AlphaZero: training and inference pipelines

Goal: an AlphaZero-style bot. It runs PUCT search on the exact simulator, with priors and leaf
values from a policy/value network trained by self-play. It is compared with the best phase-2
bot at equal time budget, and with sisterbottina. Code: `rust/crates/zsbot_az` (features,
search, self-play, inference, bot) and `src/zsa0/az` (training, generation loop).

1. **Features** are computed the same way in self-play and at play time, from the observation
   stream plus the tracker. They never use the true hidden state or the engine RNG.
   - Map planes: animals, zookeepers and their tracked targets, power-ups, respawn estimates.
   - Scalars: streak, held/active power-up, scores, tick, spawn-timer estimates.
   - CPU cost decides the representation: egocentric crops with wrap, coarse global planes, and
     engineered distance and danger maps.
2. **Search**: open-loop PUCT over the animal's own actions, from tracker roots.
   - In self-play, one decoupled multi-agent search per tick gives policy targets for all four
     animals.
   - "Continue straight" is sent as nothing (it keeps timestamp priority), except after UseItem.
3. **Targets and training** (PyTorch, CPU or CUDA):
   - targets: the visit distribution for the policy, final placement utility for the value, the
     discounted points still to come, and short-horizon auxiliary targets;
   - a replay window over recent data;
   - a resumable one-command generation loop: data → train → export → gate in the arena →
     promote.
4. **Bootstrap**: behaviour cloning from the best phase-2 bot (beam search), before self-play.
5. **Inference in Rust** for both self-play and play, parity-tested against PyTorch. The
   competition bot is one binary that answers within the 150 ms budget.
6. **Compute** (measured 2026-12-21): a small full-board CNN (51×51 input, stride 2, 10 convs ×
   32 channels) evaluates ~180 positions/s at batch 256 on 12 threads, on a loaded machine.
   Networks must be small, and the pipeline is device-agnostic so the campaign can move to a GPU.
7. **Watching games**: the replay viewer, with the bot's per-tick notes (top moves, visits,
   value).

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

The short version is below. Every result, with its numbers, CIs, caveats and data paths, goes into
`RESULTS.md` as it comes in. The README keeps a high-level summary, and `REPORT.md` will be the final
write-up.

* **The real engine is not fully deterministic.** Picking a spawn cell stops after 10 ms of
  wall-clock time; with competition settings about 1.2 % of ticks hit that timeout (20-34 per
  game, 40-1100 draws each), and a process's very first search can time out after a single draw
  while the JIT compiles it. The oracle logs every random draw (`rng_log`) so the Rust port can
  replay those ticks exactly; `--search-cap N` makes oracle games fully reproducible.
  Stand-alone simulation (`Game::tick`, used by the arena and by search) caps a search at
  `DEFAULT_SEARCH_CAP` = 240 draws instead. A reviewer measured the effect: up to ~7-10 % fewer
  power-ups per game than a host that fits 500+ draws into 10 ms, when power-ups are left lying
  around; none for other play. sisterbottina's power-up counts in the arena match the real
  engine on this machine. Open item: calibrate the cap against the power-up counts in the
  June-6 competition logs.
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
* **First search-bot result (simulator, preliminary, 2026-12-21).** `zsbot_beam` is the non-UCT
  control: beam search over its own move sequences from tracker roots, with a sister-like
  opponent model. Lineup: 24 full games against three real sisterbottinas (BotBridge), timing
  model, 150 ms budget, seeds 7000-7023.
  - Placement: beam won 21/24, mean placement 1.21 against 2.93 for the sisterbottinas.
  - Score: 701k vs 511k, paired +190k [+134k, +247k].
  - The sisterbottinas played normally: 0.82 % of their commands were late, in the real-engine
    range.
  - Where the margin comes from: Scavengers, 2.88 per game for beam vs 0.96 per sisterbottina,
    ~62k each. A "territory" term models the engine's power-up spawn rule so beam is the closest
    animal when one appears. Beam was also captured 0.12 times per game vs 0.43, and scored ~12 %
    more outside Scavengers.
  - Tracker vs true state: no measurable difference.
  - Caveats: the machine was loaded (load 14-26), and there are no real-engine games yet.
  - Two later runs at load up to 71 handicapped the sisterbottinas (4.5 % and 1.9 % late, more
    captures). Do not use them for claims.
* **UCT result (simulator, 2026-12-21).** `zsbot_uct` is open-loop UCT over its own moves from 8
  tracker roots, with greedy rollouts and a generic opponent model. Lineup: 24 games against three
  real sisterbottinas, 150 ms, sisterbottinas 0.36 % late.
  - Ahead on every point estimate, but not significant: placement 2.12 vs 2.62, paired -0.50
    [-1.15, +0.15]; score +32k [-9k, +72k].
  - It is captured less (0.08 vs 0.39 per game) and breaks its streak less often.
  - It wins only its 25 % share of Scavengers, because it has no model of where power-ups spawn.
* **Macro-action MCTS result (simulator, 2026-12-21).** `zsbot_macro` is a tree over up to 3
  macros (trail 10 ticks, fetch a power-up, go to a dense region, use an item now or at a chosen
  cell, flee). Each node gets a rollout to 80 ticks ahead, values are backed up as maxima, and the
  first step passes a 6-tick exact escape check.
  - Clean run (final-l1-24: 24 games, median load 10, sisterbottinas 0.40 % late): it beats
    sisterbottina. Paired placement -0.94 [-1.49, -0.39], score +103k [+39k, +168k], 12 wins.
    One game was lost to a command-backlog bug, fixed afterwards.
  - The final run after the fix (median load 59) is biased: the sisterbottinas were 4.33 % late
    and captured 1.04 times per game.
  - Where the edge comes from: the 7-step trail lookahead (the biggest single gain), 0.12-0.17
    captures per game, and Scavengers used in denser boxes (83k per use vs 61k).
  - Unlike for beam, a spawn-coverage term cost too many pellets and is off.
* **Game knowledge matters more than the search algorithm.** Beam's lead is mostly the spawn-rule
  territory term. Macro MCTS's lead comes from its macro-actions and escape check. UCT over
  single moves, with neither, only matches sisterbottina.
* **Load handicaps the real sisterbottina.** In the macro bot's final run (median load 59) the
  BotBridge sisterbottinas were late on 4.33 % of commands, which inflates any search bot's margin.
  The tournament therefore uses the verified Rust port (`builtin:sister-rs`, ~0.5 ms per
  decision, cannot be late) as the main opponent. It cross-checks against the real bot only at
  low load, and reports the real bot's late rate.
* **First real-engine result (2026-12-21).** Beam (v7, stdio through SignalRShim) against three
  native sisterbottinas: 16 games, 200 ms ticks, seats rotated, seeds 9100-9115, load median 19.
  - Beam won 14/16, mean placement 1.19 vs 2.94, score 686k vs 498k.
  - Paired: +188k [+108k, +268k] points, placement -1.75 [-2.14, -1.36].
  - sisterbottina had 1.12 % of commands queued (a tick late). In the 11 games under 1 %: 10 wins,
    +179k [+106k, +252k].
  - The arena had predicted +190k for the same bot.
  - Each native sisterbottina keeps a core busy, so run at most 2 real games at a time.
* **MCTS on the real engine (2026-12-21).** Macro MCTS (final binary, with the backlog fix) against
  three native sisterbottinas, on the same 16 seeds, load median 27.
  - 13/16 wins, ahead of the sisterbottina mean in 16/16.
  - Paired: +136k [+85k, +188k], placement -1.75 [-2.04, -1.46].
  - sisterbottina 1.08 % queued. In the 12 games under 1 %: +146k.
  - Against beam on the same seeds: +52k [-41k, +144k] for beam, placement equal, so the two are not
    distinguishable on the real engine.
* **Four-way league, real engine (2026-12-21).** Beam won 13/16; above macro 14/16 (+81k [+23k,
  +139k]), above uct 15/16, above sisterbottina 14/16.
  - Plackett-Luce order: beam > macro > uct > sisterbottina. Only beam's top spot is robust in
    the bootstrap.
  - Scavengers decide it. The nearest animal at spawn takes the Scavenger 61 times in 70. Beam was
    the unique nearest 22 times and took all 22. Macro and uct held a cloak at 20 and 34 of 77
    spawns. That costs uct pickups, but hardly macro, which uses the cloak on the step in.
  - In this field macro's margin over sisterbottina falls to +42k [-4k, +87k], n.s.
* **Graft (2026-12-22, simulator, 48 pairs each).** Beam's spawn model, a slot policy and a queue
  drain improve uct: placement -0.52 [-0.93, -0.11], 15 -> 26 wins. Beam's spawn model does not
  measurably help macro: -0.10 [-0.41, +0.20]. Details: `RESULTS.md#e-graft`.
* **Second four-way league, real engine (2026-12-22),** with the improved uct: all three beat
  sisterbottina on score (beam +166k, uct +99k, macro +89k). Details: `RESULTS.md#e-fourway2`.
* **Simulator tournament (2026-12-22, 408 games).** Against 3 Rust sisterbottinas, 64 games per bot:
  beam +171k, macro +84k, uct +43k, all significant. Four-way order: beam > macro > uct >
  sisterbottina (macro against uct n.s.). The port and the C# bot give the same margins. Beam loses
  nothing measurable at 75 ms. Details: `RESULTS.md#e-tournament`.
* **Tournament logs** in `EC2025_submit`: 21 of 24 are from an early engine (49×49, one
  zookeeper, no power-ups); only the two June-6 logs use the final rules. Match-log tick T+1 holds
  the positions bots received as tick T.

## Status

- [x] Phase 1 — exact simulator ✔ (2026-12-21). Oracle, RNG/map/A* ports and engine tick port.
      - Independent adversarial review: three reviewers (tick/scoring, zookeepers,
        spawning/power-ups) compared the C# and Rust line by line and turned every suspicion
        into a lockstep scenario. They found no rule divergence.
      - Fix pass: the confirmed tooling-level differences are fixed at the root, each with
        permanent regressions in `tests/scenarios/`. The settings file is now bound exactly as
        .NET binds it (BOM, System.Text.Json rules, case-insensitive keys, .NET string
        conversion, .NET `List.Sort` order of `PowerUps.Types`). `file:` maps with a BOM are read
        correctly. Engine exceptions during play are reproduced at the same tick
        (`Game::failure`). Two oracle bugs are fixed: NaN/Infinity settings, and a `--search-cap`
        warm-up leak.
      - Final full suite (`scripts/verify.sh`, ~50 min at 8 jobs, now including every scenario
        file and a 416-case settings-binding corpus): 2655 games, 2,698,276 ticks compared with
        the full internal state, 0 mismatches.
      - `cargo test -p zooscape` replays the 8 golden traces, the binding corpus and the exception
        cases without dotnet.
      - Speed: ~1.3 µs per tick on a warm cache, 0.5 µs per `Game::clone`, no heap allocation per
        tick.
      - Only known, unavoidable difference: the real engine's 10 ms spawn-search timeout (see
        Findings). `zk_arrived` is unreachable: it fired 0 times in 2655 games and stays as a
        tripwire.
- [ ] Phase 2 — MCTS bot that works well: observation/Bot interface ✔, BotBridge ✔, replay
      viewer ✔, arena ✔ (sisterbottina's arena scores match the real engine within noise; the
      Rust ReferenceBot agrees with the real one on 63,968/63,968 decisions; in-process and
      stdio bots score alike), tracker ✔ (200 games × 4 perspectives: every hidden field exact
      — streaks, cage ticks, power-ups used, own queue, zookeeper direction/target/retarget
      counter — except an opponent's direction after bumping a wall, 99.2 %; zookeeper positions
      predicted 10 ticks ahead 99.99 %; ~0.25 ms per update). Search bots in progress (2026-12-21): three
      independent designs — open-loop UCT (`zsbot_uct`), MCTS over macro-actions (`zsbot_macro`),
      beam/nested Monte Carlo search as a control (`zsbot_beam`) — then a tournament
      (`zsbot_tournament`). Rust port of sisterbottina ✔ (`zsbot_sister`, `builtin:sister-rs`).
      - Exact logic: with the C# tie-breaks made deterministic, it matches a patched C# copy
        on 151,523/151,523 decisions and 16,600/16,600 fuzzed states.
      - Normal play: it agrees with the real bot 93.4 % of the time, the same as the real bot
        agrees with itself (93.3 %).
      - Score, captures and power-ups used match within the confidence intervals.
      - 0.44 ms per decision, against 13 ms for the real bot through BotBridge.
      - It is the fast in-process opponent, opponent model and AlphaZero teacher.
- [x] Phase 3 — AlphaZero training + inference pipelines. Pipeline built (2026-12-21), reviewed twice
      (12 defects fixed, 2026-12-22), first GPU campaign in the night of 2026-12-22 (below).
      - Code: `zsbot_az` (features, AVX2 inference, Rust/PyTorch parity, decoupled PUCT, self-play
        shards, `builtin:az`, stdio bot), `zsbot_az_py` (batched GPU evaluation) and `src/zsa0/az`
        (training, resumable campaign).
      - The search now counts points as well as the final place, and the network has 39 more inputs
        about power-ups (RESULTS.md, `e-az-points`).
      - Campaign `beam1` on the laptop's GTX 1660 Ti (2026-12-22 22:33 to 2026-12-23 01:37): generation 0
        imitates beam search, then 17 generations of self-play. The network alone went from −15k to
        +80k against three sisterbottinas (simulator, 200 games each). With search: +141k [+115k,
        +167k], 45 of 64 wins. Settings: `scripts/gpu/beam1.json`.
      - Next: longer training. The last networks were still improving. Self-play is limited by the CPU,
        so a machine with more cores helps more than a faster GPU.
- [x] Phase 4 — real engine: SignalR shim ✔ and `scripts/engine_match.py` ✔ (verified with
      native, bridged and Python bots). Beam vs 3 native sisterbottinas ✔ (2026-12-21): 14/16
      wins, +188k [+108k, +268k]. Macro MCTS vs 3 native sisterbottinas ✔ (same seeds): 13/16
      wins, ahead in 16/16, +136k [+85k, +188k]. Beam minus macro: +52k [-41k, +144k], n.s.
      Four-way league on the real engine ✔ (native sisterbottina, beam, macro, uct in the same
      16 games, rotated seats). Beam won 13 and finished above each of the others in 14-15 of 16
      (+81k over macro). Macro, uct and sisterbottina are not separable at 16 games. The games are
      viewable (`src/zsa0/viewer/record_engine.py`).
      AlphaZero vs 3 native sisterbottinas ✔ (2026-12-23, same seeds): 13/16 wins, +131k [+76k, +187k].
      Improved UCT vs 3 ✔: 7/16 wins, +60k [-5k, +126k], n.s. Third four-way with AlphaZero ✔: all three
      search bots beat sisterbottina, not separable from each other. CPU time per move measured ✔: about
      650 tries in 140 ms on one core. `docs/how-the-bots-think.html` explains the bots. Pending: larger real-engine
      batches, if a ranking of the search bots is wanted.
