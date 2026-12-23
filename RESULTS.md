# zsa0 results notebook

This notebook collects the results behind one question: would an MCTS-type bot have beaten
**sisterbottina**, the heuristic C# bot submitted to the Entelect Challenge 2025 (Zooscape)?
Entries are appended as results come in, newest last. Every result is labelled **simulator** (the
Rust arena on the exact engine port) or **real engine** (the unmodified C# engine). `REPORT.md`
will be the polished final write-up; this file is the running record.

## How to read the numbers

- **Simulator or real engine.** *Simulator* means `zs-arena` games on the Rust port of the engine.
  *Real engine* means the unmodified C# `Zooscape.dll`, with bots connected over SignalR. All games
  use the competition settings (51×51 generated map, 4 animals, 2,000 ticks of 200 ms) unless an
  entry says otherwise. Scores are engine points; k = thousand.
- **Placement** runs from 1 (best) to 4 (worst), from the engine's final ranking.
- **Mean ± 95 % CI** is a t-interval over games unless an entry says otherwise. When one spec
  fills several seats (three sisterbottinas), the per-game mean of those seats is one sample.
- **Paired difference**: in each game, the bot's score or placement minus the mean of the named
  opponents' seats (usually the sisterbottinas), averaged over games on the same seeds, with a
  95 % t-interval. A negative placement difference or a positive score difference means the bot
  is ahead. "Beats" is used only when this interval excludes zero.
- **Late command**: a command the engine applies after the tick it was meant for (computed from
  state T, applied after tick T+1). The engine takes one command per animal per tick, so one slow
  reply leaves a backlog that can delay later commands too.
- **150 ms budget**: search bots get 150 ms of wall-clock time per move, inside the 200 ms tick.
- **Timing model** (the arena default): states are published every 200 ms; a bot starts on a state
  when it is published (or when it finishes the previous one) and its command arrives 2 ms after
  it finishes thinking; commands are queued in arrival order before each tick. Slow replies are
  therefore late as they would be on the real engine, except that the default treats the engine's
  ticks as punctual (its slow first tick is modelled only on request, see [arena](#e-arena)).
  *Fixed* timing delivers every command on time and is reproducible with deterministic bots.
- **Lineups**: **L1** = [bot, sisterbottina ×3]; **L2** = [bot, ReferenceBot ×2, greedy]. Seats are
  shuffled per game. In the L1 runs so far, sisterbottina is the unmodified C# bot behind
  `dotnet/BotBridge`; `sister-rs` is its Rust port. ReferenceBot is the engine's sample bot (in the
  arena its exact Rust port, `builtin:refbot`, unless an entry says otherwise); greedy is a built-in
  nearest-pellet bot.
- **Seeds**: bots under comparison play the same seeds, but sisterbottina is not deterministic, so
  the same seed does not give the same game.
- **Load** is the 1-minute load average of the development machine (14 logical CPUs), which other
  jobs shared during most runs. Ranges come from a run's `.load` file when there is one, otherwise
  from the bot's report.
- **Truth runs** let a bot search from the true engine state instead of its tracker: a diagnostic,
  not a legal bot.
- **Data paths** are relative to the repository root. `runs/` is git-ignored, so they exist only on
  the machine that played the games: the development machine, or, for the entries from the GPU night of
  22-23 December ([AlphaZero search](#e-az-points) onwards), the GPU laptop (12 logical CPUs).

## Headline numbers (kept current)

**Current answer (2026-12-23):** yes, on the real engine, for MCTS and for AlphaZero too.
- **AlphaZero on the real engine:** after three hours of training on a laptop GPU it won 13 of 16 games against
  three native sisterbottinas, +131k points per game [+76k, +187k].
- **Four-way league with AlphaZero:** sisterbottina, beam, improved UCT and AlphaZero in the same real-engine
  games. All three search bots beat sisterbottina, which won none of 16. The three are too close to rank.
- **MCTS on the real engine:** macro-action MCTS beat three native sisterbottinas on the unmodified
  engine. It won 13 of 16 games and finished ahead of the sisterbottina mean in all 16: placement
  −1.75 [−2.04, −1.46], +136k points per game [+85k, +188k].
- **Beam on the real engine:** beam search, a Monte Carlo planner without tree statistics, did the
  same on the same 16 maps: 14 wins, +188k [+108k, +268k]. The difference between the two (+52k for
  beam, [−41k, +144k]) is not significant, and their placements are the same.
- **First four-way league:** with sisterbottina, beam, macro and the original UCT in the same real-engine
  games, beam was clearly strongest. It won 13 of 16 and was ahead of macro by +81k [+23k, +139k] per game. In
  that field macro's margin over sisterbottina shrinks to +42k [−4k, +87k], which is not
  significant, because beam takes most of the Scavengers.
- **The simulator agrees:** it predicted both results, +190k for beam and +103k for macro (the latter
  from an older macro binary with a backlog bug).
- **Tournament in the simulator**, 64 games per bot against three Rust sisterbottinas: all three
  search bots beat it. Beam +171k [+142k, +199k], macro MCTS +84k [+63k, +105k], plain UCT +43k
  [+20k, +66k].

Each real-engine claim rests on 16 games; the 408-game tournament backs them up in the simulator.
The original UCT was only level with sisterbottina on the real engine. An improved UCT beat it there by
+99k [+45k, +154k] in a second four-way, in which all three search bots finished ahead. Against three
sisterbottinas that version was ahead by +60k [−5k, +126k], which is not significant. In the third four-way it
was ahead by +97k [+44k, +150k].

Is it the game knowledge or the search algorithm that matters? Partly answered: adding beam's spawn
model, an item-slot policy and a queue drain made UCT better (placement −0.52 [−0.93, −0.11]), but
beam's spawn model did not measurably help macro. What puts beam ahead of macro is still open.

| Finding | Kind | Key number | Entry |
|---|---|---|---|
| The simulator is the competition engine | Rust port vs C# engine, lockstep | 2,655 games, 2,698,276 ticks of full internal state: 0 mismatches | [exact](#e-exact) |
| The arena reproduces real-engine results | arena vs real engine | sisterbottina's score, arena vs real: t = −0.71 (8 games) and −0.79 (6 games); Rust ReferenceBot = C# one on 63,968 of 63,968 decisions | [arena](#e-arena) |
| The tracker recovers the hidden state | simulator, scripted opponents | streaks, cage ticks, its own queue and zookeeper state 100 % exact; an opponent's direction 99.2 % (wall bumps); 0.25 ms per update | [tracker](#e-tracker) |
| sisterbottina has an exact Rust port | simulator | 151,523 of 151,523 identical decisions with pinned tie-breaks; 93.4 % agreement with the real bot vs its own 93.3 %; 0.44 ms per decision | [port](#e-sister) |
| Scavengers decide games | simulator | one use is worth about 48k-86k points; the animal nearest at spawn won 27 of 29 (development batch) | [power-ups](#e-powerups) |
| Beam search (non-MCTS control) vs sisterbottina | simulator, L1, 24 games | **beats**: placement −1.72 [−2.09, −1.35], score +190k [+134k, +247k] | [beam](#e-beam) |
| UCT vs sisterbottina | simulator, L1, 24 games | ahead on point estimates, not significant: placement −0.50 [−1.15, +0.15], score +32k [−9k, +72k]; settled by the tournament below | [uct](#e-uct) |
| Tournament: each search bot vs sisterbottina | simulator, 64 games per bot vs 3 Rust sisterbottinas | **all beat it**: beam +171k [+142k, +199k], macro +84k [+63k, +105k], UCT +43k [+20k, +66k] | [tournament](#e-tournament) |
| Beam's game knowledge added to the MCTS bots | simulator, 48 paired games per bot vs 3 Rust sisterbottinas | UCT improves: placement −0.52 [−0.93, −0.11], 15 → 26 wins. Macro does not measurably: −0.10 [−0.41, +0.20] | [graft](#e-graft) |
| Third four-way league, with AlphaZero | real engine, 16 games, seats rotated | all three beat sisterbottina: UCT +97k [+44k, +150k], beam +86k [+38k, +135k], AlphaZero +56k [+33k, +80k]; not separable from each other | [four-way 3](#e-fourway3) |
| Improved UCT vs sisterbottina on the real engine | real engine, 16 games vs 3 native sisterbottinas | ahead, not significant: 7 wins in 16; placement −0.50 [−1.36, +0.36], score +60k [−5k, +126k] | [real engine, UCT](#e-real-uct) |
| Second four-way league, with the improved UCT | real engine, 16 games, seats rotated | all three beat sisterbottina on score: beam +166k [+118k, +213k], UCT +99k [+45k, +154k], macro +89k [+38k, +141k] | [four-way 2](#e-fourway2) |
| Macro-action MCTS vs sisterbottina | simulator, L1, 24 games, opponents 0.40 % late | **beats**: placement −0.94 [−1.49, −0.39], score +103k [+39k, +168k] | [macro](#e-macro) |
| Load handicaps the real sisterbottina | simulator | 4.3-4.5 % late commands in the two runs where its think times were longest, vs 0.17-1.93 % in the other six; the tournament uses the Rust port | [load](#e-load) |
| AlphaZero vs sisterbottina on the real engine | real engine, 16 games vs 3 native sisterbottinas | **beats**: 13 wins in 16, ahead in 15 of 16; placement −1.58 [−2.08, −1.08], score +131k [+76k, +187k] (simulator predicted +141k) | [real engine, AlphaZero](#e-real-az) |
| AlphaZero vs sisterbottina | simulator, 64 games vs 3 Rust sisterbottinas, 300 simulations | **beats**: 45 wins in 64; placement −1.50 [−1.71, −1.29], score +141k [+115k, +167k] | [AlphaZero, simulator](#e-az-sim) |
| Self-play makes the AlphaZero network stronger | simulator, the network without search, 200 games per generation | −15k after imitating beam search, +80k after 17 generations: +95k [+75k, +115k] | [campaign](#e-az-campaign) |
| AlphaZero's thinking fits the 200 ms turn on a CPU | one thread of an i7-9750H | 0.2 ms per try, about 650 tries in 140 ms; 64 tries (13 ms) already win 45 of 64 simulator games | [CPU time](#e-az-cpu) |
| What the AlphaZero network looks at | 30,000 self-play positions, one kind of input scrambled at a time | moves: food nearby; place: the scoreboard; points to come: power-ups and the clock | [network](#e-az-looks) |
| AlphaZero on map styles it never trained on | simulator, 64 maps for each of 6 styles vs 3 Rust sisterbottinas, 16 tries per move | **beats** sisterbottina on all six: from +80k [+56k, +105k] (few junctions) to +137k [+116k, +157k] (small maps); competition style +102k | [maps](#e-az-maps) |
| GPU speedup | GTX 1660 Ti Mobile (Turing) vs i7-9750H | training 6.5×, whole self-play games 1.6× | [GPU](#e-gpu) |
| Beam search vs sisterbottina on the real engine | real engine, 16 games vs 3 native sisterbottinas | **beats**: 14 wins in 16; placement −1.75 [−2.14, −1.36], score +188k [+108k, +268k] (simulator predicted +190k) | [real engine](#e-real-beam) |
| Macro-action MCTS vs sisterbottina on the real engine | real engine, 16 games vs 3 native sisterbottinas | **beats**: 13 wins in 16, ahead in 16 of 16; placement −1.75 [−2.04, −1.46], score +136k [+85k, +188k] | [real engine, MCTS](#e-real-macro) |
| Four-way league: sisterbottina, beam, macro and UCT in the same games | real engine, 16 games, seats rotated | beam won 13. It finished above macro in 14 of 16 (+81k [+23k, +139k]), above UCT in 15 and above sisterbottina in 14. Macro, UCT and sisterbottina could not be separated | [four-way](#e-fourway) |

## Entries

<a id="e-harness"></a>
### 2026-12-20 — Bots can play the real engine, and a bridged sisterbottina plays like the native one

`dotnet/SignalRShim` lets any stdio bot join a real `Zooscape.dll` game, and
`scripts/engine_match.py` runs batches of them. Both were verified with native, bridged and Python
bots (PLAN.md). In 20 short games with two native and two bridged sisterbottinas (300 ticks, 16 of
them at 100 ms per tick), the bridged bots scored the same as the native ones within noise. In the
first full game at competition settings, one native sisterbottina scored more than ten times as
much as each of three ReferenceBots.

| Real engine | Games | Result |
|---|---|---|
| 2 native + 2 bridged sisterbottinas, 300 ticks: seeds 301-308 twice at 100 ms per tick, 401-404 at 200 ms | 20 | native 83.7k, bridged 79.7k per bot; paired bridged − native −4.0k [−18.3k, +10.2k], not significant (computed here from results.jsonl) |
| 1 native sisterbottina + 3 ReferenceBots, 2,000 ticks, seed 4242 | 1 | sisterbottina 678,764 points, 0 captures; ReferenceBots 67,229 / 48,963 / 16,858 points, captured 33 / 65 / 67 times |

**Why it matters:** the final answer has to come from the real engine, and this is how a search bot
gets there. BotBridge lets the same unmodified sisterbottina play both in the arena and on the real
engine.

**Caveats:** the bridging check uses 300-tick games, 16 of the 20 at 100 ms per tick (half the
competition tick), and one of the two 100 ms batches (`verify-b2`) ran with the shim's queue guard
off; machine load was not recorded.

**Data:** `runs/engine/verify-a/`, `verify-b1/`, `verify-b2/`, `verify-b3/`, `verify-c/`
(results.jsonl and engine logs). No agent report.

<a id="e-exact"></a>
### 2026-12-21 — The simulator is exact: 0 mismatches in 2.7 M ticks of full engine state

`dotnet/Oracle` runs the unmodified engine classes and dumps the full internal state, private fields
included, after every tick. `zs-verify` plays the same fuzzed command streams (random walks, greedy
pellet eaters, zookeeper huggers, idle animals, queue stuffing, UseItem spam, power-up hunters,
campers on the zookeeper spawn) through the oracle and the Rust port, under competition and
perturbed settings, and compares the states. The first full suite passed. Three independent
reviewers (tick order and scoring; zookeepers; spawning and power-ups) then compared the C# and the
Rust line by line and turned every suspicion into a lockstep scenario. They found no rule
divergence. They confirmed four tooling-level differences. Three never arise in competition games:
the settings binder (.NET matches keys case-insensitively and converts strings), map files with a
byte-order mark, and settings the Rust refused at start-up where the C# throws later in the game.
The fourth is the spawn-search time limit (below). The fix pass fixed the first three at the root,
each with permanent regression files (among them a 416-case settings corpus recorded from the
oracle), and fixed two oracle bugs. The final suite, which now runs every scenario file, passed
again.

| Check (Rust port vs C# oracle) | Size | Mismatches |
|---|---|---|
| `System.Random` | 2,000 seeds, 2,500,000 values | 0 |
| map generator | 1,000 cases over 9 generator specs, 2,233,032 values | 0 |
| zookeeper A* | 100,000 queries on 100 maps; 445,250 all-pairs queries on 11 maps (zookeeper reviewer) | 0 |
| lockstep suite before the fix pass | 1,560 games, 2,206,194 ticks | 0 |
| lockstep suite after the fix pass | 2,655 games, 2,698,276 ticks (incl. 1,095 scenario games), plus 416 settings-binding cases | 0 |

The checks were also shown to catch bugs. One deliberate bug (score after capture computed in `i64`
instead of `int`) was caught in 4 of 4 overflow games. 19 of the zookeeper reviewer's 21 one-line
mutants were caught; the other 2 change code that cannot be reached. In the final suite, 122 games
whose settings make the engine throw ended with both engines throwing the same exception in the
same tick. Eight golden traces let `cargo test` replay lockstep games without .NET.

| Speed (competition settings, load about 7.6) | Result |
|---|---|
| one tick, warm first-step cache | 1.29 µs (776k ticks/s, about 155,000× real time) |
| one tick, cold cache, incl. `Game::new` | 8.34 µs (0.017 s per 2,000-tick game) |
| `Game::clone` / `clone_from` | 473 ns / 212 ns |
| heap allocations per tick | 0 once buffers have grown |

The fix pass did not slow the engine down.

**The real engine is not fully deterministic, and the simulator handles that explicitly.**

- A spawn-cell search retries random cells until one is valid or 10 ms of wall-clock time has
  passed. With competition settings about 1.2 % of ticks hit the limit (20-34 per game, 40-1,100
  draws each), and a process's first search can time out after one draw while the JIT compiles it
  (PLAN.md). The oracle logs every random draw, so the port replays those ticks exactly
  (`Game::tick_replay`).
- Stand-alone simulation (`Game::tick`, used by the arena and by search) caps a search at 240
  draws, about the median a timed-out search made on the development machine (crate doc). Measured
  effect (review-spawning, 20 games per cap, a random-walk driver that fires held power-ups): 6.8 /
  7.3 / 7.8 / 8.4 / 8.6 / 8.3 power-ups spawned per game for caps 40 / 120 / 240 / 500 / 1,100 /
  3,000, so about 7-10 % fewer than on a host that fits 500 or more draws into 10 ms. With an idle
  driver it is 4.5 per game at every cap. sisterbottina's power-up counts in the arena match the
  real engine (3.75 vs 4.0 and 5.6 vs 5.5 per game, see [arena](#e-arena)).
- The engine processes animals in the enumeration order of a `ConcurrentDictionary<Guid, …>`, which
  depends on the bots' GUIDs and the CPU count. The port takes the order as an input. It only shows
  in the order of equal final scores (crate doc); all 24 four-animal orders were verified.

**Why it matters:** every search bot plans on this engine, and every simulator result in this
notebook runs on it. With zero mismatches over 2.7 M ticks of full state, a simulator result is a
result about the competition engine, up to the timeout-driven randomness above. The speed clears
the plan's bar of 100× real time per core by three orders of magnitude.

**Caveats:** after the first failed spawn search, a stand-alone game's random stream differs from
any particular real-engine run. The cap is not yet calibrated against the competition's final-rules
logs. Benchmarks ran on a shared machine; expect up to about 2× variation.

**Data:** `runs/verify/suite-20261221-083811.log` (before the fix pass),
`runs/verify/suite-20261221-123212.log` and `runs/engine-fix/verify-full.out` (after),
`runs/review-tick/`, `runs/review-zookeeper/`, `runs/review-spawning/`. Reports:
`runs/reports/engine-port.json`, `review-tick.json`, `review-zookeeper.json`,
`review-spawning.json`, `engine-fix.json`.

<a id="e-quirks"></a>
### 2026-12-21 — The engine has quirks that matter for play, and the port reproduces them

These come from reading the C# for the port, from the three reviews and from the bot work. Every
engine rule below is reproduced exactly by the port. The source is given in brackets.

**Zookeepers**
- The retarget interval is 20 ticks, the class default. The competition `appsettings.json` sets
  `TicksBetweenZookeeperRecalculate`, a key nothing reads; the engine reads
  `TicksBetweenZookeeperRetarget` [review-zookeeper].
- A zookeeper targets the viable animal with the strictly smallest Manhattan distance. A tie means
  no target, and the zookeeper stands still. The reviewer's batch had 7,967 ties in 82,000 ticks,
  all under stress settings (up to 10 zookeepers, retargets every 1-3 ticks), and calls ties a key
  exploitable behaviour [review-zookeeper].
- Distances and A* do not wrap around the map edges, but animals do, so wrap tunnels are safe spots
  [review-zookeeper].
- After a capture or a cloak, the zookeeper drops its target and stands still for that tick. A
  second zookeeper in the same tick can still pick an animal the first one just caught, and then
  loses its tick too [review-zookeeper, review-tick].
- The `zk_arrived` case (a zookeeper already on its target's cell) cannot happen: any animal on a
  zookeeper's cell is captured first, and zookeepers cannot enter cages. It fired 0 times in 2,655
  suite games and stays as a tripwire [engine-fix].

**Commands and timing**
- Continuous movement repeats the animal's last command *with its original timestamp*, and
  commands are applied in timestamp order. So an animal moving on an old command goes before one
  that has just sent a fresh command, when both reach for the same cell or power-up [PLAN.md,
  review-tick]. Beam and UCT send nothing when the engine would repeat their command anyway [bot
  reports].
- A repeated `UseItem` re-activates every tick, so after a `UseItem` a bot must send an explicit
  move [PLAN.md, zsbot_az doc].
- The command queue accepts 11 commands (a `Count > CommandQueueSize` check with a size of 10). A
  capture clears the queue and forgets the last command, so a caught animal waits in its cage until
  it sends a new one [PLAN.md].
- On the real engine the first tick is slow (about 286 ms while the JIT warms up), so states 1 and
  2 arrive together. A bot that answers every state then carries a one-command backlog, and each
  later command is a tick late, until its first capture or a tick without a command. The real
  ReferenceBot has 11.6 % of its commands queued behind another for this reason [PLAN.md, arena].
- One slow reply can make a bot late for the rest of the game in the same way. Beam and macro both
  lost a game to this (macro: 758 of 1,044 commands late in one game, which it finished 4th). Both
  now send nothing while one of their commands is still queued [bot-beam, bot-macro].

**Power-ups and randomness**
- A Scavenger scores every pellet and power pellet in the 11×11 box around the animal, each tick
  for 5 ticks, and leaves them on the board [PLAN.md]; see [power-ups](#e-powerups).
- A Chameleon Cloak only stops zookeepers targeting the animal; walking into a zookeeper still
  captures [PLAN.md].
- An animal that holds a power-up cannot pick up another: the engine refuses the pickup (51,987
  refusals in the first suite) [engine-port].
- `PowerUps.Types` are bound in .NET's sort order (BigMooseJuice, ChameleonCloak, PowerPellet,
  Scavenger), and the weighted type draw has a `>=` off-by-one: with every weight set to 1 the four
  types come out 2:1:1:0, so Scavenger never spawns [review-spawning].
- Obstacles never spawn (the C# has `// TODO: Spawn obstacle.`), but their timer and spawn-cell
  search still consume random numbers [PLAN.md, review-zookeeper].
- A power-up that spawns on a pellet removes the pellet [zooscape crate doc].

**Logs**
- 21 of the 24 tournament logs from the competition come from an early engine (49×49, one
  zookeeper, no power-ups); only the two June-6 logs use the final rules. In a match log, tick T+1
  holds the positions bots received as tick T [PLAN.md].

**Why it matters:** these rules decide who gets a contested pellet, when zookeepers stand still,
and what a bot can exploit. A simulator that missed one would reward the wrong behaviour.

**Data:** `rust/crates/zooscape/tests/scenarios/` (`review-*/` and `engine-fix/`: the lockstep
scenarios behind these findings). Reports: `runs/reports/review-tick.json`, `review-zookeeper.json`,
`review-spawning.json`, `engine-fix.json`, `engine-port.json`, `bot-beam.json`, `bot-macro.json`.

<a id="e-arena"></a>
### 2026-12-21 — The arena reproduces real-engine results

`zs-arena` plays games in parallel with any mix of in-process Rust bots and external stdio bots,
including the unmodified C# sisterbottina through BotBridge. Bots get only what the engine would
send them, and the timing model decides which commands are late. The arena was checked against
real-engine games on the same seeds and seat order.

| Check | Arena (simulator) | Real engine | Verdict |
|---|---|---|---|
| Rust ReferenceBot vs the C# one, same observations, 8 games | 63,968 of 63,968 decisions agree | — | exact |
| 1 sisterbottina + 3 ReferenceBots, seeds 4242-4249: sisterbottina score | 585,963 (sd 71,150) | 609,896 (sd 63,054) | Welch t = −0.71 |
| same seeds: sisterbottina captures / power-ups per game | 0.25 / 3.75 | 0.25 / 4.0 | it won 8 of 8 in both |
| 4 sisterbottinas, seeds 5151-5156, lockstep: score per bot | 506,734 (sd 49,419) | 517,806 (sd 48,178) | t = −0.79 |
| same seeds: power-ups / captures per bot per game | 5.6 / 0.3 | 5.5 / 1.1 | |
| same seeds, real-time pacing under the same heavy load as the real games: score / captures / commands queued behind another | 500,790 / 1.3 / 3.43 % | 517,806 / 1.1 / 3.31 % | t = −0.87 |
| Rust ReferenceBot in-process vs the C# one over stdio, 1 sisterbottina + 3 ReferenceBots, 40 games, seeds 6000-6039 | 59,823 vs 52,960 per ReferenceBot | — | paired +6.9k ± 10.8k (normal approximation, t = 1.25): no difference |

Late commands: in the arena, sisterbottina was late on 0.00 % of its commands in the first lineup
and 0.73 % with 4 sisterbottinas (lockstep, the default virtual clock). Under load average about 100
it rose to 5.4 % (real-time pacing) and 4-16 % (lockstep). On the real engine it had 0.3 % of its
commands queued behind another in the first lineup and 3.31 % in the heavily loaded 4-sisterbottina
games; the ReferenceBot had 11.6 %. The arena models the engine's slow first tick only when asked
(`--engine-first-tick-ms 286`), which gives the ReferenceBot 15.0 %.

Throughput at load 30-45: in-process baseline bots 23,843 games/h at 8 jobs; 1 sisterbottina + 3
ReferenceBots 343 games/h at 2 jobs; 4 sisterbottinas 106 games/h at 3 jobs.

**Why it matters:** sisterbottina's arena results carry over to the real engine within noise, and
in-process Rust bots get no advantage over stdio bots, so arena comparisons are fair.

**Caveats:** the real-engine samples are small (8 and 6 games), and the 4-sisterbottina real games
ran at load up to about 100 (two games cut by a machine suspend were re-run). The timing model uses
measured wall-clock think times, so results depend on machine load and are not bit-reproducible. A
ReferenceBot score gap in the arena agent's first 8 games (49.5k in-process vs 79.3k over stdio) was
noise: the 40-game check shows no difference.

**Data:** `runs/arena/b-i/`, `b-i-refbridge/`, `b-ii-lockstep/`, `b-ii-rt/`, `real-i/`,
`real-ii-valid.jsonl`, `real-ii-redo/`, `refbot-shadow/`, `lead-refgap-builtin/`,
`lead-refgap-refbridge/`, `c-timing/`, `e-throughput/`. Reports: `runs/reports/arena.json`,
`lead-refgap.json`.

<a id="e-tracker"></a>
### 2026-12-21 — The tracker recovers the hidden state from what a bot sees

Bots see cells, animals and zookeeper positions. Streaks, zookeeper targets and retarget counters,
command queues, the pellet respawn schedule and spawn timers are hidden. `zstracker` replays every
engine tick against the observation, keeps every way the moves could have gone that fits what was
seen, and hands the search a full engine state: a point estimate, or samples drawn from its
hypotheses. It was scored against the true state in 200 competition games from each animal's point
of view (1,599,200 observations), with scripted driver bots.

| Hidden quantity (simulator, 200 games × 4 perspectives) | Exact |
|---|---|
| streaks, cage ticks, power-ups used, own queue, last command and direction | 100 % |
| zookeeper direction, target and retarget counter | 100 % (5,200,592 of 5,200,592 targets) |
| an opponent's direction | 99.23 %; every miss follows a move into a wall, which the observation cannot show |
| pellet respawns | recall 99.989 %, precision 99.970 %; respawn tick off by 7.6 ticks on average |
| spawn timers, mean absolute error | power-up 5.7, obstacle 12.8, zookeeper 3.9 ticks |
| positions of existing zookeepers 10 ticks ahead | 99.992 % (518,216 of 518,256) |
| cost of `update()` | mean 253 µs, p99 411 µs CPU time (load 40-60); `root()` 3.2 µs |

Harder conditions hold up too. With 5 % of its own commands late, the tracker learns the rate (0.049
at game end) and gets its own queue right 97.3 % of the time. With 2 % of states missing, it fills
7,606 of 7,768 gaps by simulation, without a resync. It can also start mid-game (tick 600).

At bot level no cost of tracking could be measured, though the intervals are wide. Planning from the
true state did not measurably help any bot (simulator, L1, 12 paired games each): beam tracker minus
truth +76k [−48k, +200k] (v4 against the v5 truth run) and −2.5k [−93k, +88k] (v7); UCT truth minus
tracker +18k [−64k, +100k]; macro truth minus tracker placement +0.17 [−0.59, +0.92]. At decision
level, UCT's decisions from the tracker agree with its decisions from the truth 93.9 % of the time,
against 93.3 % for two truth searches with different seeds (297 decisions in 3 games).

**Why it matters:** the search bots plan from an exact engine state built only from information a
real bot gets, so their results do not lean on hidden information.

**Caveats:** scored with scripted drivers, not sisterbottina, and not yet on observation streams
from the real engine. Opponents' command backlogs cannot be seen: with 5 % late commands, animal
positions one tick ahead match only 84 % of the time. The game-level truth comparisons ran at
different loads from the tracker runs they are compared with.

**Data:** `runs/tracker/*.json` and `*.txt`; `runs/bots/beam/final-l1-truth/`,
`runs/bots/uct/final/L1_truth/`, `runs/bots/macro/final2-truth-l1-12/`. Reports:
`runs/reports/tracker.json`, `bot-beam.json`, `bot-uct.json`, `bot-macro.json`.

<a id="e-sister"></a>
### 2026-12-21 — The Rust port of sisterbottina is exact, and shows how sisterbottina plays

`zsbot_sister` (`builtin:sister-rs`) is a literal port of the submitted bot's decision code. The C#
is not deterministic: it breaks ties in its search queues by the identity hash of a freshly
allocated list, which changes per process, and it calls an unseeded `Random`. So the port was
checked two ways: decision by decision against a copy of the C# patched only to pin those
tie-breaks, and in normal play against the real bot, where the yardstick is how often the real bot
agrees with itself.

| Check (simulator, fixed timing; agreement intervals are Wilson intervals over decisions) | Result |
|---|---|
| deterministic mode vs patched C#, 43 games (4 sisterbottinas; 1 + 3 ReferenceBots; four small or fast overlays) | 151,523 of 151,523 decisions identical |
| fuzzed observations | 16,600 of 16,600 identical |
| normal play, 4 sisterbottinas, 20 games: port vs real bot | 93.36 % [93.24, 93.48] |
| same states, real bot vs real bot (the ceiling) | 93.33 % [93.20, 93.45] |
| normal play, 1 sisterbottina + 3 ReferenceBots, 16 games: port vs real / ceiling | 92.42 % / 92.31 % |
| time per decision | 0.44 ms (p99 1.57 ms, load 4-5; 0.56 ms at load 17-21), against 13.2 ms (p99 61 ms, load about 20) for the real bot through BotBridge |

| Scores (simulator, fixed timing; intervals from the report, normal approximation) | Port | Real bot |
|---|---|---|
| 4 sisterbottinas: score per bot (port 100 games, real 40) | 527,964 ± 6,659 | 537,918 ± 11,739 |
| same: captures / power-ups per bot per game | 0.345 / 5.24 | 0.269 / 5.52 |
| 1 sisterbottina + 3 ReferenceBots: sisterbottina score (port 100 games, real 16) | 573,741 ± 17,028 | 567,048 ± 43,190 |

Paired over the 40 common seeds, the port is captured slightly more often: +0.163 ± 0.135 per bot
per game (normal approximation; the t-interval, ± 0.140, computed here from the `games.jsonl` files,
also just excludes zero). Score (−13.6k ± 13.7k) and power-ups (−0.21 ± 0.37) show no difference.

As an opponent model inside a search (four port models simulate 10 ticks from the true state, at
every 5th state of the 20-game run):

| Prediction matches the real bot | 1 tick | 5 ticks | 10 ticks |
|---|---|---|---|
| command, full re-decision (0.61 ms each) | 93.7 % | 78.3 % | 68.2 % |
| position, full re-decision | 93.7 % | 73.3 % | 58.3 % |
| position, following the last plan (no cost) | 93.7 % | 62.8 % | 38.1 % |

For comparison, beam's and UCT's own opponent models predict the exact position 81-82 %, 39-40 %
and 18-20 % of the time at 1, 5 and 10 ticks, and macro's predicts the next step 82-84 % of the time
(bot reports, measured on other states). None of the three search bots uses the port as its
opponent model yet.

What the port shows about sisterbottina:
- **Tick 1:** its dead-end analysis runs in a background task, so on the first state that data is
  still null. `DijkstraSearch` then usually throws a NullReferenceException and the bot sends
  nothing. The real engine logs no command at tick 1 either.
- **Randomness:** two identical replays differ on 8.8 % of its actions (PLAN.md). Its searches are
  bounded by step counts, not time (crate doc), so CPU load mainly changes whether its replies
  arrive in time, not what it decides (see [load](#e-load)).
- **Captures are rare:** 0.27-0.48 per bot per game in these batches.
- **The escape routine never runs in full games:** `EscapeZookeeper` never triggered in any full
  game, real or port. It is verified only on 4,112 fuzzed states.

**Why it matters:** PLAN.md gives the port three roles: the fast in-process opponent (it can never
be late), an opponent model for search, and the AlphaZero teacher. Agreement at the ceiling means
the remaining differences are the C#'s own randomness.

**Caveats:** only fixed timing was used; the port has not run under the arena timing model or on
the real engine. The C# `SortedSet` also drops a search entry whose cost and 32-bit hash both equal
another's, about once per 10⁴-10⁵ searches; the port does not model that.

**Data:** `runs/bots/sister/` (`det-*`, `golden-*`, `fuzz-300`, `agree-4real`, `agree-4real-b`,
`agree-1real3ref`, `self-port`, `score-4port-100`, `score-1port3ref-100`, `score-4real-b`). Report:
`runs/reports/sister-port.json`; doc comment of `rust/crates/zsbot_sister/src/lib.rs`.

<a id="e-powerups"></a>
### 2026-12-21 — Power-ups, and Scavengers above all, decide games

A Scavenger scores every pellet and power pellet in the 11×11 box around the animal, each tick for
5 ticks, and leaves them on the board (PLAN.md). It has the lowest rarity weight (2, against 10 for
power pellets, 6 for cloaks and 4 for Big Moose Juice; `Settings::competition()` in the zooscape
crate). There were 5.0-6.4 per game in the L1 runs (139 in beam's 24 games, 153 in UCT's, 119 in
macro's final run). A power-up spawn is attempted roughly every 50 ticks (25-75), on a random cell
that was empty or held a pellet at the start and still does, is more than 10 cells (Euclidean) from
every animal, and has no other power-up within its 41×41 box. So the animal nearest to a spawn has a
large edge, and the spawn rule makes the location partly predictable.

| Evidence | Value |
|---|---|
| real engine, 200-tick test: the one bot that used a Scavenger vs the other three | 131,730 vs about 45k each (PLAN.md) |
| simulator, points per Scavenger use: beam L1 / its sisterbottinas | +61.8k / +47.9k |
| simulator, points per Scavenger use: UCT L1 / its sisterbottinas | about 60k / 52k |
| simulator, points per Scavenger use: macro L1 (after the late fix) / its sisterbottinas | 83.1k / 60.6k |
| simulator, Scavengers won by the animal nearest at spawn (UCT dev batch, 12 games of 800 ticks) | 27 of 29 |
| simulator, macro dev batch (v1): Scavenger races where a sisterbottina was nearer at spawn | macro lost 19 of 23 |
| simulator, share of Scavengers won: beam (models the spawn rule) | 68 of 139 (49 %); 2.88 per game vs 0.96 per sisterbottina |
| simulator, share won: macro (no spawn model; uses them in dense boxes) | 34-37 % (40 of 119 in the final run) |
| simulator, share won: UCT (no spawn model) | 38 of 153 (25 %, its seat share) |
| simulator, beam dev batches (6 games of 800 ticks) before / after adding the spawn-rule term: nearest at spawn | 4 of 20 / 6 of 16, and it won all 6 |

Captures matter less but still count: each costs 10 % of the score. Beam, UCT and macro (its clean
run) were caught 0.12, 0.08 and 0.17 times per game, against 0.43, 0.39 and 0.39 for the
sisterbottinas in the same games. Accepting a capture to get a Scavenger can pay: in a development
game UCT took a Scavenger in a dead end, was caught, and used it after respawning (about 55k gained
against a loss of about 10k). Holding the wrong item costs Scavengers, because a holder cannot pick
up another power-up. UCT picked up 4.0 cloaks per game against 1.7 for the sisterbottinas. It was
holding an item at 32 of the 153 Scavenger spawns in its L1; in 7 of those it was within 2 moves of
the nearest rival, and it lost 4.

**Why it matters:** whoever is nearest when a Scavenger appears usually gets it, and one use is
worth tens of thousands of points. Beam, which models the spawn rule, won about half of them. Macro
got more points per use. UCT, with neither, won its seat share and was not significantly better
than sisterbottina. An AlphaZero network would have to learn the same things.

**Caveats:** the per-use values and Scavenger counts come from the bot reports' replay analysis.
Macro's 83.1k / 60.6k come from its load-handicapped final run (see [load](#e-load)). The 27-of-29
and 19-of-23 figures come from development batches.

**Data:** `runs/bots/beam/final-l1/`, `runs/bots/beam/dev-v2.log`, `dev-v3.log`,
`runs/bots/uct/final/L1/`, `runs/bots/uct/dev/`, `runs/bots/macro/final2-l1-24/`,
`runs/bots/macro/v1-l1-12/`. Reports: `runs/reports/bot-beam.json`, `bot-uct.json`,
`bot-macro.json`.

<a id="e-beam"></a>
### 2026-12-21 — Beam search beats sisterbottina in the simulator

`zsbot_beam` is the non-UCT control: a Monte Carlo planner that keeps no tree statistics. Each tick
it takes the tracker's point estimate plus 3 sampled roots, rolls the opponents forward with a cheap
sisterbottina-like policy, and runs a beam search over its own move sequences 40 ticks deep on the
exact engine. The best plan for each first move, plus the top 6 plans, are then re-scored on the
other roots. Its evaluation includes a territory term: the chance of being the nearest animal when
the next power-up spawns, computed from the engine's spawn rule. Against three real sisterbottinas
it won 21 of 24 games.

| Run (simulator, timing model, 150 ms) | Games, seeds | Load | Beam | sisterbottinas | Paired placement | Paired score | Beam wins |
|---|---|---|---|---|---|---|---|
| **L1, v4 (main result)** | 24, 7000-7023 | 10-27 | 701k ± 55k, place 1.21 | 511k ± 13k, place 2.93 | **−1.72 [−2.09, −1.35]** | **+190k [+134k, +247k]** | 21 |
| L1, v7 (final code), stopped after 12 games | 12, 7000-7011 | 24-71 | 643k ± 84k, 1.25 | 498k ± 35k, 2.92 | −1.67 [−2.19, −1.14] | +145k [+58k, +232k] | 10 |
| L1, v5, from the true state | 12, 7000-7011 | 10-41 | 645k ± 57k, 1.25 | 495k ± 25k, 2.92 | −1.67 [−2.05, −1.28] | +151k [+86k, +215k] | 9 |
| L2, v6 | 12, 8000-8011 | 27-69 | 679k ± 90k, 1.00 | — | — | vs greedy +342k [+254k, +431k]; vs ReferenceBot +592k [+489k, +696k] | 12 |

In the main run the sisterbottinas were late on 0.82 % of their commands, no more than the native
bot on the real engine (1-3 %, PLAN.md). In the v7 and truth runs they were late on 4.45 % and
1.93 % (see [load](#e-load)), so the claim rests on the main run.

Where the margin comes from (main run):
- **Scavengers:** 2.88 per game for beam against 0.96 per sisterbottina, worth +61.8k per use
  against +47.9k. Beam was the nearest animal at 61 of the 139 Scavenger spawns and won 68. Uses ×
  value gives about 178k per game for beam and 46k per sisterbottina, a gap of about 132k of the
  190k margin (arithmetic on the report's figures).
- **Captures:** 0.12 per game against 0.43.
- **Everything else:** outside Scavengers beam scores about 12 % more than a sisterbottina.

Think time (main run): mean 59.6 ms; p99 108.5 ms on average and 144.0 ms in the worst game;
maximum 191.6 ms; 24 of 47,976 decisions over 150 ms and 4 over 180 ms; no late commands. About
8,800 simulations per decision (beam width 110, depth 39). The default setting uses about 60 of
the 150 ms.

**Why it matters:** this was the first clear evidence on the question. Search on the exact
simulator, with an evaluation that knows where power-ups appear, beats sisterbottina by a wide
margin in the simulator.

**Caveats:** simulator only; the real-engine batch is running ([pending](#pending)). The machine was
loaded during every run (load about 10-71; the bot rules ask for below about 10). The main run used
v4; the final code (v7) differs only under time pressure and was checked on 12 games at heavy load.
Load ranges are from the `.load` files; the report quotes 14-26 and 10-68 for the main and L2 runs.

**Data:** `runs/bots/beam/final-l1/` (with `final-l1.log` and `final-l1.load`), `final-l1-v7/`,
`final-l1-truth/`, `final-l2-v6/`, `dev-v2.log`, `dev-v3.log`; measured binaries in
`runs/bots/beam/bin/`. Report: `runs/reports/bot-beam.json`.

<a id="e-uct"></a>
### 2026-12-21 — UCT is ahead of sisterbottina only on point estimates

`zsbot_uct` runs open-loop UCT over its own moves from 8 sampled tracker roots, with greedy,
zookeeper-aware rollouts 20 ticks deep and a generic greedy opponent model. It has no model of where
power-ups spawn. It uses its whole budget: 138 ms per move on average, about 3,100 iterations.

| Run (simulator, timing model, 150 ms) | Games, seeds | Load (report) | UCT | sisterbottinas | Paired placement | Paired score |
|---|---|---|---|---|---|---|
| **L1** | 24, 5000-5023 | mean 20.8 (6.5-40.9) | 586k ± 40k, place 2.12, 10 wins | 555k ± 14k, place 2.62 | **−0.50 [−1.15, +0.15]** | **+32k [−9k, +72k]** |
| L1, from the true state | 12, 5000-5011 | mean 62.9 (51-70) | 570k ± 43k, 2.08 | 554k ± 36k, 2.64 | −0.56 [−1.40, +0.29] | +16k [−32k, +64k] |
| L2 | 12, 6000-6011 | mean 35.4 (4.5-68) | 574k ± 53k, 12 wins of 12 | — | — | vs greedy +233k [+177k, +289k] |

UCT is ahead on every point estimate, but not significantly. It placed above the sisterbottinas'
average in 15 of 24 games, and the arena's summary estimates 72-75 games for 80 % power at this
effect size. The sisterbottinas were late on 0.36 % of their commands.

| L1, per game | UCT | sisterbottina |
|---|---|---|
| captures (points lost to them) | 0.08 (1.8k) | 0.39 (12.3k) |
| streak resets | 7.0 | 12.3 |
| Scavenger points | 93k | 80k |
| Scavengers won | 38 of 153 (25 %) | — |
| cloaks picked up | 4.0 | 1.7 |
| scoring ticks | 1,760 | 1,772 |

It is caught less and keeps its streak longer, but it wins only about its seat share of Scavengers,
because it has no model of where they will appear. It also collects too many cloaks: it was holding
an item at 32 of the 153 Scavenger spawns, and it lost every Scavenger in its three worst games.

**Tree reuse hurt.** Keeping the previous tree, with visit counts decayed by half, made the bot pick
moves that fresh statistics rated lower. In the development batches (12 games of 800 ticks, fixed
work of 1,000 iterations per move) scoring ticks per game fell from 708 to 654 in the version that
added reuse (along with other changes); the same version with reuse off scored 727. Reuse is off by
default.

Think time (L1): mean 138.3 ms; p99 at most 148.9 ms in every game; maximum 209.1 ms; 2 of 47,976
moves over 180 ms; no late commands.

**Why it matters:** UCT over single moves, with no spawn model, no macro-actions and no escape check,
is not significantly better than sisterbottina. Next to the beam and macro results, this is why
PLAN.md concludes that game knowledge in the search matters more than the search algorithm.

**Caveats:** not significant at 24 games. The machine was loaded: iterations per move ranged from
1,687 to 5,307 by game. The truth run is confounded by load (2,027 iterations per move against
about 2,560 in L1 on the same seeds). Parameters were set by reasoning and by probing single
positions, not tuned.

**Data:** `runs/bots/uct/final/L1/`, `L1_truth/`, `L2/` and their `*.summary.txt`;
`runs/bots/uct/dev/`; frozen binary `runs/bots/uct/zs-uct-arena.final`. Report:
`runs/reports/bot-uct.json`.

<a id="e-load"></a>
### 2026-12-21 — Machine load handicaps the real sisterbottina

The real sisterbottina runs as a .NET process behind BotBridge, and its think times grow when other
jobs load the machine. Slow replies become late commands, as they would on an overloaded real
engine. Across the eight L1 runs so far, the two runs where its think times were longest (means of
46-50 ms, against 14-31 ms) are the two where it was late on 4.3-4.5 % of its commands. The 1-minute
load average is only a rough guide: in UCT's truth run, at load 51-70, it was late on just 0.58 %.

| L1 run (simulator) | Games | Load | sisterbottina think, mean / mean per-game p95 (ms) | Late commands | Captures per game |
|---|---|---|---|---|---|
| macro, after the late fix, from the true state | 12 | 6-46 | 15.9 / 44.8 | 0.17 % | 0.47 |
| UCT | 24 | 6.5-40.9 | 20.7 / 54.8 | 0.36 % | 0.39 |
| macro, before the late fix | 24 | 6.5-40.5 | 14.4 / 37.7 | 0.40 % | 0.39 |
| UCT, from the true state | 12 | 51-70 | 30.7 / 77.2 | 0.58 % | 0.33 |
| beam v4 (main result) | 24 | 10-27 | 21.2 / 58.9 | 0.82 % | 0.43 |
| beam v5, from the true state | 12 | 10-41 | 28.5 / 75.0 | 1.93 % | 0.75 |
| macro, after the late fix | 24 | 14-70 | 45.7 / 126.0 | 4.33 % | 1.04 |
| beam v7 | 12 | 24-71 | 50.3 / 131.1 | 4.45 % | 1.28 |

Pooling all 432 sisterbottina seat-games of these runs:

| Late commands in the game | Seat-games | Captures per game | Mean score |
|---|---|---|---|
| under 1 % | 282 | 0.38 | 531k |
| 1-3 % | 67 | 0.60 | 522k |
| 3-6 % | 57 | 1.09 | 490k |
| 6 % or more | 26 | 2.12 | 454k |

For reference, on the real engine the native sisterbottina had 0.3 % of its commands queued behind
another in the first lineup and 3.31 % in heavily loaded games (see [arena](#e-arena)); PLAN.md
gives 1-3 % late for the native bot.

**Decision:** the tournament uses the verified Rust port (`builtin:sister-rs`, about 0.5 ms per
decision, cannot be late) as the main opponent. It cross-checks against the real bot only at low
load, and reports the real bot's late rate (PLAN.md).

**Why it matters:** a handicapped opponent inflates a search bot's margin. Results against the real
sisterbottina are only trusted when its late rate is in the real-engine range.

**Caveats:** observational. The runs differ in search bot, seeds and load, so the pooled table shows
an association, not a measured effect. Computed here from the `results.jsonl` files; load ranges
come from the `.load` files, or from the UCT report for the UCT runs.

**Data:** `runs/bots/beam/final-l1/`, `final-l1-truth/`, `final-l1-v7/`,
`runs/bots/uct/final/L1/`, `L1_truth/`, `runs/bots/macro/final-l1-24/`, `final2-l1-24/`,
`final2-truth-l1-12/` (results.jsonl and `.load` files).

<a id="e-macro"></a>
### 2026-12-21 — Macro-action MCTS beats sisterbottina in the simulator

`zsbot_macro` is MCTS over macro-actions on the exact engine, planning from the tracker's state. A
node is the state after up to 3 macros: eat along a trail for 10 ticks, fetch a power-up, go to one
of the 2 densest pellet regions, use the held item now or at a chosen cell, or flee. Each new node
gets one rollout of a default policy (which has a 7-step pellet lookahead) to 80 ticks ahead, and
values are backed up as maxima. Before a move is sent, a 6-tick exact escape check replaces it if it
is unsafe. Opponents chase power-ups the way sisterbottina does and otherwise follow the
nearest-pellet trail; this predicts their next step 82-84 % of the time. It has no spawn-rule term:
one was tried and left off (below).

| Run (simulator, timing model, 150 ms) | Games, seeds | Load | Macro | Opponents (sisterbottinas' late rate) | Paired placement | Paired score | Macro wins |
|---|---|---|---|---|---|---|---|
| **L1, before the late fix (the claim)** | 24, 5000-5023 | 6.5-40.5 | 624k ± 58k, place 1.79 | 520k ± 19k, place 2.74 (0.40 %) | **−0.94 [−1.49, −0.39]** | **+103k [+39k, +168k]** | 12 |
| L1, after the late fix | 24, 5000-5023 | 14-70 | 594k ± 43k, 1.46 | 495k ± 19k, 2.85 (4.33 %) | −1.39 [−1.86, −0.92] | +99k [+55k, +143k] | 17 |
| L1, after the fix, from the true state | 12, 5000-5011 | 6-46 | 616k ± 55k, 1.67 | 529k ± 24k, 2.78 (0.17 %) | −1.11 [−2.02, −0.20] | +87k [+25k, +149k] | 8 |
| L2, after the fix | 12, 6000-6011 | 16.5-30 | 652k ± 74k, 1.00 | greedy 352k, ReferenceBot 102k | — | vs greedy +300k [+211k, +389k] | 12 |

The claim rests on the first run, in which the sisterbottinas played normally (0.40 % late, 0.39
captures per game). That binary had a bug: after one slow decision it kept sending a command every
tick into a queue that already held one, so every later command was a tick late. Macro itself was
late on 5.9 % of its commands, all in one game (seed 5001: 758 of 1,044 late; it finished 4th). The
bug only hurt macro. The fixed binary sends nothing while a command is queued, and was late on
0.05 % of its commands. Its 24-game run ran at load up to 70: the sisterbottinas were late on 4.33 %
and were captured 1.04 times per game, which inflates that margin. On the same seeds, fixed run
minus first run: macro's placement −0.33 [−0.90, +0.23] (t-interval computed here from the two
`results.jsonl` files; the bot report's [−0.88, +0.21] used t = 2.0 instead of 2.07 for 23 degrees
of freedom).

Where the edge comes from (bot report):
- **Trail lookahead:** the 7-step pellet lookahead was the biggest single gain: mean place 1.92 to
  1.42 on the same 12 development seeds (fixed timing, 200 expansions per move; that step also
  changed the cloak value and fetch range).
- **Escape check:** 0-0.17 captures per game, against 0.3-1.0 for the sisterbottinas in the same
  runs.
- **Scavengers:** it took 34-37 % of them (seat share 25 %) and scored 83-86k per use against
  61-63k for the sisterbottinas, by setting them off in denser pellet boxes.
- **No spawn term:** a spawn-coverage term, which helped beam, made macro the nearest animal at more
  spawns (21 % to 28.5-32 %) but cost too many pellets: mean place got worse in both tests (1.92 to
  2.42, and 1.42 to 1.92).

Think time: in the first run, mean 71 ms, per-game p99 at most 162 ms, maximum 319 ms, about 199
expansions per decision. After the fix, at load up to 70: mean 114 ms, per-game p99 at most 174 ms,
maximum 264.5 ms, 135 expansions per decision.

**Why it matters:** this is the first evidence that an MCTS-type bot beats sisterbottina: in the
simulator, over 24 games, against normally playing opponents. It does so with macro-actions and an
escape check, without beam's spawn-rule term. The answer stays preliminary until the tournament and
the real-engine runs.

**Caveats:** simulator only; not run on the real engine. The claim run used the binary with the
backlog bug, a handicap for macro, not for its opponents. The fixed binary has not had a run at low
load; its report expects heavy load to understate it (135 expansions per decision instead of
300-800). Under load its think time can pass 180 ms (17 of 24 games of the fixed run, all at load
40-70), though only 7 of its 12,927 commands were late. No tracker cost is measurable at 12 games
(truth minus tracker placement +0.17 [−0.59, +0.92]).

**Data:** `runs/bots/macro/final-l1-24/` (with `.log` and `.load`), `final2-l1-24/`,
`final2-truth-l1-12/`, `final2-l2-12/`; development runs `v1-l1-12/`, `v2-spawn13k-l1-12/`,
`v3-look7-l1-12/`, `v4-spawnlite-l1-12/`. Report: `runs/reports/bot-macro.json`.

<a id="e-az"></a>
### 2026-12-21 — The AlphaZero pipeline runs end to end (smoke scale)

`zsbot_az` (Rust: features, network inference, PUCT search, self-play, the bot) and `src/zsa0/az`
(PyTorch training and the generation loop) ran a two-generation smoke campaign on CPU: teacher
games, behaviour cloning, self-play with search, training, a gate against the previous best net,
and promotion. The point was to test the plumbing, not to measure strength.

| Step (simulator, smoke campaign) | Result |
|---|---|
| teacher games (greedy bot as teacher) | 64 games, 127,933 samples, 2,179 ticks/s (3,922 games/h) |
| gen000: behaviour cloning, tiny net (about 25k parameters), 1,500 steps on CPU | held-out policy top-1 94.2 % (agreement with the teacher's move); value accuracy 76.7 % |
| gen001 self-play with gen000 (32 or 8 simulations, 25 % full searches) | 8 games, 14.0 simulations per search on average, 127.5 ticks/s (229 games/h) |
| gate gen001 vs gen000 (8 games, 16 simulations) | placement 2.19 vs 2.81; utility difference +0.42 [+0.002, +0.83] (utility 1, 1/3, −1/3, −1 for places 1-4): promoted |
| gen002 self-play with gen001 | 8 games, 186 ticks/s (336 games/h) |
| gate gen002 vs gen001 | placement 2.50 vs 2.50; utility difference 0.00 [−0.42, +0.42]: not promoted |
| evaluation: gen001 in play (tiny net, 150 ms, timing model) with sisterbottina, greedy and ReferenceBot, 4 games, seeds 60000-60003 | sisterbottina 1st in all 4 (490k-729k), az 2nd in all 4 (376k-456k); in 2 more games with az over stdio (seeds 60100-60101) az was 3rd and 2nd, sisterbottina 1st |

Design measurements (`zsbot_az` crate doc; load 20-35, CPUs at 1.0-1.4 GHz):

| Net | Input crop radius | Channels × blocks | Parameters | Evaluations/s, 1 thread, batch 1 / 4 / 16 | Simulations per 150 ms move |
|---|---|---|---|---|---|
| tiny | 5 | 16 × 1 | 25,132 | 4,010 / 5,339 / 7,012 | about 180 |
| small | 6 | 32 × 2 | 96,396 | 946 / 783 / 1,313 | about 30 |
| medium | 8 | 48 × 3 | 203,372 | 140 / 156 / 158 | about 6 |

- **Why small egocentric nets:** a small full-board CNN (51×51 input, stride 2, 10 convolutions ×
  32 channels) evaluated only about 180 positions/s at batch 256 on 12 threads, on a loaded machine
  (PLAN.md).
- **Why one tree per animal:** with about 2.5 legal moves per animal, a joint-action node has about
  40 children, and a few hundred simulations stay at depth 1-2. Per-animal trees reach a mean depth
  of 10-14 with about 180 simulations in 140 ms.
- **Inference parity:** Rust matches PyTorch to a maximum absolute difference of 1.6e-7 to 3.0e-7.
- **Self-play speed** with the tiny net on 4 threads: 207 ticks/s (373 games/h) at 32/8
  simulations, 119 ticks/s at 64/16.

**Why it matters:** the whole loop (data, training, export, Rust inference, search, gating) works,
and the measurements fix the network size that fits the 150 ms budget on this machine.

**Caveats:** smoke scale only: 8 self-play games and 8 gate games per generation say nothing about
strength, and the 4 games against sisterbottina (plus 2 over stdio) are too few for an interval.
The in-process sisterbottina games ran before a fix to az's command backlog, but az had no late
commands in them (report). The adversarial reviews of the pipeline are in progress, and the
training campaign comes after the tournament, possibly on a GPU.

**Data:** `runs/az/smoke/` (`metrics.jsonl`, `campaign.log`, `config.json`, `state.json`);
`runs/az/evals/sister_inproc/`, `sister_stdio/`. Source: doc comment of
`rust/crates/zsbot_az/src/lib.rs`. Report: `runs/reports/az-pipeline.json`.

<a id="e-real-beam"></a>
### 2026-12-21 — On the real engine, beam search beats three native sisterbottinas

This is the first **real-engine** result. Beam (binary v7, the final code) ran as a stdio bot through
the SignalR shim against three native sisterbottinas: the unmodified C# bot, connected to the
unmodified engine exactly as in the competition. The batch was 16 games at competition settings
(200 ms ticks, 2,000 ticks), seeds 9100-9115, with seats rotated so beam sat in each seat 4 times,
2 games at a time. Beam won 14 games.

| Real engine, 16 games | Beam | sisterbottina (per seat) |
|---|---|---|
| Mean score | 686,311 | 498,223 |
| Mean placement | 1.19 | 2.94 |
| Wins | 14 of 16 | 2 of 48 |
| Captured per game | 0.19 | 0.50 |
| Mean time from state to command at the hub | 73.6 ms | 29.9 ms |
| Commands applied a tick late (queued behind another) | 0 | 1,072 of 95,301 (1.12 %) |

| Paired, per game: beam minus the mean of the 3 sisterbottinas | All 16 games | 11 games where sisterbottina was late on < 1 % |
|---|---|---|
| Score | **+188k [+108k, +268k]** | +179k [+106k, +252k] |
| Placement | **−1.75 [−2.14, −1.36]** | −1.76 [−2.30, −1.22] |
| Beam ahead of the sisterbottina mean | 15 of 16 | 10 wins in 11 |

sisterbottina's late rate per game ranged from 0.23 % to 4.64 %. The one game at 4.64 % (seed 9102)
gave beam's largest margin (+599k, a score of 1.04 M). This is why the right-hand column leaves out
the five games at 1 % or more. Without them the margin barely moves, so sisterbottina's late
commands do not explain the result.

**Simulator vs real engine:** the arena's main beam run gave +190k [+134k, +247k] and placement −1.72
[−2.09, −1.35] against BotBridge sisterbottinas. On the real engine the same design gives +188k and
−1.75.

**Why it matters:** this answers the project's question on the real competition engine for a search
bot. With an exact model of the game, search beats the submitted heuristic bot by about 190k
points per game. It also confirms the simulator is a reliable stand-in for the real engine
when judging bot strength.

**Caveats:**
- 16 games; load median 19 (10.6-37.0, 1-minute average, 55 samples).
- Beam is not MCTS: it is a Monte Carlo beam planner without tree statistics. MCTS on the real engine
  is pending.
- The engine reported 1-4 duty-cycle overruns per game (its own slow ticks).
- Each native sisterbottina process kept a CPU core busy for the whole game (seen in `ps`), which is
  why only 2 games ran at a time.
- The shim's command gate held back a command when the previous one had visibly not been applied
  (`dotnet/SignalRShim/CommandGate.cs`). This uses only what the bot sees, so any bot could do the
  same.

**Data:** `runs/engine/beam-v7-vs-3sister/` (`results.jsonl`, per-game engine logs and player
directories), `runs/engine/beam-v7-vs-3sister.log`, `.load`. Binary: `runs/bots/beam/bin/zs-beam-bot-v7`.

<a id="e-real-macro"></a>
### 2026-12-21 — On the real engine, macro-action MCTS beats three native sisterbottinas

This is the MCTS **real-engine** result. The macro-action MCTS bot is a tree over macros (eat along a
trail, fetch a power-up, go to a dense region, use an item, flee), with rollouts on the exact engine,
max backup and a 6-tick escape check. It is the final binary, with the backlog fix. It ran as a stdio
bot through the SignalR shim against three native sisterbottinas on the unmodified engine. The setup
matched beam's batch: 16 games, seeds 9100-9115 (the same maps), rotated seats, 200 ms ticks,
2 games at a time. Macro won 13 games and finished ahead of the sisterbottina mean in every game.

| Real engine, 16 games | Macro MCTS | sisterbottina (per seat) |
|---|---|---|
| Mean score | 641,414 | 504,920 |
| Mean placement | 1.19 | 2.94 |
| Wins | 13 of 16 | 3 of 48 |
| Captured per game | 0.25 | 0.56 |
| Power-ups used per game | 7.06 | 4.58 |
| Mean time from state to command at the hub | 118.4 ms | 31.0 ms |
| Commands applied a tick late (queued behind another) | 0 | 1,035 of 95,405 (1.08 %) |

| Paired, per game: macro minus the mean of the 3 sisterbottinas | All 16 games | 12 games where sisterbottina was late on < 1 % |
|---|---|---|
| Score | **+136k [+85k, +188k]** | +146k [+83k, +209k] |
| Placement | **−1.75 [−2.04, −1.46]** | −1.78 [−2.11, −1.45] |
| Macro ahead of the sisterbottina mean | 16 of 16 | 12 of 12 (10 wins) |

**Against beam, on the same 16 maps:** per seed, beam's margin minus macro's margin is +52k points
[−41k, +144k], with a placement difference of 0.00 [−0.45, +0.45]. The two designs are not
distinguishable on the real engine at 16 games. Macro uses more power-ups (7.1 per game against
beam's 4.6). Beam wins more on Scavengers.

**Simulator vs real engine:** the clean simulator run of macro (an older binary that lost one game to
the backlog bug) gave +103k [+39k, +168k] and placement −0.94 [−1.49, −0.39]. The fixed binary on the
real engine does somewhat better, inside those intervals.

**Why it matters:** this answers the question as asked, for MCTS. An MCTS bot on an exact model of
the game beats the submitted sisterbottina on the real competition engine: 13 wins in 16, by about
136k points per game.

**Caveats:**
- 16 games.
- Load median 27 (10.5-44.6), higher than in beam's batch, partly from the user's own applications.
- sisterbottina's late rate was 1.08 % overall, from 0.23 % to 6.19 % per game. The 6.19 % game
  (seed 9104) is among the four left out of the right-hand column, and the margin holds without them.
- Macro's state-to-command time reached 332 ms in one game, but none of its commands were applied
  late. Its own queue rule and the shim's gate drained any backlog.

**Data:** `runs/engine/macro-final-vs-3sister/` (`results.jsonl`, engine logs, player directories
with the bot's verbose summaries), `runs/engine/macro-final-vs-3sister.log`, `.load`. Binary:
`runs/bots/macro/bin/zs-macro-bot-final`. Bot report: `runs/reports/bot-macro.json`.

<a id="e-fourway"></a>
### 2026-12-21 — In a four-way league on the real engine, beam beats the other three; macro MCTS, UCT and sisterbottina are not separable

The user asked for all the bots to play each other. sisterbottina (the native C# bot), beam (binary v7), macro-action MCTS (the final binary) and UCT (the final binary) played 16 **real-engine** games together on the unmodified engine. The seeds were 9100-9115, the maps of the two 1-vs-3 batches ([bot, sisterbottina ×3]; see [beam](#e-real-beam) and [macro](#e-real-macro)). The seat order [sisterbottina, beam, macro, UCT] was rotated by one each game, so each bot sat in each seat 4 times. Games ran at 200 ms per tick for 2,000 ticks, 2 at a time, with the engine's full logs on (one JSON state per tick). Each bot had its own nickname, so the engine's logs attribute every pickup, use and capture exactly. Beam won 13 games and finished above each other bot in at least 14 of the 16.

| Real engine, 16 games | beam | macro MCTS | UCT | sisterbottina |
|---|---|---|---|---|
| Mean placement | **1.31** [0.94, 1.69] | 2.69 [2.18, 3.19] | 2.94 [2.48, 3.39] | 3.06 [2.50, 3.63] |
| Mean score | **639k** [589k, 690k] | 559k [517k, 601k] | 519k [494k, 544k] | 517k [476k, 559k] |
| Wins | 13 | 1 | 0 | 2 |
| Placements 1st / 2nd / 3rd / 4th | 13 / 1 / 2 / 0 | 1 / 7 / 4 / 4 | 0 / 6 / 5 / 5 | 2 / 2 / 5 / 7 |
| Captured per game | 0 | 0.19 | 0.06 | 0.56 |
| Power-ups used per game | 3.50 | 7.00 | 6.06 | 5.81 |
| Think time: mean / worst game's p99 | 61 / 126 ms | 93 / 144 ms | 140 / 150 ms | — |
| Mean time from state to command at the hub | 73.8 ms | 109.7 ms | 148.1 ms | 23.0 ms |
| Commands applied a tick late (queued behind another) | 1 of 9,438 (0.01 %) | 0 of 8,159 (0 %) | 148 of 10,194 (1.45 %) | 105 of 31,852 (0.33 %) |
| Games late on more than 1.5 % of commands | 0 | 0 | 7 (at most 4.38 %) | 0 |

**Head to head.** Beam finished above each of the others in 14-15 of the 16 games. All three intervals exclude an even split, and so do its score margins. No other pair can be separated.

| Games of 16 in which the row bot finished above the column bot [95 % Wilson interval on the share] | beam | macro MCTS | UCT | sisterbottina |
|---|---|---|---|---|
| beam | — | **14** [0.64, 0.97] | **15** [0.72, 0.99] | **14** [0.64, 0.97] |
| macro MCTS | 2 [0.03, 0.36] | — | 10 [0.39, 0.82] | 9 [0.33, 0.77] |
| UCT | 1 [0.01, 0.28] | 6 [0.18, 0.61] | — | 10 [0.39, 0.82] |
| sisterbottina | 2 [0.03, 0.36] | 7 [0.23, 0.67] | 6 [0.18, 0.61] | — |

| Mean score difference per game, row − column [95 % paired t] | macro MCTS | UCT | sisterbottina |
|---|---|---|---|
| beam | **+81k** [+23k, +139k] | **+121k** [+65k, +176k] | **+122k** [+57k, +188k] |
| macro MCTS | | +40k [−10k, +90k] | +42k [−4k, +87k] |
| UCT | | | +2k [−58k, +62k] |

Exact sign tests on the placements give p = 0.004 for beam against macro, 0.0005 against UCT and 0.004 against sisterbottina. Every other pair has p ≥ 0.45.

**Rating.** A Plackett-Luce model fitted to the 16 full rankings gives the order beam > macro MCTS > UCT > sisterbottina. The maximum-likelihood fit exists, because every bot finished above every other at least once. The intervals come from 5,000 bootstrap resamples of whole games. Each resample is refitted with a weak prior (one virtual comparison per pair, split evenly), so that resamples without that property still give a fit.

| Plackett-Luce, 16 games | Log-strength vs sisterbottina: maximum likelihood | With the prior [95 % bootstrap interval] | P(wins a four-way game) [bootstrap] |
|---|---|---|---|
| beam | +2.40 | +2.09 [+1.13, +3.70] | 0.68 [0.49, 0.91] |
| macro MCTS | +0.48 | +0.42 [−0.37, +1.34] | 0.13 [0.04, 0.25] |
| UCT | +0.29 | +0.25 [−0.61, +1.11] | 0.11 [0.04, 0.18] |
| sisterbottina | 0 | 0 | 0.08 [0.02, 0.17] |

Beam came out strongest in 4,998 of the 5,000 resamples, but the full order held in only 43 % of them. Macro rated above UCT in 68 %, macro above sisterbottina in 85 % and UCT above sisterbottina in 72 %. Bradley-Terry fitted to the 96 pairwise outcomes gives the same order (+2.12, +0.41, +0.14).

**Where the points come from** (the engine's logs). 77 Scavengers spawned in the 16 games (4.8 per game), and every one was picked up. When one animal was the nearest at the moment a Scavenger appeared (path distance, with wrap-around), it took that Scavenger 61 times out of 70. The other 7 spawns had a tie for nearest.

| Per game, from the engine logs | beam | macro MCTS | UCT | sisterbottina |
|---|---|---|---|---|
| Scavengers picked up and used (share of the 77) | **1.94 (40 %)** | 1.06 (22 %) | 0.75 (16 %) | 1.06 (22 %) |
| Points per Scavenger use [95 % t over uses] | 78.5k [75.9k, 81.2k] | **84.7k** [82.4k, 87.0k] | 68.5k [63.6k, 73.4k] | 62.4k [52.4k, 72.3k] |
| Pellets scored per use (the engine's count, power pellets ×10) | 304 | 327 | 265 | 240 |
| Ticks a Scavenger was held before use | 13 | 36 | 5 | 40 |
| Spawns where it was the only nearest animal / took the Scavenger then | 22 / 22 | 15 / 13 | 16 / 12 | 17 / 14 |
| Spawns where it held another item ([correction](#e-graft): this rarely cost macro the Scavenger) | 6 | 25 (20 a cloak) | 34 (all cloaks) | 2 |
| Cloaks / Big Moose Juice picked up | 0.69 / 0.88 | 4.69 / 1.38 | 4.38 / 0.94 | 1.12 / 3.62 |
| Power pellets eaten | 2.50 | 3.88 | 3.75 | 5.31 |
| Points from pellets | 479k | 462k | 457k | 447k |
| Points in Scavenger windows | 152k | 90k | 51k | 66k |
| Points from power pellets / in Moose windows | 6k / 2k | 12k / 3k | 10k / 2k | 12k / 8k |
| Points lost to captures | 0 | −8k | −2k | −16k |

| Per game, minus sisterbottina [95 % paired t] | Pellets | Scavenger windows | Captures | Power pellets | Moose windows | Total |
|---|---|---|---|---|---|---|
| beam | +32k [+25k, +39k] | **+86k** [+15k, +156k] | +16k [+6k, +25k] | −5k [−8k, −2k] | −6k [−8k, −4k] | **+122k** [+57k, +188k] |
| macro MCTS | +14k [+6k, +22k] | +24k [−23k, +71k] | +8k [−7k, +23k] | +1k [−3k, +5k] | −5k [−7k, −3k] | +42k [−4k, +87k] |
| UCT | +10k [+4k, +15k] | −15k [−77k, +47k] | +14k [+4k, +24k] | −1k [−5k, +3k] | −6k [−7k, −4k] | +2k [−58k, +62k] |

- **Beam gets the Scavengers.** It was the only nearest animal at 22 spawns, more than any other bot, and took all 22. It also took 4 of the 7 tied spawns and 5 where another animal was nearer. Getting close before a spawn is what its spawn-rule term aims for (see [beam](#e-beam)). Scavenger windows make up 86k of its 122k margin over sisterbottina. Plain pellets add 32k, and never being captured adds 16k.
- **Macro makes the most of each Scavenger but gets half as many.** It holds one for 36 ticks until it reaches a dense box (327 pellets per use). Macro and UCT picked up 4.4-4.7 Chameleon Cloaks per game, against 0.7 for beam. They were holding a cloak at 20 and 34 of the 77 Scavenger spawns, and a holder cannot pick up another power-up (see [quirks](#e-quirks)). For macro this turned out to matter little: see the [correction](#e-graft).
- **UCT** uses a Scavenger about 5 ticks after picking it up, in sparser boxes (265 pellets). It is ahead of sisterbottina on pellets (+10k) and captures (+14k), and behind on Scavengers (−15k).
- **Captures are rare for the search bots:** 0, 3 and 1 in 16 games for beam, macro and UCT, against 9 for sisterbottina.

**Against the 1-vs-3 batches on the same maps.** sisterbottina scored about as much against three different search bots as against one search bot plus two copies of itself. It finished above beam about as rarely as before, but above macro far more often. Both search bots scored less than they did against three sisterbottinas; for macro the drop is significant. Its Scavenger share fell from 39 % to 22 %.

| Seeds 9100-9115 | Four-way | 1-vs-3 with beam | 1-vs-3 with macro |
|---|---|---|---|
| sisterbottina's score (1-vs-3: mean of its three seats) | 517k [476k, 559k] | 498k [475k, 522k] | 505k [488k, 522k] |
| sisterbottina, four-way minus 1-vs-3, per seed | — | +19k [−21k, +59k] | +12k [−33k, +58k] |
| sisterbottina finished above beam (seat-games; Wilson) | 2 of 16 [0.03, 0.36] | 3 of 48 [0.02, 0.17] | — |
| sisterbottina finished above macro | 7 of 16 [0.23, 0.67] | — | 3 of 48 [0.02, 0.17] |
| sisterbottina's Scavengers per game (per seat) / late commands | 1.06 / 0.33 % | 0.83 / 1.12 % | 1.12 / 1.08 % |
| Beam: score, wins, Scavengers per game (share) | 639k, 13, 1.94 (40 %) | 686k, 14, 2.69 (50 %) | — |
| Macro: score, wins, Scavengers per game (share) | 559k, 1, 1.06 (22 %) | — | 641k, 13, 2.25 (39 %) |

| Paired per seed | beam | macro MCTS |
|---|---|---|
| Score, four-way minus 1-vs-3 | −47k [−122k, +28k] | **−83k** [−156k, −10k] |
| Margin over sisterbottina, four-way (the one sisterbottina in the game) | +122k [+57k, +188k] | +42k [−4k, +87k] |
| Margin over sisterbottina, 1-vs-3 (mean of the three) | +188k [+108k, +268k] | +136k [+85k, +188k] |

Beam minus macro is **+81k [+23k, +139k]** in the same four-way games (beam above in 14 of 16), against +52k [−41k, +144k] across the two 1-vs-3 batches. The same seed gives the same map but not the same power-ups. Pellet respawns draw from the same random stream as power-up spawns, so the spawn sequences differed from the first power-up on in every seed checked (4 of 16). Only the four-way puts the bots in front of the same power-ups.

**Seats.** The rotation balanced the seats: each bot sat in each seat 4 times. Mean placement by seat, all bots pooled, was 2.31, 2.81, 2.44 and 2.44; mean score was 572k, 552k, 557k and 553k. In an additive model (value ~ bot + seat), seat explains nothing measurable (placement F(3, 57) = 0.92, p = 0.44; score F = 0.22, p = 0.88). All 16 generated maps are mirror-symmetric in both axes, spawns included, so the four corners are geometrically equivalent.

**UCT's late commands.** UCT thinks for 140 ms on average, its whole 150 ms budget, so its commands reached the hub 148 ms after the state, close to the 200 ms tick. 148 of its 10,194 commands (1.45 %) were queued behind another, 26 of them in the first 20 ticks (the engine's slow start). In 7 games it was late on more than 1.5 % of its commands (at most 4.38 %), above the level at which a bot counts as possibly handicapped. No effect shows. UCT scored 521k in those 7 games and 517k in the other 9 (Spearman ρ between late share and score −0.04). In the 9 games where every bot was at most 1.5 % late, the order is unchanged: mean placement beam 1.22, macro 2.67, UCT 2.78, sisterbottina 3.33.

**Simulator.** The simulator's four-way (tournament run T2: [UCT, macro, beam, sister-rs], 12 seeds × 4 rotations) has not run. At 16:42 the scheduler was still on T1 (113 of 192 games), and T2 was not queued.

**Why it matters:** this is the comparison the user asked for, with the designs playing each other on the real engine. It separates beam from macro, which the 1-vs-3 batches could not: in the same games beam is ahead by 81k per game. Beam's lead comes mainly from Scavengers, and it is the nearest animal when one appears more often than any other bot. That fits PLAN.md's reading that game knowledge in the search matters more than the search algorithm, but it does not isolate the spawn model; the pending test of MCTS with beam's evaluation would. The margins over sisterbottina also depend on the field. Against three sisterbottinas, macro won 13 of 16. With beam taking the Scavengers it won 1, and its margin over sisterbottina (+42k [−4k, +87k]) is no longer significant. The MCTS answer still rests on the [1-vs-3 result](#e-real-macro); in this league, macro and UCT are ahead of sisterbottina only on point estimates. Telling macro, UCT and sisterbottina apart at the observed differences would take about 33 games (macro against sisterbottina) and 44 (macro against UCT) for 80 % power.

**Caveats:**
- 16 games, 2 at a time. Load median 18.9 (12.0-34.8, 1-minute average, 55 samples), with the tournament's simulator games and AlphaZero self-play running alongside. The engine reported 0-3 duty-cycle overruns per game (23 in all; longest tick 593 ms).
- The rotation keeps the cyclic order fixed. sisterbottina and macro started in neighbouring corners in every game, and so did beam and UCT. The other pairs were neighbours in 8 games and diagonal in 8. The simulator's T2 balances all six cyclic orders.
- UCT was late on more than 1.5 % of its commands in 7 games (above). sisterbottina was late less often than in the 1-vs-3 batches (0.33 % against 1.1 %), possibly because each game ran one native process instead of three.
- The search bots' opponent models were built for sisterbottina-like opponents. Beam rolls opponents forward with a sisterbottina-like policy, and macro assumes they chase power-ups the way sisterbottina does. Here two of each search bot's three opponents are other search bots.
- The 1-vs-3 comparisons are paired by map only, because the power-up streams differ (above).
- Score decomposition: a Scavenger or Moose window is the 5 ticks from the activation tick, including the animal's own pellets in those ticks. A capture costs 10 % of the score before it, and "pellets" is everything else. Points per Scavenger use follow `rust/crates/zsbot_tournament/scripts/scavenger.py`. The intervals over uses treat uses as independent.
- t-intervals on placements can pass the bounds (beam's lower bound is 0.94).

**Data:** `runs/engine/fourway-sister-beam-macro-uct/` (`results.jsonl`, per-game `engine.log`, the engine's full logs `game_NNN/logs/gameLogs.log.gz`, player directories), `runs/engine/fourway-sister-beam-macro-uct.log`, `.load`. The 1-vs-3 batches: `runs/engine/beam-v7-vs-3sister/`, `runs/engine/macro-final-vs-3sister/`. Binaries: `runs/bots/beam/bin/zs-beam-bot-v7`, `runs/bots/macro/bin/zs-macro-bot-final`, `runs/bots/uct/bin/zs-uct-bot-final`. Computed by the league-analysis agent from `results.jsonl` and the engine logs (scripts not in the repository).

<a id="e-az-fix"></a>
### 2026-12-22 — The AlphaZero reviews found 12 defects; all fixed, and the smoke net is still far behind sisterbottina

Two adversarial reviews of the AlphaZero pipeline (learning correctness; search and systems)
confirmed 12 defects. All are fixed, the reviewers' tests stay as regression tests, and the smoke
campaign (simulator, CPU, tiny net, 3 generations of 8 self-play games) was run again from scratch
(fixes and rerun 2026-12-21, final checks 2026-12-22).

| Defect (simulator) | Before | After |
|---|---|---|
| Self-play policy targets were mostly prior + root noise | 10.2 % of the generation-1 target mass on moves the net gives < 5 %; policy entropy of gen000/1/2 0.11 → 0.33 → 0.45 nats | 0.10 % (KataGo policy-target pruning); 0.101 → 0.107 → 0.110 nats |
| The gate promoted on the point estimate, same seeds every generation | an equally strong net promoted 41-46 % of the time | 5 % (one-sided 95 % bound, fresh seeds) |
| Greedy imitation dominated early training | 74 % / 45 % of the policy loss in generations 1 / 2 | 27.7 % / 14.1 % (teacher share capped at 25 %, halving each generation) |
| `sims=N` was only a cap under the 140 ms clock | 39 of 39 moves at 64 requested ran fewer | exactly N; repeated gate runs give identical games for the same model paths (bots are seeded from the spec string, path included) |
| A late reply started a reversal loop at low simulation counts | seed 4243, 600 ticks, `sims=8`: 211 backlog ticks, 248 reversals, 67,595 points | 0, 33, 111,586 (punctual: 18 reversals, 124,808 points). Over 10 other seeds: 0 backlog ticks, reversals per game 19.4 late vs 17.0 punctual at 8 simulations, 11.3 vs 19.8 at 32 |
| Robustness: malformed model files panicked, one bad load broke every later bot in the process, a stdio bot with a missing model said `ready` and answered `null`, `opp=greedy` evaluated all 4 animals, `depth=0` recorded nothing, a corrupt shard stopped training without naming the file | | all fixed, each with a test |

| Smoke rerun (simulator) | Result |
|---|---|
| gates, 8 games at 16 simulations each (utility difference, 95 % CI) | gen001 +0.00 [−0.84, +0.84], gen002 +0.25 [−0.26, +0.76], gen003 +0.08 [−0.61, +0.78]: none promoted, best stays gen000 (the old rule would have promoted gen002) |
| search depth at the play budget (150 ms; median per-move mean / max depth) | gen000 11.5-15.0 / 19-25 (five runs, 182-246 simulations, varies with load), gen003 14.7 / 24 (one run); the pre-fix gen001 / gen002, with noise-flattened priors, 7.3-7.7 / 14-15 and 6.4 / 12. This replaces the 10-14 of the [previous entry](#e-az), which did not hold for the net then called best |
| 20 games vs 3 greedy, seeds 50000-50019 (utility difference, 95 % CI) | gen000 at 32 simulations +0.98 [+0.73, +1.23], placement 1.40; gen003 at 32 simulations +0.67 [+0.27, +1.07], placement 1.75; gen003 policy only +0.58 [+0.13, +1.03]; gen000 policy only +0.22 [−0.28, +0.73] |
| 20 games vs 3 ReferenceBots, same seeds | gen000 1st in 20 of 20, with 32 simulations and with the policy only |
| **20 games vs 3 Rust sisterbottinas**, same seeds, gen000 at 32 simulations | **last in 20 of 20**, mean score 293k (89 of about 40,000 moves late under load) |
| az (gen000, 150 ms) with the C# sisterbottina, greedy and ReferenceBot, seeds 60000-60003 in process + 60100-60101 over stdio | sisterbottina 1st and az 2nd in all 6. In process (load not recorded): 640k ± 114k vs 419k ± 27k, 0 late az commands. Over stdio (load about 20): 558k / 663k vs 343k / 426k; az 5 late commands, no backlog; sisterbottina itself 6 % late |

Two review findings left unverified were measured as well. **Mirror augmentation** (the zookeeper's
A* tie-breaks are not mirror-symmetric): training the same net with and without mirrors (2 seeds),
mirrors improve the held-out policy CE of self-play samples (0.127 → 0.107 and 0.151 → 0.129) and
their value CE, so the asymmetry does not show; they hurt imitation of the greedy teacher (0.051 →
0.096, 0.027 → 0.089), whose tie-breaks follow a fixed direction order. **Gate games and load:**
with fixed work, every gate move ran exactly its 64 simulations and reruns were identical.

**Why it matters:** the defects would have hurt a real campaign: the policy drifted towards uniform
every generation (which also cut the search depth to about half), and the gate promoted about half of all
non-improving nets. The pipeline is ready for the training campaign, and the campaign is
needed: the smoke net imitates a greedy bot and says nothing yet about what AlphaZero can reach. The recommended
configuration is the campaign's default preset: tiny net, the Rust sisterbottina as teacher, 200
self-play games per generation at 64/16 simulations, a 48-game gate and a 20-game evaluation against
three Rust sisterbottinas. Projected 1.3-2 h per generation on the loaded development CPU (26-40 h for 20).

**Caveats:** smoke scale only. 8-game gates cannot resolve anything smaller than about 0.6 utility,
and three generations of 8 games did not make a stronger net (gen003 is not better than gen000
against greedy). With 8 games per generation the value head overfits
(held-out value CE 1.55 in gen002, worse than the uniform 1.39). Measurements are mostly single
runs at load 13-25 on a shared machine. The previous
entry's `runs/az/smoke/` is now `runs/az/smoke-v1/` (its evaluations in `runs/az/evals/` name the
old paths).

**Data:** `runs/az/smoke/` (rerun: `metrics.jsonl`, `campaign.log`, `gates/`), `runs/az/smoke-v1/`
(pre-fix run), `runs/az/evals-fix/` (evaluations, sisterbottina games), `runs/az/checks/` (a
miniature default preset, uninterrupted and killed and resumed three times). Design notes and numbers: doc comments of
`rust/crates/zsbot_az/src/lib.rs` ("Review fixes") and `src/zsa0/az/config.py`.

<a id="e-tournament"></a>
### 2026-12-22 — Simulator tournament: beam > macro MCTS > UCT, and all three beat sisterbottina

408 **simulator** games (exact engine port, 150 ms wall clock, timing model) with frozen binaries.
The opponent is the Rust sisterbottina, which load cannot slow down.

**T1: each bot against 3 Rust sisterbottinas**, 64 games each on the same seeds and seats:

| | beam | macro MCTS | UCT |
|---|---|---|---|
| Wins | 57 of 64 | 37 of 64 | 27 of 64 |
| Mean placement | 1.12 ±0.09 | 1.56 ±0.19 | 2.08 ±0.28 |
| Score minus sisterbottina | **+171k [+142k, +199k]** | **+84k [+63k, +105k]** | **+43k [+20k, +66k]** |
| Placement minus sisterbottina | −1.83 [−1.96, −1.71] | −1.25 [−1.51, −0.99] | −0.56 [−0.94, −0.19] |
| Scavengers won per game (sisterbottina 1.12) | 2.58 | 1.83 | 1.39 |
| Points per Scavenger use (sisterbottina 61.3k) | 79.4k | 83.8k | 71.8k |

On the same seeds, beam's margin is larger than macro's by 87k [+49k, +125k], and macro's is larger
than UCT's by 41k [+8k, +74k].

**T2: all four in one game**, 48 games (12 maps × 4 seat rotations):

| | beam | macro MCTS | UCT | sisterbottina (Rust) |
|---|---|---|---|---|
| Mean placement | 1.60 ±0.25 | 2.29 ±0.28 | 2.65 ±0.29 | 3.46 ±0.22 |
| Mean score | 632k ±26k | 575k ±26k | 551k ±18k | 501k ±16k |
| Wins | 29 | 12 | 6 | 1 |

- Beam finished above macro in 34 of 48 games (+57k [+26k, +89k]). Macro finished above
  sisterbottina in 39 (+73k [+46k, +101k]) and UCT did in 35 (+49k [+26k, +73k]).
- Macro against UCT is not separable here (+24k [−4k, +52k]).
- The order matches the [real-engine four-way](#e-fourway), whose 16 games could not separate macro
  and UCT from sisterbottina.

**T1x: against 3 original C# sisterbottinas**, 24 games each, 0.02 % late commands: beam +155k
[+112k, +198k], macro +78k [+38k, +119k]. Both are close to the margins against the port on the same
seeds (−7k [−82k, +68k] and −8k [−58k, +42k]), so the port was a fair opponent.

**Robustness of beam** (T3, T4; 24 games per arm): no measurable loss from tracking the hidden
state (margin +19k [−62k, +100k] against searching the true state), or from halving the budget to
75 ms (−3k [−72k, +66k]). These rule out large effects only.

**Why it matters:** with 64 games per bot, plain UCT beats sisterbottina too, which the earlier
24 games could not show. The bots rank in the order of how many Scavengers they win. At Scavenger
spawns in T1 a held item blocked macro 37.8 % of the time, UCT 32.5 % and beam 9.5 %.

**Caveats:**
- Simulator only. Per-bot T1 games were played at mean load 19-21, which costs the search bots
  thinking time but not the opponents.
- T2 has 12 distinct maps; clustering by map widens beam against macro to +57k ±41k.
- The laptop slept during one T2 game. It is kept in the tables; leaving it out changes no conclusion.
- UCT fell into a permanent command backlog in 2 of its 64 T1 games.
- The Scavenger explanation is observational.

**Data:** `runs/tournament/{T1,T2,T3,T1x,T4}/results.jsonl`. Report: `runs/reports/tournament.json`.

<a id="e-graft"></a>
### 2026-12-22 — Beam's game knowledge helps UCT, but not macro MCTS

Both MCTS bots were given a copy of beam's spawn model and a policy for the item slot. UCT also got
a queue drain for late commands. Old and new versions played the same fresh **simulator** seeds
against 3 Rust sisterbottinas, 48 games per arm, with the configurations fixed beforehand.

| New minus old, paired, 48 seeds | UCT | Macro MCTS |
|---|---|---|
| Placement | **−0.52 [−0.93, −0.11]** | −0.10 [−0.41, +0.20] |
| Score margin over sisterbottina | +33k [−9k, +75k] | +10k [−34k, +53k] |
| Mean placement, old → new | 2.33 → 1.81 | 1.54 → 1.44 |
| Wins of 48, old → new | 15 → 26 | 31 → 33 |
| Scavengers taken, old → new | 62 of 248 → 83 of 253 | 94 of 255 → 94 of 254 |
| Holding an item at Scavenger spawns, old → new | 81 → 1 | 101 → 104 |
| Late commands, old → new | 10.85 % → 0.37 % | 0 % → 0 % |

- **UCT is stronger** on placement; its score gain is not significant. The changes were tested
  together, so the shares of the queue drain and the game knowledge are unknown. The old UCT was late
  on up to 78.5 % of its commands in one game.
- **Macro is not measurably stronger.** It became the only nearest animal at more power-up spawns
  (25.4 % → 32.6 %, +7.2 points [+4.5, +10.0]), but took no more Scavengers. A gain much above 53k
  is ruled out, a small one is not. The final configuration has no slot policy: tuning showed no
  benefit from one.
- **Four-way games** (beam, the other old MCTS bot, sisterbottina) were cut short by time and settle
  nothing. UCT: 6 pairs, placement −1.17 [−3.51, +1.17]. Macro: 11 pairs, −0.27 [−1.32, +0.77].

**Correction to the [four-way entry](#e-fourway):** a held item does not usually cost macro the
Scavenger. A held cloak can be used in the same tick as the step onto the Scavenger, and macro
already did this. As the only nearest animal in that league, it took 7 of 8 Scavengers while holding
an item and 6 of 7 with a free slot. For UCT the claim stands: 3 of 7 while holding, 9 of 9 when free.

**Why it matters:** adding game knowledge and the queue drain made plain UCT better at the same
search budget. For macro, copying beam's spawn model did not close the gap, so what makes beam
stronger than macro is still open.

**Caveats:** simulator only. Macro's new version also searches more (362 against 203 expansions per
decision), so its test does not isolate the spawn model. Macro's configuration was chosen among 13
variants on 2-8 tuning games each. UCT's tuning is known only from its files, because its agent was
stopped before it reported.

**Data:** `runs/graft/uct/final/`, `runs/graft/macro/final-l1/`, `final-fw/`. Specs:
`uct:drain=1,slot=1,terr=1,scav_decay=0.98,scav_frac=0.9` and
`macro:path=30,pathwidth=40,race=1,racelook=1,racemax=25`. Binaries:
`runs/bots/{uct,macro}/bin/zs-{uct,macro}-bot-graft`.

<a id="e-fourway2"></a>
### 2026-12-22 — With the improved UCT, all three search bots finish above sisterbottina on the real engine

The [first four-way](#e-fourway) again, with only UCT changed to its [improved version](#e-graft):
**real engine**, 16 games, seeds 9100-9115, seats rotated.

| | beam | improved UCT | macro MCTS | sisterbottina |
|---|---|---|---|---|
| Mean placement | **1.62** [1.24, 2.01] | 2.38 [1.70, 3.05] | 2.38 [1.95, 2.80] | 3.62 [3.30, 3.95] |
| Mean score | 636k | 570k | 560k | 471k |
| Placings 1st / 2nd / 3rd / 4th | 8 / 6 / 2 / 0 | 6 / 2 / 4 / 4 | 2 / 7 / 6 / 1 | 0 / 1 / 4 / 11 |
| Score minus sisterbottina | **+166k [+118k, +213k]** | **+99k [+45k, +154k]** | **+89k [+38k, +141k]** | — |
| Finished above sisterbottina | 16 of 16 | 11 of 16 | 15 of 16 | — |
| Captured per game | 0.12 | 0 | 0 | 0.69 |

- **All three beat sisterbottina on score.** In the first four-way only beam did.
- **Beam's lead over the MCTS bots is not significant here:** +66k [−5k, +138k] over UCT and +76k
  [−4k, +156k] over macro. UCT and macro are level (UCT +10k [−70k, +90k]).
- **Improved against old UCT,** paired by map across the two leagues: margin over sisterbottina
  +98k [+7k, +188k], placement −0.56 [−1.41, +0.28]. That is suggestive only: power-ups differ between
  games on the same map. The 48-pair simulator test is the better evidence.
- No bot had more than 0.05 % of its commands queued behind another, so load handicapped nobody.

**Caveats:** 16 games. Load median 6.7 (3.4-11.9), quieter than the first league (18.9). UCT
finished last in 4 games, so its placement interval is wide.

**Data:** `runs/engine/fourway-uct-graft/` (replays and pages in `html/`).

<a id="e-az-points"></a>
### 2026-12-22 — The AlphaZero search plays much better when it counts points, not only the final place

The first AlphaZero search valued a position only by the expected final place. One move in 2,000 hardly
changes that. The search now values a line of play as the points it really scores in the simulator
(discounted by 0.985 per tick), plus the network's estimate of the discounted points still to come, plus
the expected-placement utility: `points * (points / 20,000) + place * utility`. The network also got 39
new inputs about where and when the next power-up can appear, who is nearest and how good a Scavenger is
in each direction, and a fourth auxiliary output for the points still to come.

**Simulator**, four settings of the same network in the same games, 48 simulations per move, fixed timing,
12 games per comparison. The network imitated beam search and had not played itself yet.

| Compared | Score difference | Placement difference |
|---|---|---|
| Points and place, against place only | **+93k [+11k, +175k]** | **−1.08 [−1.96, −0.21]** |
| `points=10` against 5 | +66k [+25k, +107k] | −1.42 [−2.25, −0.58] |
| `points=10` against 20 | +36k [−1k, +74k] | −0.92 [−1.75, −0.08] |
| `points=10` against 40 | +56k [0k, +112k] | −1.33 [−2.58, −0.08] |
| Prior temperature 1 against 1.5 | +14k [−44k, +71k] | −0.50 [−1.53, +0.53] |
| Prior temperature 1 against 2.5 | +62k [+10k, +113k] | −1.50 [−2.38, −0.62] |

- `points=10, place=1` and temperature 1 were kept for self-play and for play.
- **A review found a trap in this version of the search:** when the network was almost certain of a move
  and that move turned out bad, all visits stayed on it. The fallback value for untried moves is now
  anchored to the network's own estimate of the position (`fpuv=1`). It is kept because it is right, not
  because it was shown to be stronger: over 24 games on the same maps the change was within noise.

**Caveats:** 12 games per comparison, and several settings compared at once, so only the first row and the
large differences are safe. The new inputs were never tested separately from the new search.

**Data:** `runs/arena/az-tune/{t1,t2,t4,fpuv1,fpuv1000}`. The networks are in `runs/az/bc1/`.

<a id="e-gpu"></a>
### 2026-12-23 — The laptop's GPU trains the network 6.5 times faster and plays self-play games 1.6 times faster

**GPU:** NVIDIA GeForce GTX 1660 Ti Mobile. Architecture: Turing (chip TU116), 1,536 CUDA cores, no Tensor
or RT cores, no native bf16, 6 GB. **CPU:** Intel i7-9750H, 6 cores and 12 threads. All in fp32, on an
otherwise idle machine, after training had stopped.

| With the campaign's network (48,029 weights) | CPU | GPU | Speedup |
|---|---|---|---|
| Training at batch 1024, steps per second | 13.2 (6 threads) | 85.5 | **6.5×** |
| Training at batch 512, steps per second | 24.4 (6 threads) | 126 | 5.2× |
| Self-play, whole games per hour | 1,157 (12 threads) | 1,886 (176 game threads) | **1.6×** |
| Network evaluations per second | 126k (12 threads) | 373k (batch 4096) | 3.0× |

- Larger networks gain more: 9.9× (small) and 12× (medium) in training at batch 1024.
- Self-play gains little because the CPU still runs the game and the search. The GPU was 33 % busy.
- fp16 was 1.7 to 3.2 times slower than fp32 in training on this GPU, so fp32 is now the default on GPUs
  without native bf16.

**Caveats:** one laptop. Micro-benchmarks of 3-4 seconds per setting. The self-play comparison used 36
games on the CPU and 176 on the GPU, both with their full length.

**Data:** `runs/az/night/bench/`. Table for all three networks: [docs/GPU.md](docs/GPU.md#measured-on-a-gtx-1660-ti).

<a id="e-az-campaign"></a>
### 2026-12-23 — Self-play makes the AlphaZero network 95k points per game stronger in three hours

The first training campaign on the laptop's GPU (`beam1`, 22:33 to 01:37). Generation 0 imitated 134
games of beam search against itself. Then 17 generations of self-play followed: 3,488 games, 7.0 million
ticks and 7.2 million training positions, in 2.5 hours of self-play and 11 minutes of training. Every
network was promoted without a gate.

**The learning curve, simulator:** each network alone, without search, always playing its preferred move,
against three Rust sisterbottinas on the same 200 maps (seeds 60000-60199, fixed timing). Generations 5, 7, 9,
11, 13 and 15 were not measured. Without search
the games are cheap, and the result shows what the network itself has learned.

| Generation | Points ahead of sisterbottina | Average place | Wins of 200 | Caught per game | Power-ups used | Better than generation 0 by |
|---|---|---|---|---|---|---|
| 0 | −15k [−28k, −2k] | 2.72 | 52 | 1.84 | 2.6 | — |
| 1 | −5k [−16k, +5k] | 2.52 | 50 | 1.31 | 2.9 | +9k [−7k, +26k] |
| 2 | −4k [−15k, +6k] | 2.49 | 47 | 0.99 | 2.9 | +10k [−6k, +26k] |
| 3 | +18k [+7k, +29k] | 2.19 | 63 | 0.78 | 3.6 | +33k [+17k, +49k] |
| 4 | +32k [+19k, +44k] | 2.15 | 72 | 0.68 | 4.2 | +47k [+28k, +65k] |
| 6 | +34k [+21k, +48k] | 2.06 | 87 | 1.38 | 4.4 | +49k [+30k, +68k] |
| 8 | +51k [+38k, +63k] | 1.94 | 87 | 0.69 | 4.6 | +66k [+46k, +85k] |
| 10 | +62k [+49k, +76k] | 1.94 | 91 | 0.55 | 4.9 | +77k [+58k, +97k] |
| 12 | +69k [+54k, +85k] | 1.90 | 101 | 0.80 | 5.2 | +84k [+63k, +106k] |
| 14 | +67k [+53k, +82k] | 1.85 | 102 | 0.66 | 5.0 | +82k [+63k, +101k] |
| 16 | +67k [+53k, +81k] | 1.82 | 98 | 0.67 | 5.0 | +81k [+62k, +101k] |
| 17 | +80k [+65k, +96k] | 1.75 | 115 | 0.66 | 5.2 | +95k [+75k, +115k] |

- **The gain comes from self-play:** nothing else changed between generations 5 and 17, and the
  imitation data was out of the training window from generation 3 on.
- The network learned to use twice as many power-ups and to be caught about a third as often.
- Generation 17 beat generation 8 by +30k [+9k, +51k], so it was still improving late in the run. Generations
  12, 14 and 16 looked level, though, and 17 is within noise of them.

**Checks and choices along the way, simulator:**

| Question | Test | Answer |
|---|---|---|
| Is the network too small? | A network of twice the size, trained from scratch on the same games | No: nearly the same held-out errors (policy 0.255 against 0.258) |
| Would more exploration in the search help? | `cpuct` 1.5, 4, 10 and 25 in the same 24 games, final network, 300 simulations | No: 608k, 598k, 572k, 578k; `cpuct=1.5` was kept, though the differences are within noise |

**Fixed during the run:** the split between training and held-out games was drawn again for every
generation, so held-out games could have been trained on before, and the held-out R² of the points
estimate was computed wrongly. Held-out numbers in `metrics.jsonl` are only right from generation 3 on.
The strength numbers above don't depend on them.

**Caveats:** one campaign with one random seed, on settings chosen in small tests. Settings changed
along the way: the search fix described [above](#e-az-points) from generation 3 on, and 176 instead of
300 self-play games per generation from generation 5 on.

**Data:** `runs/az/beam1/` (networks, metrics, configurations), `runs/arena/az-policy/`,
`runs/arena/az-final/tune/`, `runs/az/size/`. The final network is `runs/az/night/final.safetensors`,
and in the repository `models/alphazero-gen17.safetensors`.

<a id="e-az-sim"></a>
### 2026-12-23 — The trained AlphaZero bot beats three sisterbottinas in the simulator

The final network (generation 17) with search, against three Rust sisterbottinas. **Simulator**, 64 maps
not used before (seeds 95000-95063), seats rotated, fixed timing. The same maps were played with two
amounts of search.

| Search per move | Points ahead of sisterbottina | Placement difference | Average place | Wins of 64 | Ahead of the sisterbottina mean |
|---|---|---|---|---|---|
| 300 simulations | **+141k [+115k, +167k]** | **−1.50 [−1.71, −1.29]** | 1.38 | 45 | 58 |
| 64 simulations | **+125k [+96k, +153k]** | **−1.46 [−1.69, −1.22]** | 1.41 | 45 | 57 |

- **Five times more search adds little:** +16k ± 38k on the same maps, not significant.
- **Search still matters:** without any, the same network was +80k ahead (on
  [other maps](#e-az-campaign)).
- **Next to the other bots:** in the [tournament](#e-tournament) of the same form, beam was +171k [+142k,
  +199k], macro MCTS +84k [+63k, +105k] and the original UCT +43k [+20k, +66k]. That was on other maps, so
  it is a rough comparison only.

**Caveats:** a fixed number of simulations, not the 150 ms limit. On the laptop 150 ms gives about 650
simulations (median of 798 moves in two simulator games, average depth 14).

**Data:** `runs/arena/az-final/{vs-sister,vs-sister-64}/`.

<a id="e-real-az"></a>
### 2026-12-23 — AlphaZero beats three native sisterbottinas on the real engine

The final AlphaZero bot (generation 17, 150 ms per move, CPU only in play) on the unmodified engine,
against three native sisterbottinas. **Real engine**, 16 games, seeds 9100-9115 (the maps beam and macro
MCTS had), seats rotated, two games at a time on an otherwise idle laptop.

| | AlphaZero | sisterbottina (mean of three) |
|---|---|---|
| Wins | **13 of 16** | 3 |
| Mean placement | **1.31** | 2.90 |
| Mean score | **656k** | 525k |
| Captured per game | 0.06 | 0.27 |
| Power-ups used per game | 6.4 | 4.8 |
| Late commands | 0.00 % | 0.05 % |

- **Paired per game:** score **+131k [+76k, +187k]**, placement **−1.58 [−2.08, −1.08]**. It finished ahead
  of the sisterbottinas' mean in 15 of 16 games.
- **The simulator predicted it:** +141k [+115k, +167k] ([entry](#e-az-sim)).
- **Beam (+188k [+108k, +268k]) and macro MCTS (+136k [+85k, +188k])** had the same maps. The intervals
  overlap widely, so this test does not rank the three.
- **Moves that missed their tick:** 30 of AlphaZero's 7,799 (0.4 %), all but two in the first 20 ticks, by the
  shim's own check of every move. The late commands in the table are only those queued behind another one.

**Caveats:** 16 games. Beam's and macro's games ran on another laptop.

**Data:** `runs/engine/az-vs-3sister/`, load in `runs/az/night/load.log`.

<a id="e-real-uct"></a>
### 2026-12-23 — The improved UCT is ahead of three native sisterbottinas on the real engine, but not significantly

The test beam, macro MCTS and AlphaZero have had, now for the [improved UCT](#e-graft): **real engine**, 16
games against three native sisterbottinas, seeds 9100-9115, seats rotated, on the same laptop as
[AlphaZero's games](#e-real-az).

| | Improved UCT | sisterbottina (mean of three) |
|---|---|---|
| Wins | 7 of 16 | 9 |
| Mean placement | 2.12 | 2.62 |
| Mean score | 580k | 520k |
| Captured per game | 0.06 | 0.35 |
| Power-ups used per game | 7.7 | 4.3 |
| Late commands | 0.00 % | 0.11 % |

- **Paired per game:** score +60k [−5k, +126k], placement −0.50 [−1.36, +0.36]. It finished ahead of the
  sisterbottinas' mean in 10 of 16 games and last in 3. Ahead on average, but this batch does not show
  that it beats sisterbottina.
- **With the second four-way** (+99k [+45k, +154k], [entry](#e-fourway2)) the evidence points to a real but
  smaller lead than the other bots have. The [third four-way](#e-fourway3), played right after, supports that
  it is real (+97k [+44k, +150k]).
- **AlphaZero minus UCT** on the same maps: +71k [−6k, +149k] in margin over sisterbottina, placement
  −0.81 [−1.64, +0.02]. Suggestive, not significant.

**Caveats:** 16 games, and UCT's results spread widely (430k to 850k).

**Data:** `runs/engine/uct-graft-vs-3sister/`.

<a id="e-fourway3"></a>
### 2026-12-23 — In a four-way league with AlphaZero, all three search bots beat sisterbottina and none stands out

The four-way form again, with AlphaZero in macro MCTS's seat: **real engine**, 16 games, seeds 9100-9115, seats
rotated, native sisterbottina, beam, the [improved UCT](#e-graft) and the final AlphaZero.

| | improved UCT | beam | AlphaZero | sisterbottina |
|---|---|---|---|---|
| Mean placement | **2.06** [1.43, 2.69] | **2.19** [1.66, 2.71] | **2.19** [1.70, 2.67] | 3.56 [3.17, 3.95] |
| Mean score | 591k | 581k | 551k | 494k |
| Placings 1st / 2nd / 3rd / 4th | 7 / 4 / 2 / 3 | 5 / 4 / 6 / 1 | 4 / 6 / 5 / 1 | 0 / 2 / 3 / 11 |
| Score minus sisterbottina | **+97k [+44k, +150k]** | **+86k [+38k, +135k]** | **+56k [+33k, +80k]** | — |
| Finished above sisterbottina | 12 of 16 | 14 of 16 | 15 of 16 | — |
| Captured per game | 0.06 | 0.25 | 0.38 | 0.50 |
| Scavengers used per game (share) | 2.00 (43 %) | 1.31 (28 %) | 0.75 (16 %) | 0.56 (12 %) |
| Points from Scavengers | 148k | 107k | 50k | 35k |
| Points from everything else | 443k | 474k | **501k** | 459k |

- **All three beat sisterbottina** on score and placement. sisterbottina won no game and was last in 11.
- **The three search bots cannot be separated:** beam minus UCT −11k [−66k, +45k], beam minus AlphaZero +30k
  [−20k, +81k], UCT minus AlphaZero +41k [−9k, +91k].
- **AlphaZero loses the race for Scavengers and wins the rest.** It used 1.25 fewer per game than UCT [0.44,
  2.06]. In all other points it was ahead of beam by +27k [+12k, +43k], of UCT by +58k [+45k, +70k] and of
  sisterbottina by +42k [+27k, +57k]. Against three sisterbottinas, who race less well, it used 2.25 per game,
  40 % of all.
- **Beam was weaker here than in the [first](#e-fourway) (13 wins) and [second](#e-fourway2) (8 wins) leagues.**
  The field was stronger, this league ran on another laptop, and 16 games leave wide intervals.

**Caveats:** 16 games. The split into Scavenger and other points is descriptive: a bot that goes for a
Scavenger gives up pellets elsewhere. Load median 6.3 on 12 logical CPUs. No bot had more than 0.01 % late commands.

**Data:** `runs/engine/fourway-az/` (replays and pages in `html/`), counts from `scripts/scavengers.py`.

<a id="e-az-cpu"></a>
### 2026-12-23 — AlphaZero's thinking fits the 200 ms turn on one CPU core, and a tenth of it is enough

The network only used the GPU for training. In play it runs on one CPU thread, in hand-written AVX2 Rust. These are
the times on an otherwise idle laptop (i7-9750H), from the bot's own clock in simulator games against three
Rust sisterbottinas, 428 moves per row (214 for the last):

| Tries per move | Median time per move | 99th percentile | Points ahead of sisterbottina | Wins | Mean placement |
|---|---|---|---|---|---|
| 0 (the network's favourite move) | 0.4 ms | 0.7 ms | +77k [+51k, +103k] | 40 of 64 | 1.72 |
| 16 | 3.9 ms | 6.9 ms | +102k [+78k, +127k] | 44 of 64 | 1.52 |
| 64 | 13.3 ms | 16.3 ms | +125k [+96k, +153k] | 45 of 64 | 1.41 |
| 300 | 60.6 ms | 66.5 ms | +141k [+115k, +167k] | 45 of 64 | 1.38 |
| 150 ms limit, 10 ms safety (about 670 tries) | 139.9 ms | 140.0 ms | not run on these maps | | |

The strength columns are from separate batches: the same 64 simulator maps for every row (seeds 95000-95063, fixed
timing). Paired per map, 300 tries are worth +64k [+31k, +98k] over none, and +16k [−19k, +52k] over 64.

- **One try costs about 0.2 ms.** Of that, 0.12 ms is one look by the network at all four animals. The rest is
  playing the game forward and preparing the network's input.
- **A slower computer means fewer tries, not late moves.** At a tenth of this speed, about 64 tries remain.
- **The GPU would be slower in play:** one look at four animals takes 0.56 ms there. It beats one CPU thread only
  with dozens of positions at once.
- **Bigger networks cost tries.** From their speed alone, the `small` one (100k weights, 8 times the calculations)
  would manage roughly 170 tries per move and `medium` (208k weights, 44 times) roughly 35.

**Fresh dice for every try** (`reroll=1`): all tries of a move share one random stream, so near a power-up spawn
the search can plan for a power-up that exists only in its imagination. Giving every try its own stream made no
clear difference at 64 tries: +14k [−26k, +54k] per game, paired on the same 64 maps, 43 wins against 45. It
stays off.

**Caveats:** one machine; the competition's hardware is unknown. With all cores busy a try takes about three times
as long.

**Data:** `runs/az/compute/` (`scripts/move_times.py`), `runs/arena/az-final/vs-sister{-policy1,-sims16,-64,}` and
`vs-sister-64-reroll`.

<a id="e-az-looks"></a>
### 2026-12-23 — The AlphaZero network picks moves by the food around it and forecasts its place from the scoreboard

The final network on 30,000 positions from 176 self-play games it was never trained on. One kind of input at a time
was replaced by that of another random position:

| Scrambled | Favourite move changes | Most likely place changes | Points forecast shifts by |
|---|---|---|---|
| Food nearby | **35 %** | 13 % | 604 |
| Other animals | 13 % | 12 % | 361 |
| Zookeepers | 9 % | 21 % | 558 |
| Walls and distances | 8 % | 9 % | 335 |
| Its direction | 8 % | 3 % | 186 |
| Power-ups, now and next | 7 % | 15 % | **1,661** |
| Scores and rank | 1 % | **72 %** | 462 |
| The clock | 1 % | 19 % | 1,350 |
| The item it holds | 1 % | 3 % | 1,222 |

- **Its own prices,** from changing one input: holding a Scavenger +57k discounted points, a full streak +460, a
  cloak or moose juice about +200. The hand-written bots use 45k for a Scavenger (macro MCTS) and 360-400 for the
  streak.
- **Its win chance is honest in self-play:** forecasts of 3, 15, 26, 45, 65, 85 and 97 % came true in 3, 14, 25, 48, 63, 83 and
  97 % of positions.
- **Its place forecast is no better than the current ranking** at any stage: 25 % right in the first 200 ticks (27 %
  for the ranking), 54 % at half-time (54 %), 91 % in the last 200 (90 %).
- **The search keeps the network's first choice in 96 % of moves.**
- **It gets caught on purpose.** The search had planned all three captures in ten recorded games. Twice it was sent
  home closer to a Scavenger. The third time it came no closer and lost 19,777 points. In game 0 (seed 97200, tick 276) that cost 6,773 points and the Scavenger brought back about 75,000. The
  network alone wanted to flee (82 %), and the search overruled it. Beam plans the same capture, UCT a moment later,
  and macro MCTS finds it but its safety check forbids it.

**Caveats:** descriptive, one network. Scrambled inputs make positions that can't occur, so the shares show what the
network leans on, not what would happen in a game. The moments are chosen examples.

**Data:** `runs/az/night/bench/sp-gpu/`, `runs/arena/az-final/explain/` (seeds 97200-97209); numbers in
`scripts/figures/think.json`, made by `scripts/figures/think.py --refresh`. Page:
[docs/how-the-bots-think.html](docs/how-the-bots-think.html).

<a id="e-az-maps"></a>
### 2026-12-23 — AlphaZero still beats sisterbottina on map styles it never trained on

Every training game used the competition's generator settings (51×51, 6 wrap-around exits, openness 0.5). Here the final
network played six other settings of the same generator, 64 maps each, against three Rust sisterbottinas.
**Simulator**, fixed timing, seeds 95000-95063, seats rotated. Points ahead of the sisterbottinas' mean, 95 % t-intervals:

| Map style (`generate:` setting) | Network alone | 16 tries per move | Wins of 64, 16 tries | Mean placement, 16 tries | Caught per game, alone → 16 tries |
|---|---|---|---|---|---|
| Competition (`51\|6\|0.0\|0.5`) | +77k [+51k, +103k] | +102k [+78k, +127k] | 44 | 1.52 | 0.70 → 0.25 |
| Small (`31\|6\|0.0\|0.5`) | +80k [+65k, +95k] | +137k [+116k, +157k] | 58 | 1.11 | 1.97 → 0.70 |
| Large (`71\|6\|0.0\|0.5`) | +61k [+33k, +89k] | +110k [+83k, +136k] | 43 | 1.48 | 0.30 → 0.17 |
| Few junctions (`51\|6\|0.0\|0.0`) | +30k [+5k, +55k] | +80k [+56k, +105k] | 39 | 1.70 | 2.33 → 1.11 |
| Many junctions (`51\|6\|0.0\|1.0`) | +76k [+48k, +105k] | +93k [+63k, +122k] | 35 | 1.69 | 0.38 → 0.06 |
| Straighter corridors (`51\|6\|0.9\|0.5`) | +73k [+46k, +99k] | +111k [+84k, +138k] | 42 | 1.59 | 0.50 → 0.08 |
| No wrap-around exits (`51\|0\|0.0\|0.5`) | +57k [+30k, +84k] | +103k [+77k, +129k] | 43 | 1.53 | 0.81 → 0.33 |

- **It leads on every style,** with and without search.
- **Few junctions is the network's weak spot:** 47k ± 36k less than on competition maps. With 16 tries the gap is
  22k ± 35k, no longer clear.
- **Search clearly helps on five of the six new styles.** Paired per map, 16 tries add +57k ± 28k on small maps,
  +50k ± 32k with few junctions, +49k ± 36k on large maps, +46k ± 38k without exits and +38k ± 36k with straighter
  corridors. With many junctions (+16k ± 44k) and on competition maps (+26k ± 34k) the gain is not clear.
- **The simulator is exact here too:** 48 lockstep games against the C# engine (8 per new style, 96,000 ticks), 0
  mismatches.

**Why it matters:** the network sees an 11×11 crop and distances, not the whole map, and the search plays the real
rules, so little is tied to one map.

**Caveats:** simulator only, and one opponent, which also filled one seat in ten in training. 16 tries is far below the
150 ms bot's 650. All maps come from the same generator, so all are mirror-symmetric. Hand-drawn maps, other rules,
UCT, macro MCTS and beam were not tested on these styles.

**Data:** `runs/arena/az-maps/` (`summarize.py` prints the tables, `lockstep/` has the engine comparison);
competition style: `runs/arena/az-final/vs-sister-{policy1,sims16}`.

<!--
How to add an entry: append it here, above "## Pending" (newest last), then update the headline table.

<a id="e-short-name"></a>
### YYYY-MM-DD — The finding as one short sentence

One paragraph: what was run and what came out. Say simulator or real engine.

| Table of numbers | with 95 % CIs and paired differences where they exist |

**Why it matters:** 1-2 sentences.

**Caveats:** only real ones (lineup, games, seeds, budget, timing mode, load, opponents' late rate).

**Data:** runs/... paths. Report: runs/reports/....json
-->

<a id="pending"></a>
## Pending

- **AlphaZero:** longer training, since the network was still improving when the first campaign stopped, and a
  better race for Scavengers, where it loses to beam and UCT.
- **Calibration:** compare the spawn-search cap with the power-up counts in the competition's two
  final-rules logs (PLAN.md).
