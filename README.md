<div align="center">

# zsa0

**Could an MCTS bot, and in the end an AlphaZero-style one trained by self-play, have beaten
_sisterbottina_, the heuristic bot submitted to the Entelect Challenge 2025?**

An exact Rust port of the competition's _Zooscape_ engine, checked tick by tick against the
real C# engine, plus an arena, a replay viewer, MCTS bots and an AlphaZero training pipeline to
find out.

[![CI](https://github.com/felixmcgregor/zsa0/actions/workflows/ci.yaml/badge.svg)](https://github.com/felixmcgregor/zsa0/actions/workflows/ci.yaml)
![Rust](https://img.shields.io/badge/rust-stable-orange?logo=rust)
![.NET 8](https://img.shields.io/badge/.NET-8-512BD4?logo=dotnet)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/viewer-dark.png">
  <img alt="The replay viewer at tick 1066 of an arena game: sisterbottina (blue, animal 0) has a Scavenger in effect, shown as the shaded box it scores pellets in, while four zookeepers chase the other animals. Beside the board: scoreboard with per-tick sparklines, score chart, bot notes, engine internals and an event timeline." src="images/viewer-light.png">
</picture>

## Headline results

**Yes: an MCTS bot would have beaten sisterbottina.** On the real, unmodified competition engine,
against three copies of it on 16 maps:

| | Games won | Average place | Points per game ahead of sisterbottina |
|---|---|---|---|
| 🌳 **Macro-action MCTS** | **13 of 16** | 1.19 (sisterbottina 2.94) | **+136k** (95 % CI +85k to +188k) |
| 🧠 **AlphaZero** (MCTS with a network trained by self-play) | **13 of 16** | 1.31 (sisterbottina 2.90) | **+131k** (95 % CI +76k to +187k) |
| 🌲 **Beam search** (search without a tree) | **14 of 16** | 1.19 (sisterbottina 2.94) | **+188k** (95 % CI +108k to +268k) |

An evenly matched bot would win about 4 of 16.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/margin-dark.png">
  <img alt="Points per game ahead of the average of three sisterbottinas, with 95% confidence intervals. Real engine, 16 games each: beam search +188k (108k to 268k), AlphaZero +131k (76k to 187k), macro MCTS +136k (85k to 188k), improved UCT +60k (-5k to 126k). Exact simulator, 64 games each: beam search +171k (142k to 199k), AlphaZero +141k (115k to 167k), macro MCTS +84k (63k to 105k), UCT +43k (20k to 66k)." src="images/margin-light.png">
</picture>

**It holds when four bots share a game.** In 16 four-way games on the real engine, all three search bots
finished ahead of sisterbottina: an improved UCT by 97k points, beam by 86k and AlphaZero by 56k.
sisterbottina won none and came last in 11. The three were too close to each other to rank.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/race-dark.png">
  <img alt="Points ahead of sisterbottina during the game, averaged over 16 four-way games on the real engine. At tick 2,000 the improved UCT is ahead by 97k, beam search by 86k and AlphaZero by 56k." src="images/race-light.png">
</picture>

Two earlier leagues had macro MCTS in AlphaZero's place, and beam won both. What decides most games is the
Scavenger, the most valuable power-up, worth 50–85k points per use.

The simulator shows the same over 48 four-way games with the original UCT: sisterbottina came last in
29 and won 1.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/places-dark.png">
  <img alt="Number of games in each place over 48 four-way games in the exact simulator, first to fourth. Beam search 29, 11, 6, 2. Macro MCTS 12, 15, 16, 5. UCT 6, 17, 13, 12. sisterbottina 1, 5, 13, 29." src="images/places-light.png">
</picture>

**The simulator can be trusted:** it matched the real engine's full internal state in all 2.7 million
ticks compared, over 2,655 games.

**AlphaZero learned most of its strength by playing itself.** In three hours on a laptop GPU, its network went
from 15k points behind sisterbottina to 80k ahead, playing without any search:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/learning-dark.png">
  <img alt="Points per game ahead of three sisterbottinas for the network alone, by training generation, 200 simulator games each. Generation 0: -15k. 4: +32k. 8: +51k. 12: +69k. 16: +67k. 17: +80k, with a 95% interval of 65k to 96k." src="images/learning-light.png">
</picture>

**The full story is in [REPORT.md](REPORT.md).** Every number, caveat and data path is in
[RESULTS.md](RESULTS.md).

## How each bot works

Every bot answers the same question five times a second: *where do I go next?*

- **sisterbottina follows rules.** It finds the cheapest path to food, using hand-tuned costs for things
  like zookeepers and dead ends. It never plays the game forward.
  [More detail](docs/BOTS.md#sisterbottina)
- **UCT tries things out.** It plays thousands of short futures in the simulator and spends more tries
  on the moves that look good. This is classic MCTS. [More detail](docs/BOTS.md#uct)
- **Macro MCTS tries out whole plans.** Same idea, but it chooses between goals such as "fetch that
  power-up" or "head for the rich area", so it sees further ahead.
  [More detail](docs/BOTS.md#macro-mcts)
- **Beam search keeps a shortlist.** It grows many move sequences side by side and keeps only the best at
  every step. It also works out where the next power-up is likely to appear.
  [More detail](docs/BOTS.md#beam-search)
- **AlphaZero learns for itself.** A neural network guides the search and improves by playing against
  itself. [More detail](docs/BOTS.md#alphazero)

**See it happen:** [docs/how-the-bots-think.html](docs/how-the-bots-think.html) is an illustrated page about one real
decision, for all five bots, and about what AlphaZero's network sees. Download it and open it in a browser.

The search bots all rely on [the same three parts](docs/BOTS.md#what-the-search-bots-share): an exact
simulator, a tracker for what the game hides, and a guess at what the opponents will do.

## The question

[Zooscape](https://github.com/EntelectChallenge/2025-Zooscape) is the Entelect Challenge 2025
game. Four animals roam a 51×51 maze for 2,000 ticks of 200 ms each, eating pellets and
power-ups, while up to four zookeepers chase them back to their cages. The bot submitted to the
competition, **sisterbottina**, is a hand-tuned Dijkstra/A* heuristic written in C#.

Would search over an exact model of the game have done better? An honest answer needs four
things, built in this order:

1. **A simulator that _is_ the competition engine.** Not a close imitation: the same random
   draws, the same A* tie-breaks and the same command-queue quirks.
2. **A fair arena.** Bots see only what the real engine sends them and get the same per-tick time
   budget, and the results come with confidence intervals.
3. **Search bots.** First MCTS with hand-written evaluation, to find the search setup that works
   for this game. Then **AlphaZero**: the same kind of search guided by a policy/value network
   trained by self-play on the exact simulator (see [the AlphaZero plan](#the-alphazero-plan)).
4. **Final runs on the real, unmodified engine.**

## Results so far

Every result goes into **[RESULTS.md](RESULTS.md)** as it comes in, with the numbers,
confidence intervals, caveats and data paths. [REPORT.md](REPORT.md) is the readable summary. In short:

| | Finding | Status |
|---|---|---|
| 🎯 Simulator | Exact: 2,655 games / 2.7 M ticks in lockstep with the real engine, 0 mismatches | ✅ done |
| 🌳 Macro-action MCTS | **Beats sisterbottina on the real competition engine.** Against three native sisterbottinas it won 13 of 16 games and finished ahead of their average in all 16, with mean placement 1.19 against 2.94 and +136k points per game (95 % CI +85k to +188k) | ✅ real engine |
| 🌲 Beam search | **Beats sisterbottina on the real competition engine.** Against three native sisterbottinas it won 14 of 16 games, with mean placement 1.19 against 2.94 and +188k points per game (95 % CI +108k to +268k). The simulator had predicted +190k (21 of 24 wins) | ✅ real engine |
| 🌳 UCT (MCTS) | **Beats sisterbottina in the simulator**: 27 wins in 64 games against three of them, +43k points per game (95 % CI +20k to +66k). The original was only level with it in the first real-engine four-way. An improved version was ahead of it there: by +99k (CI +45k to +154k) and +97k (CI +44k to +150k) in the second and third four-ways, and by +60k (CI −5k to +126k, not significant) against three of them | ✅ real engine |
| 🏟️ Tournament | Simulator, 64 games per bot against three Rust sisterbottinas. All three beat it: beam +171k per game (57 wins), macro MCTS +84k (37), UCT +43k (27). Swapping in the original C# bot gives the same margins for beam and macro | ✅ simulator |
| 🏆 Four-way leagues | Four bots in the same real-engine games, three leagues of 16. **Beam won the first two** (13 and 8 wins), the improved UCT the third (7 wins, beam 5, AlphaZero 4). In the second and third, every search bot was clearly ahead of sisterbottina, which won none of those 32 games | ✅ real engine |
| 🧠 AlphaZero | **Beats sisterbottina on the real competition engine.** After three hours of self-play on a laptop GPU it won 13 of 16 games against three native sisterbottinas, with mean placement 1.31 against 2.90 and +131k points per game (95 % CI +76k to +187k). The simulator had predicted +141k (45 of 64 wins). Self-play made its network 95k points per game stronger than imitating beam search did | ✅ real engine |
| ⚡ GPU | On a GeForce GTX 1660 Ti Mobile (Turing architecture), training runs 6.5× as fast as on the 6-core laptop CPU, and self-play 1.6× | ✅ measured |
| ⏱️ CPU time | In play, AlphaZero needs no GPU. One CPU core manages about 650 tries in 140 ms of the 200 ms turn, and in the simulator 64 tries (13 ms) already won 45 of 64 games | ✅ measured |
| 🗺️ Other maps | AlphaZero trained on one kind of map only. In the simulator it also beats sisterbottina on six other kinds, by 80k to 137k points per game with 16 tries per move ([details](RESULTS.md#e-az-maps)) | ✅ measured |

**Short answer so far: yes, and for MCTS too.** On the real, unmodified engine, an MCTS bot that
plans over macro-actions (eat along a trail, fetch a power-up, head for a dense region, use an item,
flee) beats sisterbottina by about 136k points per game. A beam-search planner does the same by about
188k. On these 16 maps the two are not distinguishable from each other. Both bots check their plans
against the exact simulator, and the simulator predicted both real-engine results. Plain UCT over
single moves also beats sisterbottina, by a smaller margin: first in the simulator, then, once improved,
in a real-engine four-way. In the simulator, a 408-game tournament ranks them beam, macro MCTS, UCT. AlphaZero came
later and also beats sisterbottina on the real engine, by about 131k points per game.

What decides games is power-ups, Scavengers above all, at 50–85k points per use. The winners get
there in different ways:
- **Beam** models where the engine will spawn the next power-up and is the closest animal when it
  appears.
- **Macro MCTS** sets off a Scavenger in denser pellet boxes: 83k per use against sisterbottina's
  61k.

Both get captured half as often as sisterbottina or less (0.1–0.25 times per game, against 0.4–0.56).

When they all play together, the Scavenger race decides the order. Beam was the nearest animal at
22 Scavenger spawns and took all 22. Beam takes 40 % of the
Scavengers, and macro's 1-vs-3 margin over sisterbottina shrinks to an insignificant +42k.

**Does beam's game knowledge make the MCTS bots stronger?** For UCT, yes: with beam's spawn model, an
item-slot policy and a fix for late moves, it won 26 of 48 simulator games against three
sisterbottinas, up from 15 (placement −0.52, CI −0.93 to −0.11). For macro MCTS, not measurably: 33
wins against 31. What keeps beam ahead of macro is still an open question.

## What is here

| | |
|---|---|
| 🎯 **Exact engine port**<br>`rust/crates/zooscape` | 2,655 games and 2.7 M ticks run in lockstep against the real C# engine, with the **full internal state** (including private fields) compared after every tick: **0 mismatches**. Three independent reviewers compared the C# and Rust line by line and turned every suspicion into a lockstep test: no rule divergence. Even the settings file is read exactly as .NET reads it. About 1.3 µs per tick, with no heap allocation per tick. |
| 🏟️ **Arena**<br>`zs-arena` | Runs games in parallel with any mix of in-process Rust bots and external stdio bots, including the unmodified C# sisterbottina through a bridge. Models the engine's command timing and reports paired comparisons with 95 % CIs. |
| 🔍 **Hidden-state tracker**<br>`rust/crates/zstracker` | Rebuilds what a bot can't see (score streaks, zookeeper targets and retarget timers, pellet respawns) from the observation stream. Over 200 games, seen from each of the 4 animals, every hidden field comes out exact, except an opponent's direction after it walks into a wall (99.2 %). About 0.25 ms per tick. |
| 🎬 **Replay viewer**<br>`src/zsa0/viewer` | One self-contained HTML file per game. It needs no server or network and opens in any browser. |
| 🔌 **Real-engine harness**<br>`dotnet/SignalRShim`, `scripts/engine_match.py` | Puts any stdio bot into a real `Zooscape.dll` game and collects placements and scores. |
| 🐾 **sisterbottina in Rust**<br>`rust/crates/zsbot_sister` | A literal port of the submitted C# bot. With the C# random tie-breaks pinned to the same values, it makes the same decision on all 151,523 states tested. In normal play it agrees with the real bot as often as the real bot agrees with itself (93 %), with matching scores. It decides in 0.44 ms (the real bot takes 13 ms), so it serves as a fast opponent, an opponent model inside search, and a teacher for AlphaZero. |
| 🌲 **Search bots**<br>`rust/crates/zsbot_*` | In progress: open-loop UCT, MCTS over macro-actions, and beam search as a non-MCTS control. A tournament against sisterbottina picks the best design. |
| 🧠 **AlphaZero pipeline**<br>`rust/crates/zsbot_az`, `src/zsa0/az` | A policy/value network trained on self-play on the exact simulator, bootstrapped by imitating beam search. Each animal searches its own PUCT tree, and all four are evaluated in one batched network call per simulation. Features come only from what a bot can see plus the tracker. In play, inference is hand-written AVX2 Rust that matches PyTorch, giving about 650 simulations per 150 ms move. PyTorch training runs in a resumable generation loop started with one command, with self-play and training on the GPU (see [docs/GPU.md](docs/GPU.md)). |

## Watching games

<img src="images/board.gif" width="430" align="right" alt="Animated board: sisterbottina (blue) collects pellets with a Scavenger, the shaded box, while zookeepers close in along dashed target lines, until it is captured.">

Every recorded game, whether it comes from the oracle, the arena or a real-engine match, is one
JSON-lines file ([format](docs/REPLAY_FORMAT.md)). `build.py` turns it into a single HTML page
(a few hundred kB for a 2,000-tick game) with:

- the board, with smooth movement, scavenger reach, cloaks, held power-ups and recent captures;
- a scoreboard with places, streaks and per-tick sparklines;
- score charts: raw, against the average, and gained over the last 20 ticks;
- an event timeline of captures, power-ups and zookeeper spawns;
- the bots' own per-tick notes, and the engine's hidden state when the replay carries it.

Keys: <kbd>Space</kbd> play/pause, <kbd>←</kbd> <kbd>→</kbd> step one tick
(<kbd>Shift</kbd> for 20), <kbd>↑</kbd> <kbd>↓</kbd> speed (1×–32×), <kbd>N</kbd> <kbd>P</kbd>
next/previous event. The URL follows what you see, e.g. `game.html#tick=960&speed=4&theme=dark`.

```sh
python3 src/zsa0/viewer/build.py game.replay.jsonl.gz -o game.html
python3 src/zsa0/viewer/record_engine.py runs/engine/<batch>   # real-engine games run with --full-logs: replays, pages and an index
```

<br clear="right">

## Exact means exact

The port reproduces the engine's behaviour down to its quirks. These are the parts that are easy
to get wrong:

- **Tick order** follows the receive timestamps of the commands. Continuous movement is "repeat
  the last command, *with its original timestamp*", so two animals' order depends on when their
  current commands arrived.
- **Randomness**: a seeded .NET `System.Random` drives the map, the spawn timers (Box–Muller,
  truncated in some places and banker's-rounded in others) and the power-up types. Obstacles
  never spawn but still consume random numbers.
- **Zookeeper A\***: which of several equally short paths it returns depends on .NET `HashSet`
  slot reuse and LINQ's stable sort. Both are mimicked exactly.
- **Scavenger** scores every pellet in an 11×11 box for 5 ticks *without removing any of them*,
  which is worth tens of thousands of points.
- **The real engine is not deterministic.** A spawn-cell search gives up after 10 ms of
  wall-clock time, and the animal order follows GUID hashing in a `ConcurrentDictionary`. The
  port takes both as inputs when it replays the real engine.

How it is checked: [`dotnet/Oracle`](docs/ORACLE_PROTOCOL.md) drives the unmodified engine
classes over stdin/stdout and dumps every field after every tick. `zs-verify` plays the same
fuzzed command streams through both engines and diffs the full states. `scripts/verify.sh` runs
the whole suite: RNG, maps and A* primitives, then thousands of games under competition and
perturbed settings. Golden traces let `cargo test -p zooscape` (and CI) replay lockstep games
without .NET. The engine quirks and findings are written up in [PLAN.md](PLAN.md).

## The AlphaZero plan

The end goal is an AlphaZero-style bot: Monte Carlo tree search whose move priors and position
values come from a neural network trained by self-play. It is built in two steps.

1. **Search first (phase 2).** MCTS bots with hand-written evaluation work out what search has
   to cope with in this game: four animals moving at once, random spawns and hidden engine
   state. They search the exact simulator from the tracker's reconstruction of the hidden state.
   They settle the design questions: single moves or macro-actions, how to model opponents, how
   far ahead to look. They are also the baseline the network has to beat.
2. **Network-guided search (phase 3).** A policy/value network replaces the hand-written
   evaluation.
   - **Inputs:** what a bot sees plus the tracker's estimates, never the true hidden state, so
     training and play use the same features.
   - **Search:** PUCT over the animal's own moves. In self-play, one decoupled search per tick
     gives improved move distributions for all four animals.
   - **Targets:** the search's visit counts for the policy, the final placement and the points still
     to come for the value, plus short-horizon auxiliary targets.
   - **Bootstrap:** behaviour cloning from beam search, the best hand-written bot. Then self-play
     generations follow.
   - **Inference in Rust:** the competition bot is a single binary that answers within the
     150 ms budget.

**Is this really AlphaZero?** Yes. The loop is AlphaZero's: the current network plays games
against itself with PUCT search, the network is trained on the search's visit counts (policy)
and on the game results (value), and the new network plays the next batch of games. What
differs are adaptations to this game and to a small compute budget:

- **Four animals move at once.** Each animal searches its own tree (decoupled PUCT), and one
  batched network call evaluates all four per simulation. One self-play search gives training
  targets for all four animals.
- **A head start from imitation.** Generation 0 imitates beam search, as AlphaGo imitated human
  games (AlphaZero started from random play, which costs far more compute). The imitation data soon
  drops out of the training window.
- **Points as well as the result.** The search counts the points a line of play scores, not only the
  expected final place, which a single move in 2,000 hardly changes.
- **KataGo's tricks for small budgets.** Only some searches are full size and give policy
  targets (playout-cap randomisation). The exploration noise added at the root is removed from
  the targets again (policy-target pruning), so the network learns the search's opinion and not
  the noise.
- **An optional gate.** As in AlphaGo Zero, a new network can be made to beat the old one in an arena
  match before it replaces it. The overnight campaign ran without it, as AlphaZero did, to spend the
  time on self-play.

Compute is the constraint. The bot must answer on a CPU within 150 ms, so the network is small (about
48,000 weights) and gets engineered inputs such as distances, next to a view of the cells around the
animal. Training runs on a laptop GPU. [docs/GPU.md](docs/GPU.md) has the setup and the speed.

## Quick start

You need [Rust](https://rustup.rs) (stable) and Python 3.11+. The viewer uses only the Python
standard library.

```sh
git clone https://github.com/felixmcgregor/zsa0 && cd zsa0/rust

# The exact engine: RNG, maps, A* and full lockstep traces against golden data (no .NET needed)
cargo test --release -p zooscape

# Four games between built-in bots, with replays
cargo run --release -p zsbots --bin zs-arena -- run \
    --players builtin:greedy builtin:refbot builtin:refbot builtin:random \
    --games 4 --jobs 4 --seed 7 --out ../runs/arena/demo --replay-dir ../runs/replays

# Watch one
cd .. && python3 src/zsa0/viewer/build.py runs/replays/g0000_seed7.replay.jsonl.gz -o demo.html
```

The built-in bots are `greedy`, `refbot` (an exact port of the engine's ReferenceBot), `random`
and `idle`. A bot in any language can join as `stdio:<name>=<command>` by speaking the
[bot protocol](docs/BOT_PROTOCOL.md) over stdin/stdout; see `scripts/stdio_bots/` for
small Python examples. Run `zs-arena --help` for seats, time budgets, settings overlays and
paired comparisons.

### With .NET: the oracle, sisterbottina and the real engine

You need the [.NET 8 SDK](https://dotnet.microsoft.com/download) and a checkout of
[EntelectChallenge/2025-Zooscape](https://github.com/EntelectChallenge/2025-Zooscape) next to
this repository as `../EC2025` (or set `EC2025_DIR`). Its game logic at v2025.2.1 is the final
rule set. The sisterbottina source is not public, so the bridge needs your own checkout of it.

```sh
dotnet/Oracle/build.sh        # the unmodified engine classes behind a stdin/stdout protocol
scripts/verify.sh --quick     # lockstep suite against the oracle, a tenth of the full size
dotnet/BotBridge/build.sh     # sisterbottina behind the stdio bot protocol
dotnet/SignalRShim/build.sh   # any stdio bot on the real engine
scripts/engine_match.py --players native:sisterbottina refbot refbot refbot --games 4
```

`engine_match.py` expects `dotnet publish -c Release` builds of the engine in
`dotnet/out/engine` and of sisterbottina in `dotnet/out/sisterbottina`.

## Repository layout

```
rust/crates/zooscape/   the exact engine port (one crate, no bot code) + zs-verify
rust/crates/zsbots/     observation type, Bot trait, baseline bots, stdio serving, arena (zs-arena, zs-bot)
rust/crates/zstracker/  hidden-state tracker: observation stream -> full game state for search
rust/crates/zsbot_uct/, zsbot_macro/, zsbot_beam/   search bots with hand-written evaluation (in progress)
rust/crates/zsbot_sister/   Rust port of sisterbottina: fast opponent, opponent model, AlphaZero teacher
rust/crates/zsbot_tournament/   arena runs comparing the search bots with sisterbottina
rust/crates/zsbot_az/   AlphaZero: features, PUCT search, self-play, Rust inference, the bot
src/zsa0/az/            AlphaZero training in PyTorch and the generation loop
dotnet/Oracle/          C# harness running the unmodified engine in lockstep with the port
dotnet/BotBridge/       sisterbottina's unmodified BotService behind the stdio bot protocol
dotnet/RefBot/          the engine's ReferenceBot, published unmodified
dotnet/RefBridge/       the ReferenceBot behind the stdio bot protocol
dotnet/SignalRShim/     SignalR client that lets a stdio bot play on the real engine
scripts/                verify.sh (lockstep suite), engine_match.py (real-engine batches), stdio_bots/, figures/ (charts and the page)
src/zsa0/viewer/        replay page builder (build.py), oracle recorder, headless-Chrome self-check
docs/                   oracle, bot and replay protocols, how the bots work (BOTS.md, how-the-bots-think.html)
models/                 the trained AlphaZero network
rust/src/, src/zsa0/    the original AlphaZero toy (see below), to be rebuilt on the exact engine
```

## Roadmap

| Phase | Status |
|---|---|
| 1. Exact simulator | ✅ Done. A three-reviewer audit found no rule divergence. After the fix pass, the full lockstep suite (2,655 games, 2.7 M ticks, including every audit scenario) is clean. |
| 2. An MCTS bot that works well | ✅ Arena, BotBridge, viewer, tracker and a verified Rust port of sisterbottina. ✅ Macro-action MCTS and beam search beat sisterbottina, and so does UCT in the simulator. ✅ Tournament of all three. 🚧 MCTS with the beam bot's evaluation. |
| 3. AlphaZero: training and inference | ✅ The pipeline is built and reviewed (features, PUCT, self-play, PyTorch training, Rust inference, generation loop), with self-play and training on the GPU. ✅ First campaign: 17 generations of self-play in three hours. ⏳ Longer training, since it was still improving. |
| 4. The real engine | ✅ SignalR shim and `engine_match.py`. ✅ Against three native sisterbottinas, macro-action MCTS won 13 of 16 games (+136k per game), AlphaZero 13 of 16 (+131k) and beam search 14 of 16 (+188k). ⏳ Larger batches for the tournament winner. |

Results will be reported as arena batches with confidence intervals over the same seeds for
every bot, with real-engine results kept separate.

## Docs

- [PLAN.md](PLAN.md): the plan, the engine behaviours the port must reproduce, and findings so far
- [docs/BOTS.md](docs/BOTS.md): how each bot works, in plain language
- [docs/how-the-bots-think.html](docs/how-the-bots-think.html): an illustrated page on how the bots decide
- [docs/ORACLE_PROTOCOL.md](docs/ORACLE_PROTOCOL.md): the C# oracle's modes and its full STATE dump
- [docs/BOT_PROTOCOL.md](docs/BOT_PROTOCOL.md): writing a bot in any language
- [docs/REPLAY_FORMAT.md](docs/REPLAY_FORMAT.md): the replay files the viewer reads
- [docs/GPU.md](docs/GPU.md): setting up a GPU machine and running the AlphaZero campaign there

## Where it started: an AlphaZero toy

zsa0 began as an adaptation of [advait/c4a0](https://github.com/advait/c4a0), an AlphaZero for
Connect Four, to a simplified single-player version of the game. Its pieces are still here.
Phase 3 rebuilds AlphaZero on the exact engine in `rust/crates/zsbot_az` and `src/zsa0/az`:

- `rust/src`: game rules, MCTS and multi-threaded self-play, exposed to Python through
  [PyO3](https://pyo3.rs);
- `src/zsa0`: a ResNet-style policy/value network and the generation-based training loop
  (PyTorch Lightning).

```sh
uv sync                                          # Python deps (needs clang for the Rust build)
cd rust && uv run maturin develop --release && cd ..
uv run src/zsa0/main.py train --max-gens=10
uv run src/zsa0/main.py play --model=best
```

## Credits

- [advait/c4a0](https://github.com/advait/c4a0) for the AlphaZero skeleton this repository grew from.
- [Entelect](https://github.com/EntelectChallenge/2025-Zooscape) for Zooscape and its open-source engine.

MIT licensed; see [LICENSE.md](LICENSE.md).
