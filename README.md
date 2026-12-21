<div align="center">

# zsa0

**Could a tree-search bot have beaten _sisterbottina_, the heuristic bot submitted to the
Entelect Challenge 2025?**

An exact Rust port of the competition's _Zooscape_ engine, checked tick by tick against the
real C# engine, plus an arena, a replay viewer and MCTS bots to find out.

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
3. **Search bots** (MCTS variants), later guided by a network trained on self-play.
4. **Final runs on the real, unmodified engine.**

## What is here

| | |
|---|---|
| 🎯 **Exact engine port**<br>`rust/crates/zooscape` | 1,560 games and 2.2 M ticks run in lockstep against the real C# engine, with the **full internal state** (including private fields) compared after every tick: **0 mismatches**. About 1.3 µs per tick, with no heap allocation per tick. |
| 🏟️ **Arena**<br>`zs-arena` | Runs games in parallel with any mix of in-process Rust bots and external stdio bots, including the unmodified C# sisterbottina through a bridge. Models the engine's command timing and reports paired comparisons with 95 % CIs. |
| 🔍 **Hidden-state tracker**<br>`rust/crates/zstracker` | Rebuilds what a bot can't see (score streaks, zookeeper targets and retarget timers, pellet respawns) from the observation stream. |
| 🎬 **Replay viewer**<br>`src/zsa0/viewer` | One self-contained HTML file per game. It needs no server or network and opens in any browser. |
| 🔌 **Real-engine harness**<br>`dotnet/SignalRShim`, `scripts/engine_match.py` | Puts any stdio bot into a real `Zooscape.dll` game and collects placements and scores. |
| 🌲 **Search bots** | In progress: open-loop UCT, MCTS over macro-actions, and beam search as a non-MCTS control. |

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
dotnet/Oracle/          C# harness running the unmodified engine in lockstep with the port
dotnet/BotBridge/       sisterbottina's unmodified BotService behind the stdio bot protocol
dotnet/RefBot/          the engine's ReferenceBot, published unmodified
dotnet/RefBridge/       the ReferenceBot behind the stdio bot protocol
dotnet/SignalRShim/     SignalR client that lets a stdio bot play on the real engine
scripts/                verify.sh (lockstep suite), engine_match.py (real-engine batches), stdio_bots/
src/zsa0/viewer/        replay page builder (build.py), oracle recorder, headless-Chrome self-check
docs/                   oracle, bot and replay protocols
rust/src/, src/zsa0/    the original AlphaZero toy (see below), to be rebuilt on the exact engine
```

## Roadmap

| Phase | Status |
|---|---|
| 1. Exact simulator | ✅ Oracle, RNG/map/A* ports and tick port done; the lockstep suite is clean. 🔎 An independent adversarial review is in progress. |
| 2. An MCTS bot that works well | ✅ Arena, BotBridge, viewer and tracker. 🚧 Search bots (UCT, macro-action MCTS, beam) and a tournament against sisterbottina. |
| 3. Training and inference pipelines | ⏳ Self-play samples, a small CPU-friendly policy/value net, network-guided search. |
| 4. The real engine | ✅ SignalR shim and `engine_match.py`. ⏳ The final MCTS-vs-sisterbottina runs. |

Results will be reported as arena batches with confidence intervals over the same seeds for
every bot, with real-engine results kept separate.

## Docs

- [PLAN.md](PLAN.md): the plan, the engine behaviours the port must reproduce, and findings so far
- [docs/ORACLE_PROTOCOL.md](docs/ORACLE_PROTOCOL.md): the C# oracle's modes and its full STATE dump
- [docs/BOT_PROTOCOL.md](docs/BOT_PROTOCOL.md): writing a bot in any language
- [docs/REPLAY_FORMAT.md](docs/REPLAY_FORMAT.md): the replay files the viewer reads

## Where it started: an AlphaZero toy

zsa0 began as an adaptation of [advait/c4a0](https://github.com/advait/c4a0), an AlphaZero for
Connect Four, to a simplified single-player version of the game. Its pieces are still here and
are the starting point for phase 3:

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
