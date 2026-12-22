# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

zsa0 asks whether an MCTS-type bot would have beaten **sisterbottina**, the heuristic C# bot
submitted to the Entelect Challenge 2025 (game: **Zooscape**). It needs, in order: a simulator
that is *exactly* the competition engine, an MCTS bot that plays well in it, training/inference
pipelines, and final runs on the real engine. `PLAN.md` is the plan and the record of findings
and status; read it before changing engine or bot code.

Reference code outside this repo, read-only:
- `../EC2025`: the C# engine (game logic = upstream v2025.2.1).
- `../EC2025_submit/ec-bot-2025`: sisterbottina.

## Layout

- `rust/crates/zooscape/`: the exact engine port (`src/engine`: `dotnet_random`, `mapgen`,
  `astar`, `settings`, `game`, `dump`) and `zs-verify`, the lockstep differential tester.
  `tests/golden/` holds C#-generated vectors and traces.
- `rust/crates/zsbots/`: observation type, `Bot` trait, baseline bots (`greedy`, `refbot`,
  `random`, `idle`), stdio serving, external-bot driver, the arena library and the `zs-arena` and
  `zs-bot` binaries.
- `rust/crates/zstracker/`: rebuilds hidden engine state from a bot's observation stream.
- New bot crates (e.g. search bots) are their own crates with their own arena binary built on
  `zsbots::arena`, so parallel work cannot break another crate's build.
- `dotnet/`: C# harnesses: `Oracle` (unmodified engine in lockstep), `BotBridge`
  (sisterbottina over stdio), `RefBot`/`RefBridge` (the engine's ReferenceBot), `SignalRShim`
  (stdio bot on the real engine). Each has a `build.sh` that publishes into `dotnet/out/`.
- `scripts/`: `verify.sh` (full lockstep suite), `engine_match.py` (real-engine batches),
  `stdio_bots/` (example Python bots).
- `src/zsa0/viewer/`: replay → self-contained HTML (`build.py`, `viewer.js`, `viewer.css`,
  `template.html`), `record_oracle.py`, `record_engine.py` (real-engine full logs from
  `engine_match.py --full-logs` → replays, pages and a run index) and `selfcheck.mjs` (headless-Chrome checks).
- `docs/`: `ORACLE_PROTOCOL.md`, `BOT_PROTOCOL.md`, `REPLAY_FORMAT.md` are the contracts
  between the parts.
- `rust/src/` (PyO3 module `zsa0_rust`) and `src/zsa0/*.py`: the original single-player
  AlphaZero toy derived from advait/c4a0; to be rebuilt on the exact engine in phase 3.
- `runs/`: generated output (arena results, replays, verification failures), git-ignored.
- `RESULTS.md`: the results notebook. Append a dated entry for every new result (numbers, CIs,
  caveats, simulator or real engine, data paths), keep its headline table current, and update the
  README's "Results so far" summary. `REPORT.md` (at the end) is the polished final report.

## Commands

```sh
# Rust (from rust/). Separate parallel efforts use their own CARGO_TARGET_DIR=rust/target-<name>.
cargo test --release -p zooscape             # engine port + golden lockstep traces, no dotnet
cargo test --release -p zsbots -p zstracker
cargo run --release -p zsbots --bin zs-arena -- --help

# .NET (SDK in ~/.dotnet on the dev machine; the scripts export PATH and HUSKY=0)
dotnet/Oracle/build.sh
scripts/verify.sh --quick                    # full suite (incl. tests/scenarios) takes ~50 min at 8 jobs

# Viewer
python3 src/zsa0/viewer/build.py <replay> -o <out.html>
node src/zsa0/viewer/selfcheck.mjs <replay> <out.html> [--shots DIR]

# Python
.venv/bin/ruff check                         # what CI runs (plain `uv run` syncs torch first)
uv run pytest
```

## Conventions

- The simulator is only called exact when the differential suite says so; every divergence
  found becomes a permanent regression scenario or golden trace.
- Bot strength claims need arena batches over the same seeds with confidence intervals, not
  single games; real-engine results are reported separately from simulator results.
- Bots only see what the real engine sends (`docs/BOT_PROTOCOL.md`): no streaks, queues,
  zookeeper targets or timers.
- Replays keep the per-tick bot `note` field; search bots use it to explain their decisions in
  the viewer.
- CI (`.github/workflows/ci.yaml`): `cargo test` for the engine, arena and tracker crates and the
  toy crate, plus `ruff check`.
