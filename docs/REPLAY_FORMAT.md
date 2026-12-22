# Replay file format

One format for every recorded Zooscape game in this repo, whatever produced it (the C# oracle,
the Rust simulator/arena, a real-engine match). It is what `src/zsa0/viewer/build.py` turns into
a watchable HTML page.

* File name: `*.replay.jsonl`, or `*.replay.jsonl.gz` when gzip-compressed. Readers detect gzip
  by the file's first two bytes (`1f 8b`), not by the name.
* Content: JSON lines, UTF-8, one object per line, no pretty-printing. Empty lines are ignored.
* Generated replays live under `runs/replays/` (git-ignored).

## Line 1: header

```json
{"type": "header",
 "seed": 42,
 "settings": { ...effective GameSettings... },
 "players": [{"name": "sisterbottina", "kind": "bridge"}, {"name": "uct", "kind": "rust"},
             {"name": "greedy", "kind": "rust"}, {"name": "random", "kind": "rust"}],
 "source": "oracle"}
```

| key        | type                      | meaning |
|------------|---------------------------|---------|
| `type`     | `"header"`                | |
| `seed`     | int or `null`             | the game seed (`GameSettings.Seed`), if known |
| `settings` | object or `null`          | the effective game settings, same shape as the `settings` object of the oracle's init line (`docs/ORACLE_PROTOCOL.md`): C# property names |
| `players`  | array of 4 objects or `null` | `players[i]` describes animal index `i`: `name` (shown in the viewer) and `kind` (free text: what sort of bot, e.g. `policy`, `rust`, `bridge`, `signalr`) |
| `source`   | `"oracle"`, `"rust"` or `"engine"` | which engine produced the states: the C# oracle, the Rust port, or a real `Zooscape.dll` game |

## Then: one line per tick

```json
{"type": "tick", "state": <STATE>}
{"type": "tick", "state": <STATE>, "note": {"0": "pellet (12,7) d=3", "2": "flee, zookeeper d=2"}}
```

* `<STATE>` is the STATE object of `docs/ORACLE_PROTOCOL.md` (section "`<STATE>` — full internal
  engine state"), with the conventions of that document: `x` grows right, `y` grows down,
  `cells[y][x]` is the digit of the cell contents at `(x, y)`, animals are in registration order
  (index 0..3), power-up and cell integers are the engine's.
* Lines are in increasing `tick` order. The first tick line is normally the initial state
  (`tick` 0); the last one is the state after the final tick. The line of the tick that ends the
  game is an ordinary `"type": "tick"` line.
* `note` (optional): debug text from the bots, keyed by the **animal index as a string**. By
  convention the note on the line of tick `T` is the text of the decision a bot made *after
  seeing* that state, so a viewer showing tick `T` shows what the bot was thinking at `T`.
  Animals without a note are simply left out.

### What a reader may rely on

Only these parts of `<STATE>` are required; producers that do not know the hidden engine state
(a real-engine match only sees what the engine publishes) leave the rest out:

```
tick
cells
animals[]:    x, y, score, captured, held, active, spawn_x, spawn_y
zookeepers[]: x, y
```

`held` is `null` or a power-up type integer; `active` is `null` or
`{"type": t, "ticks": n, "value": v}`.

Everything else of `<STATE>` is optional and may be missing from the whole file or from single
lines: the animals' `dir`, `distance`, `viable`, `ticks_on_spawn`, `streak_mult`,
`streak_missed`, `power_ups_used`, `queue`, `last_cmd`, `has_first_cmd`; the zookeepers' `dir`,
`target`, `ticks_since_target`; and `ticks_until_powerup`, `ticks_until_obstacle`,
`ticks_until_zookeeper`, `respawn`, `rng_calls`.

Readers must ignore keys they do not know, on every level (header, tick line, state, animal,
zookeeper), and must not fail when an optional key is missing.

The number of animals and the map size are the same on every line; the number of zookeepers
grows during a game.

## Real-engine replays

`src/zsa0/viewer/record_engine.py` builds replays (`"source": "engine"`) from the full log that the
real engine writes with `scripts/engine_match.py --full-logs`. They carry what the engine sends to
the bots: per tick the `cells`, per animal `x`, `y`, `spawn_x`, `spawn_y`, `score`, `captured`,
`distance`, `viable`, `held` and `active`, and per zookeeper `x` and `y`. They have no streaks,
queues, directions, zookeeper targets or timers. Animals are in seat (registration) order, matched
to the log by their tokens. An extra header object, `engine`, holds the run and game, each seat's
spec, token, final score, captures and placement, the zookeepers' names and the engine's animal
order.

The engine logs a state at the start of each tick, so its line for tick T is the replay's tick
T − 1. It never logs the state after its final tick. The replay's last line is marked
`"result_frame": true`: its scores and capture counts are the engine's final ranking, and
everything else repeats the line before.

## Tools

```sh
# arena games between any bots, one replay per game (run from rust/)
cargo run --release -p zsbots --bin zs-arena -- run --players builtin:greedy builtin:refbot \
    builtin:refbot builtin:random --games 4 --replay-dir ../runs/replays

# record a sample game on the C# oracle with simple built-in policies -> runs/replays/<name>.replay.jsonl.gz
python3 src/zsa0/viewer/record_oracle.py --seed 42

# real-engine games of an engine_match.py run with --full-logs -> <run>/replays/gNNN_seedS.replay.jsonl.gz,
# <run>/html/gNNN_seedS.html and <run>/html/index.html (a table of the games)
python3 src/zsa0/viewer/record_engine.py runs/engine/<run>

# turn any replay into one self-contained HTML file and print its path
python3 src/zsa0/viewer/build.py runs/replays/<name>.replay.jsonl.gz -o runs/replays/<name>.html

# check a built page in headless Chrome against its replay (round trip, controls, layout, speed)
node src/zsa0/viewer/selfcheck.mjs runs/replays/<name>.replay.jsonl.gz runs/replays/<name>.html
```

The Python tools use only the standard library (plain `python3` or `uv run`); the self-check
needs Node 22+ and Chrome. The HTML file needs no network and no other files; open it with a
browser. `file.html#tick=500` opens it at tick 500; further
fragment keys are `speed` (1, 2, 4, 8, 16, 32), `play=1`, `theme` (`light`, `dark`) and `chart`
(`score`, `mean`, `gain`), joined with `&`.

The viewer shows at most the first 400 characters of a note.

Scripts can drive a page through `window.zsReplay`: `seek(frame)`, `play()`, `pause()`,
`renderAt(position)` (a fractional frame drawn the way playback draws it, used for recordings),
`status()`, `dump(frame)` and `events`.
