#!/usr/bin/env python3
"""Turn real-engine games (scripts/engine_match.py --full-logs) into replay files and pages.

    python3 src/zsa0/viewer/record_engine.py runs/engine/<run>              # every finished game
    python3 src/zsa0/viewer/record_engine.py runs/engine/<run>/game_003     # one game

For each game this writes <run>/replays/gNNN_seedS.replay.jsonl.gz (docs/REPLAY_FORMAT.md, source
"engine") and, through build.py, <run>/html/gNNN_seedS.html. A whole run also gets
<run>/html/index.html, a table of its games that links to the pages. --out DIR writes replays/ and
html/ under DIR instead. Games whose replay is newer than their log are skipped unless --force.
Standard library only.

What goes in. With full logs on, the engine writes game_NNN/logs/gameLogs.log.gz: one line per tick,
the same GameState object it sends to the bots (EC2025 S3Logger/Events/LogStateEventDispatcher.cs).
It carries the cells (pellets and power-ups), every animal's position, cage, score, capture count,
distance walked, viability, held and active power-up, and every zookeeper's position. It carries no
streaks, queues, directions, zookeeper targets or timers, so the replay leaves those out, as
REPLAY_FORMAT.md allows. The engine writes the line with Tick T at the start of tick T, before it
applies any command (WorkerService.GameLoop), so it holds the state after tick T-1, the state the
bots received as tick T-1. Its replay tick is T-1.

The last tick. The engine never logs or publishes the state after its final tick, only the final
ranking. The replay's last frame (tick T_end) therefore takes the scores and capture counts from the
batch's results.jsonl, which holds the engine's own final ranking attributed to the seats by token,
and repeats everything else (positions, cells, power-ups) from tick T_end - 1. That line is marked
"result_frame": true, and the header's engine.final_frame says the same.

Who is who. The full log lists the animals in the engine's dictionary order, each with its GUID.
The runner registers every seat with its own token, and the token becomes the animal's GUID, so
animals are put in seat order (= registration order, which is the replay's animal order) by token.
Players are named after their spec: native:sisterbottina -> sisterbottina, stdio:beam -> beam.

Checks. Every converted game is checked: tick numbers contiguous; each animal moves at most one cell
per tick (edge wrap counts as one), except that a capture puts it back in its cage; scores fall only
at captures; zookeepers move at most one cell; nobody stands on a wall; the final frame's scores,
captures and placements equal results.jsonl. Problems are printed and make the exit code 1.
"""

from __future__ import annotations

import argparse
import gzip
import html
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ENGINE_SETTINGS = REPO / "dotnet" / "out" / "engine" / "appsettings.json"

GAME_DIR_RE = re.compile(r"^game_(\d+)$")
DIGITS = "0123456789abcdef"
WALL = "1"


class ConvertError(Exception):
    def __init__(self, message: str, short: str = "conversion failed"):
        super().__init__(message)
        self.short = short  # for the index page


def load_build_module():
    """build.py sits next to this file; loaded by path because the viewer is not a package."""
    spec = importlib.util.spec_from_file_location("zsa0_viewer_build", HERE / "build.py")
    if spec is None or spec.loader is None:
        raise ConvertError(f"cannot load {HERE / 'build.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- the batch's files


def load_results(run_dir: Path) -> dict[int, dict]:
    """game index -> results.jsonl record. A torn last line (the batch is writing) is ignored."""
    path = run_dir / "results.jsonl"
    records: dict[int, dict] = {}
    if not path.is_file():
        return records
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, text in enumerate(lines, 1):
        if not text.strip():
            continue
        try:
            record = json.loads(text)
        except json.JSONDecodeError:
            if number == len(lines):
                continue
            raise ConvertError(f"{path}:{number}: not JSON") from None
        records[int(record["game"])] = record
    return records


def load_run(run_dir: Path) -> dict:
    path = run_dir / "run.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def spec_name(spec: str) -> str:
    """native:sisterbottina -> sisterbottina, stdio:beam -> beam, refbot -> refbot."""
    return spec.split(":", 1)[1] if ":" in spec else spec


def spec_kind(spec: str) -> str:
    return spec.split(":", 1)[0] if ":" in spec else spec


def argv_value(run: dict, flag: str, default: float) -> float:
    argv = run.get("argv") or []
    for i, item in enumerate(argv):
        if item == flag and i + 1 < len(argv):
            return float(argv[i + 1])
        if isinstance(item, str) and item.startswith(flag + "="):
            return float(item.split("=", 1)[1])
    return default


# --------------------------------------------------------------------------- settings

# Application/Config/GameSettings.cs of the engine: (property, type, class default), in declaration
# order, which is the order System.Text.Json writes them in (the oracle's settings object).
INTERVAL = [("Mean", int, 0), ("StdDev", float, 0), ("Min", int, 0), ("Max", int, 0)]
POWER_UP = [("RarityWeight", int, 0), ("Value", int, 0), ("Duration", int, 0)]
GAME_SETTINGS = [
    ("WorldMap", str, "file:StarterWorlds/World1.txt"),
    ("StartGameTimeout", int, 30),
    ("TickDuration", int, 100),
    ("MaxTicks", int, 1000),
    ("NumberOfBots", int, 4),
    ("CommandQueueSize", int, 10),
    ("TicksBetweenZookeeperRetarget", int, 20),
    ("PointsPerPellet", int, 1),
    ("ScoreLossPercentage", int, 10),
    ("ScoreStreak", [("MultiplierGrowthFactor", float, 0), ("Max", float, 0), ("ResetGrace", int, 0)], None),
    ("Zookeepers", [("SpawnInterval", INTERVAL, None), ("Max", int, 0)], None),
    (
        "PowerUps",
        [
            ("SpawnInterval", INTERVAL, None),
            ("DistanceFromPlayers", int, 0),
            ("DistanceFromOtherPowerUps", int, 0),
            ("Types", "types", None),
        ],
        None,
    ),
    (
        "Obstacles",
        [
            ("SpawnInterval", INTERVAL, None),
            ("DistanceFromPlayers", int, 0),
            ("DistanceFromPlayerSpawnPoints", int, 0),
            ("DistanceFromOtherObstacles", int, 0),
        ],
        None,
    ),
    ("PelletRespawn", [("SpawnInterval", INTERVAL, None)], None),
    ("Seed", int, None),
]


def _lookup(config: dict, key: str):
    """.NET configuration keys are case-insensitive."""
    for name, value in config.items():
        if name.lower() == key.lower():
            return value
    return None


def _number(kind, value):
    if kind is str:
        return str(value)
    number = float(value)
    if kind is int:
        if not number.is_integer():
            raise ValueError(f"{value!r} is not an integer")
        return int(number)
    # System.Text.Json writes a double without a fractional part as an integer ("StdDev": 5).
    return int(number) if number.is_integer() else number


def _bind(schema, config: dict) -> dict:
    out: dict = {}
    for key, kind, default in schema:
        value = _lookup(config, key) if isinstance(config, dict) else None
        if kind == "types":
            types = value if isinstance(value, dict) else {}
            # The binder fills a dictionary in configuration-key order: case-insensitive, sorted.
            out[key] = {name: _bind(POWER_UP, types[name]) for name in sorted(types, key=str.lower)}
        elif isinstance(kind, list):
            out[key] = _bind(kind, value if isinstance(value, dict) else {})
        else:
            out[key] = default if value is None else _number(kind, value)
    return out


def effective_settings(record: dict, run: dict, players: int) -> dict | None:
    """The GameSettings the engine ran with: its appsettings.json plus the overrides that
    scripts/engine_match.py (engine_env) sets in the environment, bound like .NET binds them and
    shaped like the oracle's settings object. None if the engine's settings file is missing."""
    try:
        config = json.loads(ENGINE_SETTINGS.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    section = dict(_lookup(config, "GameSettings") or {})
    overrides = {
        "TickDuration": record.get("tick_ms"),
        "MaxTicks": record.get("max_ticks"),
        "StartGameTimeout": int(players * argv_value(run, "--start-timeout", 60.0) + 120),
        "WorldMap": record.get("map"),
        "Seed": record.get("seed"),
    }
    if players != 4:
        overrides["NumberOfBots"] = players
    for key, value in overrides.items():
        if value is not None:
            section = {k: v for k, v in section.items() if k.lower() != key.lower()}
            section[key] = value
    try:
        settings = _bind(GAME_SETTINGS, section)
    except (TypeError, ValueError):
        return None
    settings["power_up_types_order"] = list(settings["PowerUps"]["Types"])
    return settings


# --------------------------------------------------------------------------- the engine's full log


def read_full_log(path: Path):
    """Yields the GameState objects of gameLogs.log.gz, one per line."""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as lines:
            for number, text in enumerate(lines, 1):
                text = text.lstrip("\ufeff").strip()
                if not text:
                    continue
                try:
                    yield json.loads(text)
                except json.JSONDecodeError as error:
                    raise ConvertError(f"{path}:{number}: not JSON ({error})") from None
    except (EOFError, gzip.BadGzipFile) as error:
        raise ConvertError(f"{path}: truncated or not gzip ({error}); is the game still running?", "log truncated") from None


def integral(value):
    """The engine's doubles (ActivePowerUp.Value) hold integers; write them like the oracle does."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


def convert_game(game_dir: Path, record: dict, run: dict) -> tuple[dict, list[dict]]:
    """Returns (header, states) of one game; see the module docstring."""
    log_path = game_dir / "logs" / "gameLogs.log.gz"
    if not log_path.is_file():
        raise ConvertError(f"{log_path} is missing (the batch ran without --full-logs?)", "no full log")
    seats = sorted(record["players"], key=lambda entry: entry["seat"])
    count = len(seats)
    by_token = {str(entry.get("token", "")).lower(): entry["seat"] for entry in seats}

    states: list[dict] = []
    keeper_index: dict[str, int] = {}
    keepers_info: list[dict] = []
    width = height = 0
    seat_of: dict[str, int] = {}
    animal_order: list[int] = []  # seats in the engine's enumeration order of its animals
    first_time = last_time = None
    for line_number, game_state in enumerate(read_full_log(log_path), 1):
        where = f"{log_path}: line {line_number}"
        tick = int(game_state["Tick"]) - 1

        cells = game_state["Cells"]
        if not states:
            width = max(cell["X"] for cell in cells) + 1
            height = max(cell["Y"] for cell in cells) + 1
            # GameState.Cells is World.Cells[x, y] flattened: x outer, y inner.
            for index, cell in enumerate(cells):
                if cell["X"] != index // height or cell["Y"] != index % height:
                    raise ConvertError(f"{where}: cells are not in x-major order at index {index}")
        if (
            len(cells) != width * height
            or (cells[0]["X"], cells[0]["Y"]) != (0, 0)
            or (cells[-1]["X"], cells[-1]["Y"]) != (width - 1, height - 1)
        ):
            raise ConvertError(f"{where}: cells are not the {width}x{height} grid of the first line")
        try:
            flat = "".join([DIGITS[cell["Content"]] for cell in cells])
        except (IndexError, TypeError):
            raise ConvertError(f"{where}: a cell content is not an integer 0-15") from None
        rows = [flat[y::height] for y in range(height)]

        animals = game_state["Animals"]
        if not seat_of:
            seat_of = {a["Id"].lower(): by_token[a["Id"].lower()] for a in animals if a["Id"].lower() in by_token}
            if len(seat_of) != count or len(animals) != count:
                raise ConvertError(
                    f"{where}: the animals' GUIDs {[a['Id'] for a in animals]} are not the seats' tokens"
                )
            for a in animals:
                entry = seats[seat_of[a["Id"].lower()]]
                if a["Nickname"] != entry["name"]:
                    raise ConvertError(f"{where}: seat {entry['seat']} is {a['Nickname']!r}, expected {entry['name']!r}")
            animal_order = [seat_of[a["Id"].lower()] for a in animals]
        if [seat_of.get(a["Id"].lower()) for a in animals] != animal_order:
            raise ConvertError(f"{where}: the engine's animal order changed")
        ordered: list[dict | None] = [None] * count
        for a in animals:
            seat = seat_of.get(a["Id"].lower())
            if seat is None:
                raise ConvertError(f"{where}: unknown animal {a['Id']}")
            active = a.get("ActivePowerUp")
            ordered[seat] = {
                "x": a["X"],
                "y": a["Y"],
                "spawn_x": a["SpawnX"],
                "spawn_y": a["SpawnY"],
                "score": a["Score"],
                "captured": a["CapturedCounter"],
                "distance": a["DistanceCovered"],
                "viable": a["IsViable"],
                "held": a.get("HeldPowerUp"),
                "active": None
                if active is None
                else {"type": active["Type"], "ticks": active["TicksRemaining"], "value": integral(active["Value"])},
            }
        if any(animal is None for animal in ordered):
            raise ConvertError(f"{where}: an animal is missing")

        present = []
        for z in game_state["Zookeepers"]:
            index = keeper_index.get(z["Id"])
            if index is None:
                index = keeper_index[z["Id"]] = len(keepers_info)
                keepers_info.append(
                    {"nickname": z.get("Nickname"), "spawn_x": z.get("SpawnX"), "spawn_y": z.get("SpawnY"), "first_tick": tick}
                )
            present.append((index, {"x": z["X"], "y": z["Y"]}))
        present.sort(key=lambda item: item[0])
        if [index for index, _ in present] != list(range(len(present))):
            raise ConvertError(f"{where}: a zookeeper disappeared")

        states.append({"tick": tick, "cells": rows, "animals": ordered, "zookeepers": [z for _, z in present]})
        first_time = first_time or game_state.get("TimeStamp")
        last_time = game_state.get("TimeStamp")

    if not states:
        raise ConvertError(f"{log_path}: no states")

    # The final tick: the engine's result for scores and captures, the rest as one tick before.
    last = states[-1]
    final = {
        "tick": last["tick"] + 1,
        "cells": last["cells"],
        "animals": [dict(animal, score=seats[i]["score"], captured=seats[i]["captured"]) for i, animal in enumerate(last["animals"])],
        "zookeepers": last["zookeepers"],
    }
    states.append(final)

    players = [{"name": spec_name(entry["spec"]), "kind": spec_kind(entry["spec"])} for entry in seats]
    engine = record.get("engine") or {}
    header = {
        "type": "header",
        "seed": record.get("seed"),
        "settings": effective_settings(record, run, count),
        "players": players,
        "source": "engine",
        "engine": {
            "run": game_dir.parent.name,
            "game": record["game"],
            "tick_ms": record.get("tick_ms"),
            "max_ticks": record.get("max_ticks"),
            "map": record.get("map"),
            "ticks": engine.get("ticks"),
            "duty_cycle_overruns": record.get("duty_cycle_overruns"),
            "average_tick_ms": engine.get("average_tick_ms"),
            "longest_tick_ms": engine.get("longest_tick_ms"),
            "pellets_left": engine.get("pellets_left"),
            "id_source": record.get("id_source"),
            # The order the engine iterates its animals in (its ConcurrentDictionary order), as
            # seats; GameOver ranks equal scores in reverse of it.
            "animal_order": animal_order,
            "logged": {"first_tick": states[0]["tick"], "last_tick": last["tick"], "first_at": first_time, "last_at": last_time},
            "players": [
                {
                    "seat": entry["seat"],
                    "spec": entry["spec"],
                    "nickname": entry["name"],
                    "token": entry.get("token"),
                    "placement": entry["placement"],
                    "score": entry["score"],
                    "captured": entry["captured"],
                    "power_ups_used": entry.get("power_ups_used"),
                    "attribution": entry.get("attribution"),
                }
                for entry in seats
            ],
            "zookeepers": keepers_info,
            "final_frame": {
                "tick": final["tick"],
                "copied_from_tick": last["tick"],
                "note": "The engine does not log the state after its last tick. Scores and capture counts in "
                "this frame are the engine's final ranking (results.jsonl); positions, cells and power-ups "
                "repeat the previous frame.",
            },
        },
    }
    return header, states


# --------------------------------------------------------------------------- checks


def engine_placements(scores: list[int], order: list[int]) -> list[int]:
    """Placement per animal the way WorkerService.GameOver ranks: OrderBy(Score).Reverse() over
    the animals in the engine's order, so equal scores rank in reverse of that order."""
    ranked = list(reversed(sorted(order, key=lambda seat: scores[seat])))  # sorted() is stable
    places = [0] * len(scores)
    for place, seat in enumerate(ranked, 1):
        places[seat] = place
    return places


def wrapped_step(x0: int, y0: int, x1: int, y1: int, width: int, height: int) -> int:
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    return min(dx, width - dx) + min(dy, height - dy)


def check_game(header: dict, states: list[dict], record: dict) -> tuple[list[str], dict]:
    """Returns (problems, facts) of a converted game."""
    problems: list[str] = []
    facts: dict = {"frames": len(states), "captures": 0, "wraps": 0, "final_delta": []}
    height, width = len(states[0]["cells"]), len(states[0]["cells"][0])
    seats = sorted(record["players"], key=lambda entry: entry["seat"])
    ticks = [state["tick"] for state in states]
    if ticks != list(range(ticks[0], ticks[0] + len(ticks))) or ticks[0] != 0:
        problems.append(f"ticks are not 0, 1, 2, ...: first {ticks[:3]}, last {ticks[-3:]}")
    engine_ticks = (record.get("engine") or {}).get("ticks")
    if engine_ticks is not None and ticks[-1] != engine_ticks:
        problems.append(f"last tick {ticks[-1]}, the engine reports {engine_ticks} ticks")

    def problem(text: str) -> None:
        if len(problems) < 50:
            problems.append(text)

    last = len(states) - 1  # the result frame
    for f in range(len(states)):
        state = states[f]
        for i, a in enumerate(state["animals"]):
            if state["cells"][a["y"]][a["x"]] == WALL:
                problem(f"tick {state['tick']}: animal {i} on a wall at ({a['x']}, {a['y']})")
        for k, z in enumerate(state["zookeepers"]):
            if state["cells"][z["y"]][z["x"]] == WALL:
                problem(f"tick {state['tick']}: zookeeper {k} on a wall at ({z['x']}, {z['y']})")
        if f == 0:
            continue
        before = states[f - 1]
        for i, (a, b) in enumerate(zip(before["animals"], state["animals"])):
            caught = b["captured"] - a["captured"]
            if caught < 0 or caught > 1:
                problem(f"tick {state['tick']}: animal {i} capture count {a['captured']} -> {b['captured']}")
            if caught == 1:
                facts["captures"] += 1
                if f != last and (b["x"], b["y"]) != (b["spawn_x"], b["spawn_y"]):
                    problem(f"tick {state['tick']}: animal {i} captured but at ({b['x']}, {b['y']}), not in its cage")
            else:
                step = wrapped_step(a["x"], a["y"], b["x"], b["y"], width, height)
                if step > 1:
                    problem(f"tick {state['tick']}: animal {i} jumped ({a['x']}, {a['y']}) -> ({b['x']}, {b['y']})")
                elif step == 1 and abs(b["x"] - a["x"]) + abs(b["y"] - a["y"]) > 1:
                    facts["wraps"] += 1
                if b["score"] < a["score"]:
                    problem(f"tick {state['tick']}: animal {i} lost points without a capture ({a['score']} -> {b['score']})")
        for k, (z0, z1) in enumerate(zip(before["zookeepers"], state["zookeepers"])):
            if wrapped_step(z0["x"], z0["y"], z1["x"], z1["y"], width, height) > 1:
                problem(f"tick {state['tick']}: zookeeper {k} jumped ({z0['x']}, {z0['y']}) -> ({z1['x']}, {z1['y']})")

    # Zookeepers appear on their spawn cell.
    for k, info in enumerate(header["engine"]["zookeepers"]):
        frame = next(f for f, state in enumerate(states) if len(state["zookeepers"]) > k)
        z = states[frame]["zookeepers"][k]
        if (z["x"], z["y"]) != (info["spawn_x"], info["spawn_y"]):
            problem(f"zookeeper {k} first seen at ({z['x']}, {z['y']}), its spawn is ({info['spawn_x']}, {info['spawn_y']})")

    # Active power-ups carry the configured value (a check on the reconstructed settings).
    settings = header.get("settings")
    if settings:
        values = {
            index: settings["PowerUps"]["Types"].get(name, {}).get("Value")
            for index, name in enumerate(["PowerPellet", "ChameleonCloak", "Scavenger", "BigMooseJuice"])
        }
        seen = {(a["active"]["type"], a["active"]["value"]) for s in states for a in s["animals"] if a["active"]}
        for kind, value in sorted(seen):
            if values.get(kind) != value:
                problem(f"an active power-up of type {kind} has value {value}, the settings say {values.get(kind)}")

    # The final frame against the engine's result, and the step into it from the last logged state.
    final, logged = states[-1]["animals"], states[-2]["animals"]
    scores = [a["score"] for a in final]
    places = engine_placements(scores, header["engine"]["animal_order"])
    facts["placements_checked"] = 0
    for i, entry in enumerate(seats):
        if final[i]["score"] != entry["score"] or final[i]["captured"] != entry["captured"]:
            problem(f"animal {i}: final {final[i]['score']} / {final[i]['captured']}, results {entry['score']} / {entry['captured']}")
        if places[i] != entry["placement"]:
            problem(f"animal {i}: placement {places[i]} from the final scores, results {entry['placement']}")
        else:
            facts["placements_checked"] += 1
        if header["players"][i]["name"] != spec_name(entry["spec"]):
            problem(f"animal {i} is named {header['players'][i]['name']!r}, its spec is {entry['spec']}")
        delta = final[i]["score"] - logged[i]["score"]
        facts["final_delta"].append(delta)
        if delta < 0 and final[i]["captured"] == logged[i]["captured"]:
            problem(f"animal {i} lost {-delta} points in the last tick without a capture")
    facts["ties"] = len(set(scores)) < len(scores)
    return problems, facts


# --------------------------------------------------------------------------- output


def write_atomic(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_replay(path: Path, header: dict, states: list[dict]) -> None:
    def write(target: Path) -> None:
        with gzip.open(target, "wt", encoding="utf-8", compresslevel=6) as out:
            out.write(json.dumps(header, separators=(",", ":")) + "\n")
            for state in states[:-1]:
                out.write(json.dumps({"type": "tick", "state": state}, separators=(",", ":")) + "\n")
            line = {"type": "tick", "state": states[-1], "result_frame": True}
            out.write(json.dumps(line, separators=(",", ":")) + "\n")

    write_atomic(path, write)


def page_title(header: dict) -> str:
    names = " vs ".join(player["name"] for player in header["players"])
    return f"{names} \u2014 real engine, game {header['engine']['game']}"


def write_page(build, path: Path, header: dict, states: list[dict]) -> None:
    data = build.build_data(header, states, [None] * len(states), page_title(header))
    page = build.render_html(data)
    write_atomic(path, lambda target: target.write_text(page, encoding="utf-8"))


def game_name(record: dict) -> str:
    return f"g{int(record['game']):03d}_seed{record['seed']}"


def fmt(number) -> str:
    return "\u2013" if number is None else f"{number:,}"


ORDINAL = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}

INDEX_CSS = """
:root { color-scheme: light; --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink2: #666666;
  --hair: #e7e7e7; --border: rgba(11, 11, 11, 0.10); --wash: rgba(11, 11, 11, 0.05);
  --a0: #338ced; --a1: #e76624; --a2: #00a888; --a3: #6a4ce2; --critical: #dc3c3d; --link: #1f6fc5; }
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) { color-scheme: dark; --page: #0b0b0b; --surface: #191919;
    --ink: #efefef; --ink2: #9c9c9c; --hair: #303030; --border: rgba(255, 255, 255, 0.10);
    --wash: rgba(255, 255, 255, 0.07); --link: #6cb0f5; }
}
:root[data-theme="dark"] { color-scheme: dark; --page: #0b0b0b; --surface: #191919; --ink: #efefef;
  --ink2: #9c9c9c; --hair: #303030; --border: rgba(255, 255, 255, 0.10);
  --wash: rgba(255, 255, 255, 0.07); --link: #6cb0f5; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font: 13px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 18px 20px 40px; }
header { display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 14px; margin-bottom: 4px; }
h1 { margin: 0; font-size: 17px; font-weight: 600; }
h2 { margin: 22px 0 8px; font-size: 14px; font-weight: 600; }
p { margin: 6px 0; }
.quiet { color: var(--ink2); }
button { margin-left: auto; font: inherit; color: var(--ink); background: var(--surface);
  border: 1px solid var(--border); border-radius: 6px; padding: 3px 10px; cursor: pointer; }
button:hover { background: var(--wash); }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { padding: 6px 10px; text-align: right; white-space: nowrap; border-bottom: 1px solid var(--hair); }
th { font-weight: 600; color: var(--ink2); font-size: 12px; }
tr:last-child td { border-bottom: none; }
tbody tr:hover td { background: var(--wash); }
.left { text-align: left; }
.bot { font-weight: 600; }
.win { font-weight: 700; }
.first { font-weight: 700; }
.seat { display: inline-block; width: 17px; height: 17px; border-radius: 50%; color: #ffffff;
  font-size: 11px; font-weight: 700; line-height: 17px; text-align: center; margin-right: 6px;
  vertical-align: -3px; }
.s0 { background: var(--a0); } .s1 { background: var(--a1); } .s2 { background: var(--a2); }
.s3 { background: var(--a3); }
.place { display: inline-block; min-width: 2.6em; text-align: left; color: var(--ink2); }
.first .place { color: var(--ink); }
.bad { color: var(--critical); }
a { color: var(--link); text-decoration: none; }
a:hover { text-decoration: underline; }
footer { margin-top: 18px; color: var(--ink2); font-size: 12px; max-width: 100ch; }
"""

INDEX_JS = """
(function () {
  var root = document.documentElement, button = document.getElementById("theme");
  var modes = ["auto", "light", "dark"];
  function apply(mode) {
    if (mode === "auto") root.removeAttribute("data-theme"); else root.setAttribute("data-theme", mode);
    button.textContent = "Theme: " + mode;
    var links = document.querySelectorAll("a[data-game]");
    for (var i = 0; i < links.length; i++) {
      links[i].href = links[i].getAttribute("data-game") + (mode === "auto" ? "" : "#theme=" + mode);
    }
  }
  var match = /theme=(light|dark)/.exec(location.hash);
  var mode = match ? match[1] : "auto";
  apply(mode);
  button.addEventListener("click", function () {
    mode = modes[(modes.indexOf(mode) + 1) % modes.length];
    apply(mode);
    history.replaceState(null, "", mode === "auto" ? location.pathname : "#theme=" + mode);
  });
})();
"""


def seat_chip(seat: int) -> str:
    return f'<span class="seat s{seat % 4}" title="seat {seat}: animal {seat} in the game page">{seat}</span>'


def write_index(path: Path, run_name: str, run: dict, records: dict[int, dict], pages: dict[int, str], notes: dict[int, str]) -> None:
    """A table of the run's games, linking to the pages."""
    specs = [p["spec"] for p in run.get("players", [])] or sorted(
        {entry["spec"] for record in records.values() for entry in record["players"]}
    )
    names = [spec_name(spec) for spec in specs]
    games = [records[game] for game in sorted(records)]
    finished = [record for record in games if record.get("ok")]
    # One column per bot when every bot has exactly one seat in every game, else one per seat.
    per_bot = len(set(names)) == len(names) and all(
        sorted(spec_name(entry["spec"]) for entry in record["players"]) == sorted(names) for record in finished
    )
    seats_n = max((len(record["players"]) for record in games), default=0)

    out: list[str] = []
    esc = html.escape
    started = str(run.get("started", "")).replace("T", " ")
    first = finished[0] if finished else (games[0] if games else {})
    expected = len(run.get("seeds", [])) or len(games)
    out.append("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">")
    out.append('<meta name="viewport" content="width=device-width, initial-scale=1">')
    out.append('<meta name="color-scheme" content="light dark">')
    out.append(f"<title>{esc(run_name)}: real-engine games</title>\n<style>{INDEX_CSS}</style>\n</head>\n<body>\n<main>")
    out.append(f'<header><h1>{esc(run_name)}</h1><span class="quiet">real engine (unmodified Zooscape.dll)</span>')
    out.append('<button type="button" id="theme" title="Colours: follow the system, light, or dark">Theme: auto</button></header>')
    bits = [f"{len(finished)} of {expected} games finished"]
    if first:
        bits.append(f"{first.get('tick_ms')} ms ticks, {fmt(first.get('max_ticks'))} ticks")
    if "--rotate-seats" in (run.get("argv") or []):
        bits.append("seats rotated every game")
    elif "--shuffle-seats" in (run.get("argv") or []):
        bits.append("seats shuffled every game")
    if started:
        bits.append(f"started {esc(started)}")
    summary = " \u00b7 ".join(bits)
    out.append(f'<p class="quiet">{summary}. Players: {esc(", ".join(names))}.</p>')

    if finished:
        out.append("<h2>Per bot</h2>")
        out.append('<div class="card"><table><thead><tr><th class="left">Bot</th><th>Seat-games</th><th>Wins</th>')
        out.append("<th>Mean place</th><th>1st / 2nd / 3rd / 4th</th><th>Mean score</th><th>Captured per game</th>")
        out.append("<th>Power-ups used per game</th></tr></thead><tbody>")
        stats = []
        for spec in dict.fromkeys(specs):
            entries = [e for record in finished for e in record["players"] if e["spec"] == spec]
            if not entries:
                continue
            n = len(entries)
            counts = [sum(1 for e in entries if e["placement"] == place) for place in range(1, seats_n + 1)]
            stats.append(
                (
                    sum(e["placement"] for e in entries) / n,
                    spec,
                    n,
                    counts,
                    sum(e["score"] for e in entries) / n,
                    sum(e["captured"] for e in entries) / n,
                    sum(e.get("power_ups_used") or 0 for e in entries) / n,
                )
            )
        for mean_place, spec, n, counts, score, captured, used in sorted(stats):
            out.append(
                f'<tr><td class="left bot">{esc(spec_name(spec))}</td><td>{n}</td><td>{counts[0]}</td>'
                f"<td>{mean_place:.2f}</td><td>{' / '.join(map(str, counts))}</td><td>{fmt(round(score))}</td>"
                f"<td>{captured:.2f}</td><td>{used:.2f}</td></tr>"
            )
        out.append("</tbody></table></div>")

    out.append("<h2>Games</h2>")
    out.append('<div class="card"><table><thead><tr><th class="left">Game</th><th>Seed</th>')
    if per_bot:
        out.extend(f'<th class="left">{esc(name)}</th>' for name in names)
    else:
        out.extend(f'<th class="left">Seat {seat}</th>' for seat in range(seats_n))
    out.append('<th class="left">Winner</th><th>Margin</th><th class="left">Replay</th></tr></thead><tbody>')
    for record in games:
        game = int(record["game"])
        out.append(f'<tr><td class="left">{game}</td><td>{esc(str(record.get("seed")))}</td>')
        if not record.get("ok"):
            error = str(record.get("error", "failed")).splitlines()[0]
            span = (len(names) if per_bot else seats_n) + 3
            out.append(f'<td class="left bad" colspan="{span}">failed: {esc(error)}</td></tr>')
            continue
        entries = sorted(record["players"], key=lambda e: e["seat"])
        if per_bot:
            columns = [next(e for e in entries if spec_name(e["spec"]) == name) for name in names]
        else:
            columns = entries
        for e in columns:
            label = "" if per_bot else f'<span class="bot">{esc(spec_name(e["spec"]))}</span> '
            css = ' class="left first"' if e["placement"] == 1 else ' class="left"'
            out.append(
                f"<td{css}>{seat_chip(e['seat'])}{label}<span class=\"place\">{ORDINAL.get(e['placement'], e['placement'])}</span>"
                f"{fmt(e['score'])}</td>"
            )
        ranked = sorted(entries, key=lambda e: e["placement"])
        winner = ranked[0]
        margin = winner["score"] - ranked[1]["score"] if len(ranked) > 1 else None
        out.append(f'<td class="left win">{esc(spec_name(winner["spec"]))}</td><td>{"+" + fmt(margin) if margin is not None else ""}</td>')
        if game in pages:
            target = esc(pages[game])
            warning = f' <span class="bad">{esc(notes[game])}</span>' if game in notes else ""
            out.append(f'<td class="left"><a data-game="{target}" href="{target}">watch</a>{warning}</td></tr>')
        else:
            out.append(f'<td class="left quiet">{esc(notes.get(game, "no replay"))}</td></tr>')
    out.append("</tbody></table></div>")
    out.append(
        "<footer>Placement and score are the engine's final ranking, attributed to the seats by token. "
        "The coloured disc is the bot's seat, which is its animal number and colour in the game page. "
        "The pages are rebuilt from the engine's full log: they show what the engine sent the bots each tick, "
        "without streaks or zookeeper targets, which the engine does not publish, and the last tick shows "
        "the final scores with the positions of the tick before (the engine logs no board after its last tick).</footer>"
    )
    out.append(f"</main>\n<script>{INDEX_JS}</script>\n</body>\n</html>\n")
    page = "\n".join(out)
    write_atomic(path, lambda target: target.write_text(page, encoding="utf-8"))


# --------------------------------------------------------------------------- main


def describe_checks(name: str, checks: dict) -> str:
    facts, problems = checks["facts"], checks["problems"]
    deltas = " ".join(f"{d:+,}" for d in facts["final_delta"])
    report = (
        f"{name}: {facts['frames']} frames (ticks 0-{facts['frames'] - 1}), {facts['captures']} captures, "
        f"{facts['wraps']} edge wraps, points in the last tick {deltas}, placements from the final scores = "
        f"results.jsonl for {facts['placements_checked']} of {len(facts['final_delta'])}"
        f"{' (with tied scores)' if facts['ties'] else ''}, {len(problems)} problems"
    )
    return report + "".join(f"\n  PROBLEM {text}" for text in problems)


def stored_checks(replay_path: Path) -> dict | None:
    """The checks a previous run stored in a replay's header, if any."""
    try:
        with gzip.open(replay_path, "rt", encoding="utf-8") as lines:
            checks = json.loads(lines.readline())["engine"]["checks"]
    except (OSError, EOFError, ValueError, KeyError, TypeError):
        return None
    return checks if isinstance(checks, dict) and "facts" in checks else None


def process_game(build, game_dir: Path, record: dict, run: dict, out_dir: Path, args) -> tuple[str | None, bool, str]:
    """Converts one game. Returns (page file name or None, ok, report)."""
    name = game_name(record)
    replay_path = out_dir / "replays" / f"{name}.replay.jsonl.gz"
    html_path = out_dir / "html" / f"{name}.html"
    log_path = game_dir / "logs" / "gameLogs.log.gz"
    page = html_path.name if not args.no_html else None
    if (
        not args.force
        and replay_path.is_file()
        and (args.no_html or html_path.is_file())
        and log_path.is_file()
        and replay_path.stat().st_mtime >= log_path.stat().st_mtime
        and (checks := stored_checks(replay_path)) is not None
    ):
        return page, not checks["problems"], describe_checks(name, checks) + " (up to date, checked when written)"
    started = time.perf_counter()
    header, states = convert_game(game_dir, record, run)
    problems, facts = check_game(header, states, record)
    # The replay keeps its own check results, so that a later run can report them unchanged.
    header["engine"]["checks"] = {"problems": problems, "facts": facts}
    write_replay(replay_path, header, states)
    if not args.no_html:
        write_page(build, html_path, header, states)
    report = describe_checks(name, header["engine"]["checks"])
    return page, not problems, report + f" ({time.perf_counter() - started:.1f} s)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("path", type=Path, help="a run directory of scripts/engine_match.py, or one game_NNN directory in it")
    parser.add_argument("--out", type=Path, help="write replays/ and html/ here instead of into the run directory")
    parser.add_argument("--force", action="store_true", help="convert games whose replay is already up to date too")
    parser.add_argument("--no-html", action="store_true", help="write only the replay files")
    parser.add_argument("--quiet", action="store_true", help="print only problems and the output paths")
    args = parser.parse_args()

    path = args.path.resolve()
    single = GAME_DIR_RE.match(path.name)
    run_dir = path.parent if single else path
    if not (run_dir / "results.jsonl").is_file():
        parser.error(f"{run_dir} has no results.jsonl; give a run directory of engine_match.py or a game_NNN in it")
    out_dir = (args.out or run_dir).resolve()
    run = load_run(run_dir)
    try:
        records = load_results(run_dir)
        build = load_build_module()
    except ConvertError as error:
        print(f"record_engine: {error}", file=sys.stderr)
        return 2

    if single:
        game = int(single.group(1))
        if game not in records:
            print(f"record_engine: results.jsonl has no line for game {game} (not finished yet?)", file=sys.stderr)
            return 2
        wanted = [game]
    else:
        wanted = sorted(records)

    pages: dict[int, str] = {}
    notes: dict[int, str] = {}
    all_ok = True
    for game in wanted:
        record = records[game]
        if not record.get("ok"):
            notes[game] = "game failed"
            if not args.quiet:
                print(f"{game_name(record)}: skipped, the game failed")
            continue
        try:
            page, ok, report = process_game(build, run_dir / f"game_{game:03d}", record, run, out_dir, args)
        except (ConvertError, KeyError, TypeError, ValueError) as error:
            # One bad game must not stop the rest of a batch.
            text = str(error) if isinstance(error, ConvertError) else f"unexpected log content ({error!r})"
            notes[game] = "no replay: " + (error.short if isinstance(error, ConvertError) else "conversion failed")
            print(f"{game_name(record)}: not converted: {text}", file=sys.stderr)
            all_ok = False
            continue
        all_ok &= ok
        if page:
            pages[game] = page
        if not ok:
            notes[game] = "the conversion checks found problems"
        if not args.quiet or not ok:
            print(report)

    if not single and not args.no_html:
        index = out_dir / "html" / "index.html"
        write_index(index, run_dir.name, run, records, pages, notes)
        print(index)
    elif single and not args.no_html and wanted[0] in pages:
        print(out_dir / "html" / pages[wanted[0]])
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
