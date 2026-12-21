#!/usr/bin/env python3
"""Build ONE self-contained HTML page that plays back a Zooscape replay file.

    python3 src/zsa0/viewer/build.py <replay file> -o <out.html> [--title T]

The replay format is docs/REPLAY_FORMAT.md (JSON lines, optionally gzip-compressed). The page
has no external dependencies and makes no network requests: viewer.css, viewer.js and the replay
data are inlined into template.html. Standard library only. Prints the output path.

The data is embedded column-wise instead of as one state per tick: cell grids as the first grid
plus per-tick changes, every other field as one column over time in whichever of four encodings
is shortest (see encode_column). A 2000-tick game shrinks from about 9 MB of JSON to a few
hundred kB this way, with no decompression code needed in the page.
"""

from __future__ import annotations

import argparse
import gzip
import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Fields of the STATE object (docs/ORACLE_PROTOCOL.md). Only the REQUIRED ones must be present.
ANIMAL_REQUIRED = ["x", "y", "score", "captured", "spawn_x", "spawn_y"]  # plus held, active
ANIMAL_OPTIONAL = [
    "dir", "distance", "viable", "ticks_on_spawn", "streak_mult", "streak_missed",
    "power_ups_used", "last_cmd", "has_first_cmd",
]  # plus queue
ZOOKEEPER_REQUIRED = ["x", "y"]
ZOOKEEPER_OPTIONAL = ["dir", "target", "ticks_since_target"]
GLOBAL_OPTIONAL = ["ticks_until_powerup", "ticks_until_obstacle", "ticks_until_zookeeper", "rng_calls"]

POWER_PELLET_CELL = 5
NOTE_LIMIT = 400


class ReplayError(Exception):
    pass


def read_replay(path: Path) -> tuple[dict, list[dict], list[dict | None]]:
    """Returns (header, states, notes). Gzip is detected by content, not by file name."""
    with open(path, "rb") as probe:
        compressed = probe.read(2) == b"\x1f\x8b"
    opener = gzip.open if compressed else open
    header: dict = {}
    states: list[dict] = []
    notes: list[dict | None] = []
    with opener(path, "rt", encoding="utf-8") as lines:
        for number, text in enumerate(lines, 1):
            if not text.strip():
                continue
            try:
                line = json.loads(text)
            except json.JSONDecodeError as error:
                raise ReplayError(f"{path}:{number}: not JSON ({error})") from None
            kind = line.get("type") if isinstance(line, dict) else None
            if kind == "header":
                header = line
            elif kind == "tick":
                if not isinstance(line.get("state"), dict):
                    raise ReplayError(f"{path}:{number}: tick line without a state object")
                states.append(line["state"])
                note = line.get("note")
                notes.append(note if isinstance(note, dict) else None)
            # Any other line type is ignored, like unknown keys.
    if not states:
        raise ReplayError(f"{path}: no tick lines")
    return header, states, notes


def to_scalar(value):
    """Booleans become 0/1 so that the columns stay short and uniformly typed."""
    return int(value) if isinstance(value, bool) else value


def encode_column(values: list) -> list | None:
    """Encodes one value per frame as [kind, offset, data]; None if the column is all null.

    The first `offset` frames are null (a zookeeper that spawns later), then:
      "v"  data = the values
      "r"  data = value, count, value, count, ...            (run lengths)
      "d"  data = first, then differences                     (integers only)
      "q"  data = first, then difference, count, ...          (run lengths of differences)
    The shortest JSON wins; viewer.js decodes all four.
    """
    offset = 0
    while offset < len(values) and values[offset] is None:
        offset += 1
    body = values[offset:]
    if not body:
        return None

    def runs(items):
        out: list = []
        for item in items:
            # type() too: 1 == 1.0 == True in Python, but the runs must not merge them.
            if out and out[-2] == item and type(out[-2]) is type(item):
                out[-1] += 1
            else:
                out += [item, 1]
        return out

    candidates = [("v", body), ("r", runs(body))]
    if all(type(value) is int for value in body):
        differences = [b - a for a, b in zip(body, body[1:])]
        candidates.append(("d", [body[0], *differences]))
        candidates.append(("q", [body[0], *runs(differences)]))
    kind, data = min(candidates, key=lambda c: len(json.dumps(c[1], separators=(",", ":"))))
    return [kind, offset, data]


def cell_value(char: str, where: str) -> int:
    try:
        value = int(char, 16)
    except ValueError:
        raise ReplayError(f"{where}: cell character {char!r} is not a cell content digit") from None
    return value


def encode_cells(states: list[dict]) -> tuple[int, int, list[str], list[list[int]]]:
    """Returns (width, height, first grid, changes). changes[i] turns frame i into frame i + 1;
    each entry is (y * width + x) * 16 + new content."""
    base = states[0].get("cells")
    if not base or not all(isinstance(row, str) and len(row) == len(base[0]) for row in base):
        raise ReplayError("tick line 1: cells must be a non-empty list of equally long strings")
    height, width = len(base), len(base[0])
    for row in base:
        for char in row:
            cell_value(char, "tick line 1")
    changes = []
    previous = base
    for number, state in enumerate(states[1:], 2):
        cells = state.get("cells")
        if not cells or len(cells) != height or any(len(row) != width for row in cells):
            raise ReplayError(f"tick line {number}: cells is not {width}x{height} like the first tick")
        changed = []
        for y, (old, new) in enumerate(zip(previous, cells)):
            if old == new:
                continue
            for x in range(width):
                if old[x] != new[x]:
                    changed.append((y * width + x) * 16 + cell_value(new[x], f"tick line {number}"))
        changes.append(changed)
        previous = cells
    return width, height, list(base), changes


def required(obj: dict, key: str, where: str):
    if key not in obj:
        raise ReplayError(f"{where}: required key {key!r} is missing")
    return obj[key]


def animal_columns(states: list[dict], count: int) -> list[dict]:
    """One dict of raw (not yet encoded) columns per animal."""
    animals = []
    for index in range(count):
        columns: dict[str, list] = {}
        rows = [state["animals"][index] for state in states]
        for key in ANIMAL_REQUIRED:
            columns[key] = [required(row, key, f"tick line {n}: animal {index}") for n, row in enumerate(rows, 1)]
        columns["held"] = [row.get("held") for row in rows]
        active = [row.get("active") or {} for row in rows]
        columns["at"] = [a.get("type") for a in active]
        columns["ak"] = [a.get("ticks") for a in active]
        columns["av"] = [a.get("value") for a in active]
        # The engine applies a power-up's effect once more in the tick in which it expires:
        # the effect is processed first, then TicksRemaining drops to 0 and `active` becomes
        # null. `effect`/`effect_value` say what was in force in each frame, including that one.
        columns["effect"] = list(columns["at"])
        columns["effect_value"] = list(columns["av"])
        for f in range(1, len(rows)):
            expired = columns["at"][f] is None and columns["at"][f - 1] is not None
            if expired and (columns["ak"][f - 1] or 0) <= 1:
                columns["effect"][f] = columns["at"][f - 1]
                columns["effect_value"][f] = columns["av"][f - 1]
        for key in ANIMAL_OPTIONAL:
            columns[key] = [to_scalar(row.get(key)) for row in rows]
        # Pending commands as a digit string ("" = empty queue), null when the key is absent.
        columns["queue"] = [
            "".join(str(action) for action in row["queue"]) if isinstance(row.get("queue"), list) else None
            for row in rows
        ]
        animals.append(columns)
    return animals


def zookeeper_columns(states: list[dict]) -> list[dict]:
    count = max(len(state.get("zookeepers", [])) for state in states)
    keepers = []
    for index in range(count):
        rows = [
            state["zookeepers"][index] if index < len(state.get("zookeepers", [])) else None
            for state in states
        ]
        columns = {}
        for key in ZOOKEEPER_REQUIRED:
            columns[key] = [
                None if row is None else required(row, key, f"tick line {n}: zookeeper {index}")
                for n, row in enumerate(rows, 1)
            ]
        for key in ZOOKEEPER_OPTIONAL:
            columns[key] = [None if row is None else to_scalar(row.get(key)) for row in rows]
        keepers.append(columns)
    return keepers


def find_events(states: list[dict], animals: list[dict], keepers: list[dict]) -> list[list]:
    """Things worth a marker on the timeline, as [frame, kind, ...] sorted by frame:

      [f, "cap", animal, x, y]        captured in frame f; (x, y) is where it stood one frame before
      [f, "pick", animal, type]       picked up a power-up (type 0 = ate a power pellet)
      [f, "use", animal, type, last]  activated a power-up; `last` = last frame its effect applies
      [f, "zk", zookeeper]            a zookeeper appeared
    """
    events: list[list] = []
    frames = len(states)
    for index, cols in enumerate(animals):
        used = cols["power_ups_used"]

        def activated_in(f: int, cols=cols, used=used) -> bool:
            if used[f] is not None and used[f - 1] is not None:
                return used[f] > used[f - 1]
            # Without the engine's counter: a power-up appeared, changed, or was re-armed.
            return cols["at"][f] is not None and (
                cols["at"][f] != cols["at"][f - 1] or (cols["ak"][f] or 0) > (cols["ak"][f - 1] or 0)
            )

        for f in range(1, frames):
            if cols["captured"][f] > cols["captured"][f - 1]:
                events.append([f, "cap", index, cols["x"][f - 1], cols["y"][f - 1]])

            activated = activated_in(f)
            if activated:
                kind = cols["at"][f] if cols["at"][f] is not None else cols["held"][f - 1]
                last = f
                while last + 1 < frames and cols["effect"][last + 1] == kind and not activated_in(last + 1):
                    last += 1
                events.append([f, "use", index, kind, last])

            held, before = cols["held"][f], cols["held"][f - 1]
            if held is not None and (before is None or held != before or activated):
                events.append([f, "pick", index, held])

            # A power pellet is scored on the spot: the cell under the animal was one and is not now.
            x, y = cols["x"][f], cols["y"][f]
            if (
                cell_value(states[f - 1]["cells"][y][x], "cells") == POWER_PELLET_CELL
                and cell_value(states[f]["cells"][y][x], "cells") != POWER_PELLET_CELL
                and cols["score"][f] > cols["score"][f - 1]
            ):
                events.append([f, "pick", index, 0])
    for index, cols in enumerate(keepers):
        for f in range(1, frames):
            if cols["x"][f] is not None and cols["x"][f - 1] is None:
                events.append([f, "zk", index])
    events.sort(key=lambda event: (event[0], event[1], event[2]))
    return events


def build_data(header: dict, states: list[dict], notes: list[dict | None], title: str) -> dict:
    for number, state in enumerate(states, 1):
        for key in ("tick", "cells", "animals", "zookeepers"):
            required(state, key, f"tick line {number}")
    count = len(states[0]["animals"])
    if any(len(state["animals"]) != count for state in states):
        raise ReplayError("the number of animals changes during the replay")

    width, height, base, changes = encode_cells(states)
    animals = animal_columns(states, count)
    keepers = zookeeper_columns(states)
    events = find_events(states, animals, keepers)

    def encode_all(columns: dict) -> dict:
        encoded = {key: encode_column(values) for key, values in columns.items()}
        return {key: value for key, value in encoded.items() if value is not None}

    globals_ = {key: [state.get(key) for state in states] for key in GLOBAL_OPTIONAL}
    globals_["respawn_cells"] = [
        sum(len(entry[1]) for entry in state["respawn"]) if isinstance(state.get("respawn"), list) else None
        for state in states
    ]

    def note_of(note: dict | None, index: int):
        text = None if note is None else note.get(str(index))
        if text is None:
            return None
        text = str(text)
        return text if len(text) <= NOTE_LIMIT else text[: NOTE_LIMIT - 1] + "\u2026"

    note_columns = [encode_column([note_of(note, index) for note in notes]) for index in range(count)]

    players = header.get("players")
    return {
        "v": 1,
        "title": title,
        "header": {
            "seed": header.get("seed"),
            "source": header.get("source"),
            "settings": header.get("settings"),
            "players": players if isinstance(players, list) else None,
        },
        "w": width,
        "h": height,
        "n": len(states),
        "ticks": encode_column([state["tick"] for state in states]),
        "base": base,
        "deltas": changes,
        "animals": [encode_all(columns) for columns in animals],
        "zookeepers": [encode_all(columns) for columns in keepers],
        "globals": encode_all(globals_),
        "notes": note_columns if any(column is not None for column in note_columns) else None,
        "events": events,
    }


def render_html(data: dict) -> str:
    """Inlines CSS, JS and data into the template. The markers are replaced exactly once each."""
    payload = json.dumps(data, separators=(",", ":"))
    # The JSON sits in a <script type="application/json"> element; "<" only ever occurs inside
    # JSON strings, so escaping it keeps any "</script>" or "<!--" in names or notes inert.
    payload = payload.replace("<", "\\u003c")
    page = (HERE / "template.html").read_text(encoding="utf-8")
    parts = {
        "{{TITLE}}": html.escape(data["title"]),
        "/*{{CSS}}*/": (HERE / "viewer.css").read_text(encoding="utf-8"),
        "/*{{JS}}*/": (HERE / "viewer.js").read_text(encoding="utf-8"),
        "{{DATA}}": payload,
    }
    # One pass, so that text inside an inserted part can never be taken for another marker.
    markers = re.compile("|".join(re.escape(marker) for marker in parts))
    return markers.sub(lambda match: parts[match.group(0)], page)


def default_title(path: Path, header: dict) -> str:
    """Who played, e.g. "sisterbottina vs 3× refbot", or the file name when the header has no
    players. The seed is shown next to the title by the page itself."""
    players = header.get("players")
    names = [
        str(player["name"])
        for player in (players if isinstance(players, list) else [])
        if isinstance(player, dict) and player.get("name") is not None
    ]
    if names:
        counts: dict[str, int] = {}
        for name in names:
            counts[name] = counts.get(name, 0) + 1
        return " vs ".join(name if n == 1 else f"{n}\u00d7 {name}" for name, n in counts.items())
    name = path.name
    for suffix in (".gz", ".jsonl", ".replay"):
        name = name.removesuffix(suffix)
    return f"Zooscape replay {name}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("replay", type=Path, help="*.replay.jsonl or *.replay.jsonl.gz")
    parser.add_argument("-o", "--output", type=Path, help="HTML file to write (default: next to the replay)")
    parser.add_argument("--title", help="page title (default: who played, from the header, else the file name)")
    args = parser.parse_args()

    try:
        header, states, notes = read_replay(args.replay)
        data = build_data(header, states, notes, args.title or default_title(args.replay, header))
    except (ReplayError, OSError) as error:
        print(f"build.py: {error}", file=sys.stderr)
        return 2

    output = args.output
    if output is None:
        name = args.replay.name
        for suffix in (".gz", ".jsonl", ".replay"):
            name = name.removesuffix(suffix)
        output = args.replay.with_name(name + ".html")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_html(data), encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
