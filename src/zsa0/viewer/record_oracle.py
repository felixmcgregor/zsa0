#!/usr/bin/env python3
"""Record a sample Zooscape game on the C# oracle (the unmodified engine) as a replay file.

    python3 src/zsa0/viewer/record_oracle.py --seed 42
    python3 src/zsa0/viewer/build.py runs/replays/oracle-seed42.replay.jsonl.gz

The four animals are driven by simple seeded policies defined here (walk to the nearest pellet,
keep away from zookeepers, use held power-ups), so the game looks plausible; they are NOT the bots
this project is about. Standard library only. Format: docs/REPLAY_FORMAT.md.

Replays are written to runs/replays/ and nowhere else.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ORACLE_DLL = REPO / "dotnet" / "out" / "oracle" / "Oracle.dll"
ORACLE_BUILD = REPO / "dotnet" / "Oracle" / "build.sh"
REPLAY_DIR = REPO / "runs" / "replays"

# HUSKY=0 matters: without it a build of the oracle would install git hooks into the EC2025 repo.
ENV = dict(os.environ)
ENV["PATH"] = os.path.expanduser("~/.dotnet") + os.pathsep + ENV.get("PATH", "")
ENV.update(DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1", HUSKY="0")

DELTAS = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}  # Up, Down, Left, Right
USE_ITEM = 5
CLOAK, SCAVENGER, JUICE = 1, 2, 3
POWER_UP_NAMES = {0: "PowerPellet", CLOAK: "ChameleonCloak", SCAVENGER: "Scavenger", JUICE: "BigMooseJuice"}

# keep_away: cells within this Manhattan distance of a zookeeper are not entered;
# wander: chance of a random step; lure: how many extra steps a power-up is worth.
STYLES = {
    "greedy": dict(keep_away=3, wander=0.02, lure=10),
    "cautious": dict(keep_away=5, wander=0.0, lure=6),
    "hunter": dict(keep_away=3, wander=0.03, lure=45),
    "reckless": dict(keep_away=0, wander=0.12, lure=10),
}


class Maze:
    """The static part of the map: where animals can walk, with the engine's edge wrap-around."""

    def __init__(self, cells: list[str]):
        self.h, self.w = len(cells), len(cells[0])
        # Walls and cages (AnimalSpawn) cannot be entered; everything else can.
        walkable = [ch not in "14" for row in cells for ch in row]
        self.steps: list[list[tuple[int, int]]] = []
        for y in range(self.h):
            for x in range(self.w):
                out = []
                for action, (dx, dy) in DELTAS.items():
                    target = ((y + dy) % self.h) * self.w + (x + dx) % self.w
                    if walkable[target]:
                        out.append((action, target))
                self.steps.append(out)


class PolicyBot:
    def __init__(self, index: int, style: str, maze: Maze, scavenger_reach: int, seed: int):
        self.index = index
        self.style = style
        self.params = STYLES[style]
        self.maze = maze
        self.scavenger_reach = scavenger_reach
        self.random = random.Random(seed)
        self.held_for = 0

    def act(self, state: dict) -> tuple[int | None, str]:
        """Returns (action or None, debug note) for the state just received."""
        me = state["animals"][self.index]
        cells = state["cells"]
        maze, rnd = self.maze, self.random
        x, y = me["x"], me["y"]
        here = y * maze.w + x
        keepers = [(z["x"], z["y"]) for z in state["zookeepers"]]
        keeper_distance = min((abs(x - zx) + abs(y - zy) for zx, zy in keepers), default=99)

        self.held_for = self.held_for + 1 if me["held"] is not None else 0
        if me["held"] is not None and me["active"] is None:
            reason = self.want_to_use(me["held"], cells, x, y, keeper_distance)
            if reason:
                return USE_ITEM, f"use {POWER_UP_NAMES[me['held']]}: {reason}"

        moves = maze.steps[here]
        if not moves:
            return None, "boxed in"
        if rnd.random() < self.params["wander"]:
            return rnd.choice(moves)[0], "wander"

        # A cloaked animal is not chased, but stepping onto a zookeeper still gets it captured.
        cloaked = me["active"] is not None and me["active"]["type"] == CLOAK and me["active"]["ticks"] > 1
        keep_away = min(1, self.params["keep_away"]) if cloaked else self.params["keep_away"]
        danger = set()
        if keep_away > 0:  # 0 = reckless: walks straight through zookeepers
            for zx, zy in keepers:
                for dy in range(-keep_away, keep_away + 1):
                    reach = keep_away - abs(dy)
                    for dx in range(-reach, reach + 1):
                        if 0 <= zx + dx < maze.w and 0 <= zy + dy < maze.h:
                            danger.add((zy + dy) * maze.w + zx + dx)

        # Breadth-first search over safe cells; first[c] is the first step of a shortest path to c.
        distance = {here: 0}
        first: dict[int, int] = {}
        frontier = [here]
        for cell in frontier:
            for action, target in maze.steps[cell]:
                if target in distance or target in danger:
                    continue
                distance[target] = distance[cell] + 1
                first[target] = first.get(cell, action)
                frontier.append(target)

        best = None
        lure = self.params["lure"]
        for cell in frontier[1:]:
            content = cells[cell // maze.w][cell % maze.w]
            if content == "2":
                cost = distance[cell]
            elif content == "5" or (content in "678" and me["held"] is None):
                cost = distance[cell] - lure
            else:
                continue
            cost += rnd.random() * 0.5  # seeded tie-break between equally near targets
            if best is None or cost < best[0]:
                best = (cost, cell, content)
        if best is not None:
            _, cell, content = best
            what = "pellet" if content == "2" else "power-up"
            return first[cell], f"{what} ({cell % maze.w},{cell // maze.w}) d={distance[cell]}"

        # Nothing safe to go for: step to wherever the nearest zookeeper is farthest away.
        def safety(move):
            mx, my = move[1] % maze.w, move[1] // maze.w
            return min((abs(mx - zx) + abs(my - zy) for zx, zy in keepers), default=99)

        action, _ = max(moves, key=lambda move: (safety(move), rnd.random()))
        return action, f"flee, zookeeper d={keeper_distance}"

    def want_to_use(self, held: int, cells: list[str], x: int, y: int, keeper_distance: int) -> str:
        if self.style == "reckless":
            return "why not" if self.random.random() < 0.05 else ""
        if held == SCAVENGER:
            # The engine scores every pellet in a box clipped at the map edges, every tick.
            reach = self.scavenger_reach
            rows = cells[max(0, y - reach): y + reach + 1]
            pellets = sum(row[max(0, x - reach): x + reach + 1].count("2") for row in rows)
            if pellets >= 28 or (self.held_for > 25 and pellets >= 15) or self.held_for > 60:
                return f"{pellets} pellets in reach"
        elif held == JUICE:
            near = sum(row[max(0, x - 2): x + 3].count("2") for row in cells[max(0, y - 2): y + 3])
            if near >= 5 or self.held_for > 40:
                return f"{near} pellets close by"
        elif held == CLOAK:
            if keeper_distance <= 5 or self.held_for > 80:
                return f"zookeeper d={keeper_distance}"
        return ""


def record(args) -> Path:
    if not args.oracle.exists():
        print(f"{args.oracle} is missing, building the oracle ...", file=sys.stderr)
        subprocess.run([str(ORACLE_BUILD)], env=ENV, check=True, stdout=sys.stderr)

    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPLAY_DIR / f"{args.name or f'oracle-seed{args.seed}'}.replay.jsonl.gz"

    command = ["dotnet", str(args.oracle), "game", "--seed", str(args.seed), "--max-ticks", str(args.ticks)]
    if args.search_cap:
        command += ["--search-cap", str(args.search_cap)]
    started = time.perf_counter()
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=ENV)
    assert proc.stdin and proc.stdout
    try:
        init = json.loads(proc.stdout.readline())
        state = init["state"]
        maze = Maze(state["cells"])
        scavenger = init["settings"]["PowerUps"]["Types"].get("Scavenger", {})
        styles = (args.styles * len(state["animals"]))[: len(state["animals"])]
        bots = [
            PolicyBot(i, style, maze, int(scavenger.get("Value", 5)), args.policy_seed * 1000 + i)
            for i, style in enumerate(styles)
        ]
        header = {
            "type": "header",
            "seed": init["seed"],
            "settings": init["settings"],
            "players": [{"name": style, "kind": "policy"} for style in styles],
            "source": "oracle",
        }
        with gzip.open(out_path, "wt", encoding="utf-8") as out:

            def write(obj):
                out.write(json.dumps(obj, separators=(",", ":")) + "\n")

            write(header)
            ended = False
            while not ended:
                cmds, notes = [], {}
                for bot in bots:
                    action, note = bot.act(state)
                    if action is not None:
                        cmds.append([bot.index, action])
                    notes[str(bot.index)] = note
                # The note of tick T is the decision taken on seeing the state of tick T.
                write({"type": "tick", "state": state, "note": notes})
                proc.stdin.write((json.dumps({"cmds": cmds}) + "\n").encode())
                proc.stdin.flush()
                raw = proc.stdout.readline()
                if not raw:
                    raise RuntimeError(f"the oracle stopped answering after tick {state['tick']}")
                line = json.loads(raw)
                state = line["state"]
                ended = line["type"] == "end"
                if not args.quiet and state["tick"] % 250 == 0:
                    scores = " ".join(str(a["score"]) for a in state["animals"])
                    print(f"tick {state['tick']}: scores {scores}", file=sys.stderr)
            write({"type": "tick", "state": state})
        proc.stdin.close()
        if proc.wait(timeout=30) != 0:
            raise RuntimeError(f"the oracle exited with code {proc.returncode}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    if not args.quiet:
        animals = state["animals"]
        print(
            f"{state['tick']} ticks in {time.perf_counter() - started:.1f} s; "
            + ", ".join(f"{s} {a['score']} ({a['captured']} captures)" for s, a in zip(styles, animals)),
            file=sys.stderr,
        )
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=42, help="game seed (default 42)")
    parser.add_argument("--ticks", type=int, default=2000, help="MaxTicks (default 2000)")
    parser.add_argument("--policy-seed", type=int, default=1, help="seed of the built-in policies")
    parser.add_argument(
        "--styles",
        type=lambda text: text.split(","),
        default=list(STYLES),
        help=f"comma-separated policy per animal, from: {', '.join(STYLES)}",
    )
    parser.add_argument("--name", help="file name inside runs/replays/, without the .replay.jsonl.gz")
    parser.add_argument(
        "--search-cap",
        type=int,
        default=0,
        help="oracle --search-cap: fixed give-up count for spawn-cell searches, which makes the "
        "game reproducible (default 0: the engine's 10 ms wall-clock timeout, as in a real game)",
    )
    parser.add_argument("--oracle", type=Path, default=ORACLE_DLL, help="path to Oracle.dll")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    unknown = [style for style in args.styles if style not in STYLES]
    if unknown or not args.styles:
        parser.error(f"unknown policy {unknown}; choose from {', '.join(STYLES)}")
    if args.name and (Path(args.name).name != args.name or args.name.startswith(".")):
        parser.error("--name is a plain file name; replays are only written to runs/replays/")

    print(record(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
