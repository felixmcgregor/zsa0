#!/usr/bin/env python3
"""Smoke test for the C# oracle (docs/ORACLE_PROTOCOL.md). Standard library only.

    dotnet/Oracle/build.sh
    python3 dotnet/Oracle/smoke_test.py                 # 5 seeds, 2000 ticks, both settings
    python3 dotnet/Oracle/smoke_test.py --seeds 1,2 --ticks 300

What it does
  * rng / map / astar / selftest modes: output shape, plus cross-checks that do not need a second
    implementation (legacy System.Random identities, paths against a BFS, map mode against the
    map of a game with the corresponding seed, same answer from separate processes).
  * game mode: plays full games with seeded pseudo-random commands, validates every protocol
    line against the documented schema and a few invariants (rng_calls vs rng_log, enqueue
    results, tick numbering), and checks determinism:
      - run the same seed with the same commands twice: the state sequences must be
        byte-identical up to the first tick in which a spawn-cell search timed out (the engine
        searches for 10 ms of wall-clock time, so the number of draws differs between runs);
      - with --search-cap the timeout is forced after a fixed number of draws and the two runs
        must be byte-identical from the first to the last line;
      - with --raw-rng (engine's own Random left in place) the states must equal those of the
        instrumented run, again up to the first timed-out search.
  * reports wall time per game and the lengths of the r<spawn_cells> runs of timed-out searches.

Exit code 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_ORACLE = os.path.join(REPO, "dotnet", "out", "oracle", "Oracle.dll")

ENV = dict(os.environ)
ENV["PATH"] = os.path.expanduser("~/.dotnet") + os.pathsep + ENV.get("PATH", "")
ENV["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
ENV["DOTNET_NOLOGO"] = "1"
ENV["HUSKY"] = "0"

MAXES = [1, 2, 3, 4, 7, 10, 22, 100, 1289, 65536, 2147483647]
RANGES = [(0, 1), (0, 4), (1, 13), (0, 1289), (-5, 5), (0, 2147483647), (-2147483648, 2147483647)]
INT_MAX = 2147483647

# Power-ups about every 5 ticks, zookeepers about every 30 ticks.
FAST_OVERLAY = {
    "PowerUps": {"SpawnInterval": {"Mean": 5, "StdDev": 1.5, "Min": 2, "Max": 8}},
    "Zookeepers": {"SpawnInterval": {"Mean": 30, "StdDev": 3, "Min": 20, "Max": 40}},
}
# Same, but power-ups may spawn close to each other and to animals, so that they really do
# appear (and get picked up and used) all the time.
DENSE_OVERLAY = {
    "PowerUps": {
        "SpawnInterval": {"Mean": 5, "StdDev": 1.5, "Min": 2, "Max": 8},
        "DistanceFromPlayers": 2,
        "DistanceFromOtherPowerUps": 3,
    },
    "Zookeepers": {"SpawnInterval": {"Mean": 30, "StdDev": 3, "Min": 20, "Max": 40}},
}

STATE_KEYS = [
    "tick", "cells", "animals", "zookeepers", "ticks_until_powerup", "ticks_until_obstacle",
    "ticks_until_zookeeper", "respawn", "rng_calls",
]
ANIMAL_KEYS = [
    "x", "y", "spawn_x", "spawn_y", "dir", "score", "captured", "distance", "viable",
    "ticks_on_spawn", "held", "active", "streak_mult", "streak_missed", "power_ups_used",
    "queue", "last_cmd", "has_first_cmd",
]
ZOOKEEPER_KEYS = ["x", "y", "dir", "target", "ticks_since_target"]
INIT_KEYS = ["type", "seed", "settings", "map", "spawn_cells", "engine_animal_order", "state"]
TICK_KEYS = ["type", "state", "rng_log", "enqueue"]
END_KEYS = TICK_KEYS + ["ranking", "winners"]
SETTINGS_KEYS = [
    "WorldMap", "StartGameTimeout", "TickDuration", "MaxTicks", "NumberOfBots",
    "CommandQueueSize", "TicksBetweenZookeeperRetarget", "PointsPerPellet",
    "ScoreLossPercentage", "ScoreStreak", "Zookeepers", "PowerUps", "Obstacles", "PelletRespawn",
    "Seed", "power_up_types_order",
]

TOKEN_RE = re.compile(r"^(n|d|r\d+)(?:\*(\d+))?$")


class CheckFailed(Exception):
    pass


def require(condition, message):
    if not condition:
        raise CheckFailed(message)


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


# --------------------------------------------------------------------------------------------
# process helpers


def run_oracle(oracle, args, stdin_bytes=b"", expect_rc=0):
    proc = subprocess.run(
        ["dotnet", oracle, *args], input=stdin_bytes, capture_output=True, env=ENV, check=False
    )
    require(
        proc.returncode == expect_rc,
        f"oracle {' '.join(args[:3])}: exit code {proc.returncode}, expected {expect_rc}; "
        f"stderr: {proc.stderr.decode(errors='replace')[:500]}",
    )
    if expect_rc == 0:
        require(proc.stderr == b"", f"oracle {args[0]}: unexpected stderr: {proc.stderr[:500]!r}")
    return proc.stdout


# --------------------------------------------------------------------------------------------
# rng_log


def decode_rng_log(log):
    """'d*4 r1289*3 r22' -> [('d', 4), ('r1289', 3), ('r22', 1)]; checks the documented grammar."""
    runs = []
    if log == "":
        return runs
    for item in log.split(" "):
        match = TOKEN_RE.match(item)
        require(match is not None, f"rng_log token {item!r} does not match the grammar")
        token = match.group(1)
        count = 1 if match.group(2) is None else int(match.group(2))
        require(match.group(2) is None or count > 1, f"rng_log run {item!r} has a count <= 1")
        require(not runs or runs[-1][0] != token, f"rng_log has two adjacent runs of {token!r}")
        runs.append((token, count))
    return runs


# --------------------------------------------------------------------------------------------
# schema


def check_state(state, ctx):
    require(list(state.keys()) == STATE_KEYS, f"{ctx}: state keys {list(state.keys())}")
    require(is_int(state["tick"]), f"{ctx}: tick")

    cells = state["cells"]
    require(isinstance(cells, list) and len(cells) > 0, f"{ctx}: cells")
    width = len(cells[0])
    for row in cells:
        require(
            isinstance(row, str) and len(row) == width and all("0" <= c <= "8" for c in row),
            f"{ctx}: bad cells row {row!r}",
        )
    height = len(cells)

    animals = state["animals"]
    require(isinstance(animals, list), f"{ctx}: animals")
    for index, animal in enumerate(animals):
        actx = f"{ctx}: animal {index}"
        require(list(animal.keys()) == ANIMAL_KEYS, f"{actx}: keys {list(animal.keys())}")
        for key in ("x", "y", "spawn_x", "spawn_y", "dir", "score", "captured", "distance",
                    "ticks_on_spawn", "streak_missed", "power_ups_used"):
            require(is_int(animal[key]), f"{actx}: {key} is not an int: {animal[key]!r}")
        require(0 <= animal["x"] < width and 0 <= animal["y"] < height, f"{actx}: out of bounds")
        require(0 <= animal["dir"] <= 4, f"{actx}: dir")
        require(isinstance(animal["viable"], bool), f"{actx}: viable")
        require(isinstance(animal["has_first_cmd"], bool), f"{actx}: has_first_cmd")
        require(animal["held"] is None or (is_int(animal["held"]) and 0 <= animal["held"] <= 3),
                f"{actx}: held {animal['held']!r}")
        active = animal["active"]
        if active is not None:
            require(isinstance(active, dict) and list(active.keys()) == ["type", "ticks", "value"],
                    f"{actx}: active {active!r}")
            require(is_int(active["type"]) and 0 <= active["type"] <= 3, f"{actx}: active.type")
            require(is_int(active["ticks"]), f"{actx}: active.ticks")
            require(isinstance(active["value"], (int, float)) and not isinstance(active["value"], bool),
                    f"{actx}: active.value")
        # Documented as always looking like a float.
        require(isinstance(animal["streak_mult"], float), f"{actx}: streak_mult {animal['streak_mult']!r}")
        require(isinstance(animal["queue"], list)
                and all(is_int(a) and 1 <= a <= 5 for a in animal["queue"]),
                f"{actx}: queue {animal['queue']!r}")
        require(animal["last_cmd"] is None or (is_int(animal["last_cmd"]) and 1 <= animal["last_cmd"] <= 5),
                f"{actx}: last_cmd")
        here = cells[animal["y"]][animal["x"]]
        on_spawn = (animal["x"], animal["y"]) == (animal["spawn_x"], animal["spawn_y"])
        require(here != "1" and (here != "4" or on_spawn), f"{actx}: standing on cell {here!r}")

    zookeepers = state["zookeepers"]
    require(isinstance(zookeepers, list) and len(zookeepers) >= 1, f"{ctx}: zookeepers")
    for index, keeper in enumerate(zookeepers):
        zctx = f"{ctx}: zookeeper {index}"
        require(list(keeper.keys()) == ZOOKEEPER_KEYS, f"{zctx}: keys {list(keeper.keys())}")
        for key in ("x", "y", "dir", "ticks_since_target"):
            require(is_int(keeper[key]), f"{zctx}: {key}")
        require(0 <= keeper["x"] < width and 0 <= keeper["y"] < height, f"{zctx}: out of bounds")
        require(keeper["target"] is None
                or (is_int(keeper["target"]) and 0 <= keeper["target"] < len(animals)),
                f"{zctx}: target {keeper['target']!r}")
        require(cells[keeper["y"]][keeper["x"]] not in "14", f"{zctx}: standing in a wall/cage")

    for key in ("ticks_until_powerup", "ticks_until_obstacle", "ticks_until_zookeeper", "rng_calls"):
        require(is_int(state[key]), f"{ctx}: {key}")

    respawn = state["respawn"]
    require(isinstance(respawn, list), f"{ctx}: respawn")
    previous = None
    for entry in respawn:
        require(isinstance(entry, list) and len(entry) == 2 and is_int(entry[0])
                and isinstance(entry[1], list) and len(entry[1]) > 0, f"{ctx}: respawn entry {entry!r}")
        require(previous is None or entry[0] > previous, f"{ctx}: respawn not sorted by tick")
        previous = entry[0]
        for coords in entry[1]:
            require(isinstance(coords, list) and len(coords) == 2 and all(is_int(c) for c in coords)
                    and 0 <= coords[0] < width and 0 <= coords[1] < height,
                    f"{ctx}: respawn coords {coords!r}")


def check_init(init, seed, ctx):
    require(list(init.keys())[: len(INIT_KEYS)] == INIT_KEYS, f"{ctx}: init keys {list(init.keys())}")
    require(init["type"] == "init" and init["seed"] == seed, f"{ctx}: type/seed")
    settings = init["settings"]
    require(list(settings.keys()) == SETTINGS_KEYS, f"{ctx}: settings keys {list(settings.keys())}")
    require(settings["Seed"] == seed, f"{ctx}: settings.Seed")
    types_order = list(settings["PowerUps"]["Types"].keys())
    require(settings["power_up_types_order"] == types_order, f"{ctx}: power_up_types_order")
    require(init.get("power_up_types_order") == types_order, f"{ctx}: top-level power_up_types_order")

    state = init["state"]
    check_state(state, ctx)
    require(state["tick"] == 0, f"{ctx}: init tick")
    require(isinstance(init["map"], str) and init["map"].split("\n") == state["cells"],
            f"{ctx}: map differs from the initial cells")
    spawnable = sum(row.count("0") + row.count("2") for row in state["cells"])
    require(init["spawn_cells"] == spawnable, f"{ctx}: spawn_cells {init['spawn_cells']} != {spawnable}")
    order = init["engine_animal_order"]
    require(sorted(order) == list(range(len(state["animals"]))), f"{ctx}: engine_animal_order {order}")
    require(len(state["animals"]) == settings["NumberOfBots"], f"{ctx}: animal count")
    require(len(state["zookeepers"]) == 1, f"{ctx}: initial zookeepers")
    for animal in state["animals"]:
        require((animal["x"], animal["y"]) == (animal["spawn_x"], animal["spawn_y"])
                and state["cells"][animal["y"]][animal["x"]] == "4", f"{ctx}: animal not on its cage")
    # Construction draws: map seed for generated maps, then three spawn timers.
    generated = settings["WorldMap"].startswith("generate:")
    require(state["rng_calls"] == (7 if generated else 6), f"{ctx}: init rng_calls {state['rng_calls']}")
    require(init.get("rng_log") == ("n d*6" if generated else "d*6"), f"{ctx}: init rng_log")


def check_tick(line, previous_state, sent, n_animals, ctx):
    final = line["type"] == "end"
    require(line["type"] in ("tick", "end"), f"{ctx}: type {line['type']!r}")
    keys = END_KEYS if final else TICK_KEYS
    require(list(line.keys())[: len(keys)] == keys, f"{ctx}: keys {list(line.keys())}")
    state = line["state"]
    check_state(state, ctx)
    require(state["tick"] == previous_state["tick"] + 1, f"{ctx}: tick {state['tick']}")
    require(len(state["animals"]) == n_animals, f"{ctx}: animal count changed")

    require(isinstance(line["rng_log"], str), f"{ctx}: rng_log")
    runs = decode_rng_log(line["rng_log"])
    calls = sum(count for _, count in runs)
    require(state["rng_calls"] - previous_state["rng_calls"] == calls,
            f"{ctx}: rng_calls grew by {state['rng_calls'] - previous_state['rng_calls']} "
            f"but rng_log has {calls} calls")

    enqueue = line["enqueue"]
    require(isinstance(enqueue, list) and len(enqueue) == len(sent)
            and all(is_int(r) and (r == -1 or 1 <= r <= 11) for r in enqueue),
            f"{ctx}: enqueue {enqueue!r} for {len(sent)} commands")

    failed = line.get("failed_searches")
    require(isinstance(failed, list) and set(failed) <= {"powerup", "obstacle"},
            f"{ctx}: failed_searches {failed!r}")

    if final:
        ranking = line["ranking"]
        require(sorted(ranking) == list(range(n_animals)), f"{ctx}: ranking {ranking!r}")
        scores = [state["animals"][i]["score"] for i in ranking]
        require(scores == sorted(scores, reverse=True), f"{ctx}: ranking not by score: {scores}")
        winners = line["winners"]
        require(winners is None or sorted(winners) == list(range(n_animals)), f"{ctx}: winners {winners!r}")
        if winners is not None:
            require(state["animals"][winners[0]]["score"] == max(scores), f"{ctx}: winner is not top score")
    return runs


# --------------------------------------------------------------------------------------------
# command policy


class Policy:
    """Seeded, state-driven command generator: mostly pellet-greedy walks, plus the odd cases
    the protocol must cope with (queue overflow, several commands per tick, UseItem, bad moves,
    silence)."""

    DELTAS = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}
    REVERSE = {1: 2, 2: 1, 3: 4, 4: 3}

    def __init__(self, seed):
        self.random = random.Random(seed)

    def __call__(self, state):
        rnd = self.random
        cells = state["cells"]
        height, width = len(cells), len(cells[0])
        cmds = []
        order = list(range(len(state["animals"])))
        rnd.shuffle(order)
        for index in order:
            animal = state["animals"][index]
            roll = rnd.random()
            if roll < 0.01:
                # Overflow the queue (the engine accepts 11 with CommandQueueSize 10).
                cmds += [[index, rnd.randint(1, 5)] for _ in range(rnd.randint(12, 14))]
                continue
            if roll < 0.04:
                continue  # say nothing: the engine repeats the last command
            if animal["held"] is not None and rnd.random() < 0.3:
                cmds.append([index, 5])
                continue
            if roll < 0.10:
                cmds.append([index, rnd.randint(1, 5)])  # anything, walls and UseItem included
                continue

            moves = []
            for action, (dx, dy) in self.DELTAS.items():
                x, y = (animal["x"] + dx) % width, (animal["y"] + dy) % height
                content = cells[y][x]
                if content not in "14":
                    moves.append((action, content))
            if not moves:
                continue
            forward = [m for m in moves if m[0] != self.REVERSE.get(animal["dir"])] or moves
            tasty = [m for m in forward if m[1] in "25678"]
            action = rnd.choice(tasty or forward)[0]
            if action == animal["last_cmd"] and not animal["queue"] and rnd.random() < 0.7:
                continue  # already going there
            cmds.append([index, action])
            if rnd.random() < 0.03:
                cmds.append([index, rnd.randint(1, 4)])  # a second command for the next tick
        return cmds


# --------------------------------------------------------------------------------------------
# playing a game


class Game:
    def __init__(self):
        self.init = None
        self.lines = []          # parsed tick/end lines
        self.raw_states = []     # bytes of each tick/end line's state object
        self.raw_lines = []      # bytes of every line, init first
        self.commands = []       # commands sent before tick 1, 2, ...
        self.failed = []         # (tick, kind, draws or None) of every timed-out spawn-cell search
        self.cold_failed = []    # the subset that was the game's first search of its kind
        self.wall = 0.0
        self.max_zookeepers = 1
        self.found = []          # draws of every spawn-cell search that found a cell


def raw_state(line_bytes):
    start = line_bytes.index(b'"state":') + len(b'"state":')
    end = line_bytes.index(b',"rng_log":')
    return line_bytes[start:end]


def play(oracle, seed, max_ticks, extra_args, policy=None, replay=None, validate=True):
    """Plays one game to the end. Either policy (state -> commands) or replay (recorded commands)."""
    game = Game()
    args = ["dotnet", oracle, "game", "--seed", str(seed), "--max-ticks", str(max_ticks), *extra_args]
    ctx = f"seed {seed} {' '.join(extra_args)}".strip()
    with tempfile.TemporaryFile() as stderr:
        started = time.perf_counter()
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, env=ENV)
        try:
            raw = proc.stdout.readline()
            require(raw.endswith(b"\n"), f"{ctx}: no init line")
            game.raw_lines.append(raw)
            game.init = json.loads(raw)
            if validate and "--raw-rng" not in extra_args:
                check_init(game.init, seed, f"{ctx}: init")
            state = game.init["state"]
            n_animals = len(state["animals"])
            spawn_token = f"r{game.init['spawn_cells']}"
            weights = [t["RarityWeight"] for t in game.init["settings"]["PowerUps"]["Types"].values()]
            weight_token = f"r{sum(w for w in weights if w > 0)}"

            searched_before = set()
            tick = 0
            while True:
                tick += 1
                cmds = replay[tick - 1] if replay is not None else policy(state)
                game.commands.append(cmds)
                proc.stdin.write(json.dumps({"cmds": cmds}).encode() + b"\n")
                proc.stdin.flush()
                raw = proc.stdout.readline()
                require(raw.endswith(b"\n"), f"{ctx}: tick {tick}: oracle stopped answering")
                game.raw_lines.append(raw)
                game.raw_states.append(raw_state(raw))
                line = json.loads(raw)
                tctx = f"{ctx}: tick {tick}"
                if "--raw-rng" in extra_args:
                    runs = []
                elif validate:
                    runs = check_tick(line, state, cmds, n_animals, tctx)
                else:
                    runs = decode_rng_log(line["rng_log"])

                # Spawn-cell searches of this tick. The power-up search comes first and, when it
                # found a cell, is followed by the type draw r<total weight>.
                failed = line.get("failed_searches", [])
                spawn_runs = [(i, count) for i, (token, count) in enumerate(runs) if token == spawn_token]
                if "--raw-rng" not in extra_args:
                    searched_power_up = state["ticks_until_powerup"] <= 1
                    searched_obstacle = state["ticks_until_obstacle"] <= 1
                    require(len(spawn_runs) == int(searched_power_up) + int(searched_obstacle)
                            or spawn_token == weight_token,
                            f"{tctx}: {len(spawn_runs)} spawn-cell runs in {line['rng_log']!r}, timers were "
                            f"{state['ticks_until_powerup']}/{state['ticks_until_obstacle']}")
                    require(("powerup" in failed) <= searched_power_up and ("obstacle" in failed) <= searched_obstacle,
                            f"{tctx}: failed_searches {failed} without a due timer")
                    if spawn_token != weight_token:
                        cursor = 0
                        if searched_power_up:
                            position, count = spawn_runs[cursor]
                            cursor += 1
                            found = position + 1 < len(runs) and runs[position + 1][0] == weight_token
                            require(found != ("powerup" in failed),
                                    f"{tctx}: rng_log {line['rng_log']!r} disagrees with failed_searches {failed}")
                            if not found:
                                game.failed.append((tick, "powerup", count))
                                if "powerup" not in searched_before:
                                    game.cold_failed.append((tick, "powerup", count))
                            else:
                                game.found.append(count)
                            searched_before.add("powerup")
                        if searched_obstacle:
                            position, count = spawn_runs[cursor]
                            if "obstacle" in failed:
                                game.failed.append((tick, "obstacle", count))
                                if "obstacle" not in searched_before:
                                    game.cold_failed.append((tick, "obstacle", count))
                            else:
                                game.found.append(count)
                            searched_before.add("obstacle")
                else:
                    for kind in failed:
                        game.failed.append((tick, kind, None))

                game.lines.append(line)
                state = line["state"]
                game.max_zookeepers = max(game.max_zookeepers, len(state["zookeepers"]))
                if line["type"] == "end":
                    break

            proc.stdin.close()
            require(proc.stdout.read() == b"", f"{ctx}: output after the end line")
            require(proc.wait(timeout=30) == 0, f"{ctx}: exit code {proc.returncode}")
            game.wall = time.perf_counter() - started
        except CheckFailed as failure:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            stderr.seek(0)
            raise CheckFailed(f"{failure}; oracle stderr: {stderr.read()[:1000]!r}") from None
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        stderr.seek(0)
        noise = stderr.read()
        require(noise == b"", f"{ctx}: oracle wrote to stderr: {noise[:500]!r}")
    return game


def first_difference(a, b):
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    return None if len(a) == len(b) else min(len(a), len(b))


def first_failed_tick(*games):
    ticks = [g.failed[0][0] for g in games if g.failed]
    return min(ticks) if ticks else None


# --------------------------------------------------------------------------------------------
# sections


def test_selftest(oracle, report):
    out = json.loads(run_oracle(oracle, ["selftest", "300", "20000"]))
    require(out["ok"] is True and out["value_mismatches"] == 0 and out["count_mismatches"] == 0
            and out["log_mismatches"] == 0 and out["engine_random_is_system_random"] is True,
            f"selftest: {out}")
    report(f"selftest: counting Random == plain Random through GlobalSeededRandomizer for "
           f"{out['seeds']} seeds, {out['rng_calls_compared']} calls, 0 mismatches")


def double_bits(value):
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def test_rng(oracle, report):
    n = 200
    seeds = [0, 1, -1, 42, 12345, INT_MAX, -INT_MAX - 1, -INT_MAX]
    outputs = {}
    for seed in seeds:
        raw = run_oracle(oracle, ["rng", str(seed), str(n)])
        require(raw.count(b"\n") == 1 and raw.endswith(b"\n"), "rng: not exactly one line")
        out = json.loads(raw)
        outputs[seed] = raw
        require(list(out.keys()) == ["seed", "next", "next_double_bits", "next_max", "next_range", "mixed"],
                f"rng: keys {list(out.keys())}")
        require(out["seed"] == seed, "rng: seed")
        for key in ("next", "next_double_bits", "next_max", "next_range", "mixed"):
            require(len(out[key]) == n, f"rng: len({key})")
        require(all(is_int(v) and 0 <= v < INT_MAX for v in out["next"]), "rng: next range")
        # Legacy System.Random: NextDouble() = sample * (1 / int.MaxValue), Next(max) = (int)(NextDouble() * max).
        for i in range(n):
            sample = out["next"][i] * (1.0 / INT_MAX)
            require(out["next_double_bits"][i] == double_bits(sample), f"rng seed {seed}: next_double_bits[{i}]")
            maximum = MAXES[i % len(MAXES)]
            require(out["next_max"][i] == [maximum, int(sample * maximum)], f"rng seed {seed}: next_max[{i}]")
        for i in range(n):
            low, high = RANGES[i % len(RANGES)]
            entry = out["next_range"][i]
            require(entry[:2] == [low, high] and low <= entry[2] < high, f"rng seed {seed}: next_range[{i}] {entry}")
        for i in range(len(RANGES) - 1):  # before the first large-range call, one sample per call
            low, high = RANGES[i]
            sample = out["next"][i] * (1.0 / INT_MAX)
            require(out["next_range"][i][2] == int(sample * (high - low)) + low, f"rng seed {seed}: next_range[{i}] value")
        for i in range(n):
            kind, arg, value = out["mixed"][i]
            if i % 4 == 0:
                require((kind, arg) == ("n", 0) and 0 <= value < INT_MAX, f"rng: mixed[{i}]")
            elif i % 4 == 1:
                require((kind, arg) == ("d", 0) and value < double_bits(1.0), f"rng: mixed[{i}]")
            elif i % 4 == 2:
                require((kind, arg) == ("m", MAXES[i % len(MAXES)]) and 0 <= value < arg, f"rng: mixed[{i}]")
            else:
                low, high = RANGES[i % len(RANGES)]
                require((kind, arg) == ("r", i % len(RANGES)) and low <= value < high, f"rng: mixed[{i}]")
        require(out["mixed"][0][2] == out["next"][0], "rng: mixed[0] != next[0]")
        require(out["mixed"][1][2] == out["next_double_bits"][1], "rng: mixed[1] != next_double_bits[1]")
    require(json.loads(outputs[42])["next"][:3] == [1434747710, 302596119, 269548474],
            "rng: Random(42) does not start with the well-known 1434747710, 302596119, 269548474")
    require(outputs[INT_MAX] == outputs[-INT_MAX - 1].replace(b'"seed":-2147483648', b'"seed":2147483647'),
            "rng: Random(int.MinValue) should equal Random(int.MaxValue)")
    require(outputs[INT_MAX] == outputs[-INT_MAX].replace(b'"seed":-2147483647', b'"seed":2147483647'),
            "rng: Random(-x) should equal Random(x)")
    batch = run_oracle(oracle, ["rng", "-", str(n)], "".join(f"{s}\n" for s in seeds).encode())
    require(batch == b"".join(outputs[s] for s in seeds), "rng: batch form differs from single calls")
    report(f"rng: {len(seeds)} seeds x {n} values per array: shape ok, legacy-Random identities ok, "
           f"batch form identical")


def bfs_distances(rows, start):
    """Shortest step counts without wrap-around (zookeepers do not wrap); -1 = unreachable."""
    height, width = len(rows), len(rows[0])
    distance = {start: 0}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and rows[ny][nx] not in "14" and (nx, ny) not in distance:
                distance[(nx, ny)] = distance[(x, y)] + 1
                queue.append((nx, ny))
    return distance


def test_map_and_astar(oracle, seeds, report):
    spec = "51|6|0.0|0.5"
    rnd = random.Random(2025)
    checked_paths = 0
    for seed in seeds:
        map_seed = json.loads(run_oracle(oracle, ["rng", str(seed), "1"]))["next"][0]
        raw = run_oracle(oracle, ["map", str(map_seed), spec])
        require(raw.endswith(b"\n") and not raw.endswith(b"\n\n"), "map: must end with exactly one newline")
        map_string = raw[:-1].decode()
        rows = map_string.split("\n")
        require(len(rows) == 51 and all(len(r) == 51 and set(r) <= set("01234") for r in rows), "map: shape")
        flat = "".join(rows)
        require(flat.count("3") == 1 and flat.count("4") == 4, "map: spawn counts")
        require(rows == rows[::-1] and all(r == r[::-1] for r in rows), "map: not mirror symmetric")

        # The engine in game mode generates its map from the first Next() of the global randomizer.
        init_raw = run_oracle(oracle, ["game", "--seed", str(seed)])  # stdin closed -> init line only
        require(init_raw.count(b"\n") == 1, "game: EOF right after init must print the init line only")
        init = json.loads(init_raw)
        require(init["map"] == map_string, f"seed {seed}: game map != map mode for map seed {map_seed}")

        batch = run_oracle(oracle, ["map", "-", spec], f"{map_seed}\n".encode())
        require(json.loads(batch) == {"seed": map_seed, "map": map_string}, "map: batch form differs")

        open_cells = [(x, y) for y, row in enumerate(rows) for x, c in enumerate(row) if c not in "14"]
        walls = [(x, y) for y, row in enumerate(rows) for x, c in enumerate(row) if c in "14"]
        queries = [[*rnd.choice(open_cells), *rnd.choice(open_cells)] for _ in range(300)]
        queries += [[*rnd.choice(open_cells), *rnd.choice(walls)] for _ in range(10)]       # end not walkable
        queries += [[*rnd.choice(open_cells), -1, 5], [*rnd.choice(open_cells), 51, 5]]    # end out of bounds
        queries += [[x, y, x, y] for x, y in (rnd.choice(open_cells) for _ in range(5))]    # start == end
        queries += [[*rnd.choice(walls), *rnd.choice(open_cells)] for _ in range(5)]        # start inside a wall
        request = json.dumps({"map": map_string, "queries": queries}).encode()
        answer_raw = run_oracle(oracle, ["astar"], request)
        results = json.loads(answer_raw)["results"]
        require(len(results) == len(queries), "astar: result count")
        for (sx, sy, ex, ey), path in zip(queries, results):
            end_ok = 0 <= ex < 51 and 0 <= ey < 51 and rows[ey][ex] not in "14"
            distances = bfs_distances(rows, (sx, sy))
            if not end_ok:
                require(path is None, f"astar: path to a non-walkable end {ex},{ey}")
                continue
            if rows[sy][sx] in "14":
                # The engine never looks at the start cell itself; it just expands its neighbours.
                if path is not None:
                    require(path[0] == [sx, sy] and path[-1] == [ex, ey], "astar: endpoints (wall start)")
                continue
            require((path is None) == ((ex, ey) not in distances), f"astar: reachability of {ex},{ey} from {sx},{sy}")
            if path is None:
                continue
            require(path[0] == [sx, sy] and path[-1] == [ex, ey], "astar: endpoints")
            for (ax, ay), (bx, by) in zip(path, path[1:]):
                require(abs(ax - bx) + abs(ay - by) == 1 and rows[by][bx] not in "14", "astar: illegal step")
            require(len(path) - 1 == distances[(ex, ey)],
                    f"astar: path {sx},{sy}->{ex},{ey} has {len(path) - 1} steps, shortest is {distances[(ex, ey)]}")
            checked_paths += 1
        # GridCoords hashes are salted per process (HashCode.Combine); the paths must not depend on it.
        for _ in range(2):
            require(run_oracle(oracle, ["astar"], request) == answer_raw, "astar: answer differs between processes")
    report(f"map/astar: {len(seeds)} seeds: map mode == game-mode map for the first Next(); "
           f"{checked_paths} paths valid and shortest (BFS), 3 processes agree byte for byte")

    require(b"Invalid seed" in subprocess.run(["dotnet", oracle, "map", "0", spec], capture_output=True, env=ENV).stderr,
            "map: seed 0 must be rejected like the engine does")


def test_protocol_edges(oracle, report):
    # EOF after a few ticks: exit code 0, nothing after the last tick line.
    out = run_oracle(oracle, ["game", "--seed", "7"], b'{"cmds": []}\n{"cmds": [[0, 4]]}\n')
    lines = [json.loads(line) for line in out.splitlines()]
    require([line["type"] for line in lines] == ["init", "tick", "tick"], "game: EOF after two ticks")
    # Malformed input is refused (exit code 2), never guessed at.
    for bad in (b"not json\n", b'{"cmds": [[4, 1]]}\n', b'{"cmds": [[0, 6]]}\n', b'{"cmds": [[0]]}\n', b"{}\n"):
        proc = subprocess.run(["dotnet", oracle, "game", "--seed", "7"], input=bad, capture_output=True, env=ENV)
        require(proc.returncode == 2 and proc.stderr != b"" and proc.stdout.count(b"\n") == 1,
                f"game: bad input {bad!r} gave exit code {proc.returncode}")
    # Custom GUIDs change the engine's iteration order over the animals, not the reported order.
    guids = "00000004-0000-0000-0000-000000000000,00000003-0000-0000-0000-000000000000," \
            "00000002-0000-0000-0000-000000000000,00000001-0000-0000-0000-000000000000"
    a = json.loads(run_oracle(oracle, ["game", "--seed", "7", "--guids", guids, "--tick-ms", "2"]))
    b = json.loads(run_oracle(oracle, ["game", "--seed", "7"]))
    require(a["state"] == b["state"] and a["guids"] == guids.split(","), "game: --guids changed the state")
    # Hash codes 4, 3, 2, 1: the engine's ConcurrentDictionary enumerates them in ascending bucket order.
    require(a["engine_animal_order"] == [3, 2, 1, 0], f"game: engine order for --guids: {a['engine_animal_order']}")
    require(a["settings"]["TickDuration"] == 2 and b["settings"]["TickDuration"] == 1, "game: --tick-ms")
    # A fixed map consumes no map seed.
    c = json.loads(run_oracle(oracle, ["game", "--seed", "7", "--map", "string:" + b["map"]]))
    require(c["state"]["rng_calls"] == 6 and c["rng_log"] == "d*6" and c["map"] == b["map"], "game: --map string:")
    # Command order = list order. Animals 0 (1,1) and 2 (3,1) both step onto the only pellet (2,1)
    # in tick 1; whoever is listed first is processed first and gets it. The game then ends because
    # no pellet is left.
    tiny = "string:" + "\n".join(["11111", "14241", "11111", "14341", "11111"])
    for first, second in ((0, 2), (2, 0)):
        moves = {0: 4, 2: 3}
        cmd = json.dumps({"cmds": [[first, moves[first]], [second, moves[second]]]}).encode() + b"\n"
        lines = [json.loads(line) for line in run_oracle(oracle, ["game", "--seed", "3", "--map", tiny], cmd).splitlines()]
        require([line["type"] for line in lines] == ["init", "end"], "tiny map: expected init + end")
        animals = lines[1]["state"]["animals"]
        require([(a["x"], a["y"]) for a in lines[0]["state"]["animals"]] == [(1, 1), (1, 3), (3, 1), (3, 3)],
                "tiny map: spawn points are assigned in order of x, then y")
        require(animals[first]["score"] == 64 and animals[second]["score"] == 0
                and (animals[first]["x"], animals[second]["x"]) == (2, 2),
                f"tiny map: the first listed animal ({first}) should get the pellet: "
                f"{[a['score'] for a in animals]}")
        require(lines[1]["rng_log"] == "d*2" and lines[1]["enqueue"] == [1, 1], "tiny map: rng_log/enqueue")
        # Animals 1 and 3 never sent a command and tie on everything, so OrderedWinners throws.
        require(lines[1]["ranking"][0] == first and lines[1]["winners"] is None, "tiny map: ranking/winners")
        require(animals[first]["streak_mult"] == 2.1 and lines[1]["state"]["respawn"][0][1] == [[2, 1]],
                "tiny map: streak / respawn bookkeeping")
    report(f"game edges: EOF, malformed input (exit 2), --guids (engine order {a['engine_animal_order']} vs "
           f"default {b['engine_animal_order']}), --tick-ms, --map string:, command order = list order: ok")


def summarize(values):
    if not values:
        return "none"
    return f"min {min(values)}, median {int(statistics.median(values))}, max {max(values)} (n={len(values)})"


def test_games(oracle, name, overlay, seeds, ticks, cap, jobs, tmpdir, report):
    extra = []
    if overlay is not None:
        path = os.path.join(tmpdir, f"{name}.json")
        with open(path, "w") as handle:
            json.dump(overlay, handle)
        extra = ["--settings", path]

    def one_seed(seed):
        # A: policy-driven. B: replay of A's commands. Same seed, same commands.
        a = play(oracle, seed, ticks, extra, policy=Policy(seed))
        b = play(oracle, seed, ticks, extra, replay=a.commands)
        require(a.raw_lines[0] == b.raw_lines[0], f"{name} seed {seed}: init lines differ")
        require(len(a.lines) == len(b.lines) or first_failed_tick(a, b) is not None,
                f"{name} seed {seed}: games have different lengths without any timed-out search")
        diverged = first_difference(a.raw_states, b.raw_states)
        failed_first = first_failed_tick(a, b)
        if diverged is not None:
            tick = diverged + 1
            failed_here = {t for g in (a, b) for (t, _, _) in g.failed}
            require(tick in failed_here,
                    f"{name} seed {seed}: states diverge at tick {tick} but no spawn-cell search timed out "
                    f"in that tick (first timeout: {failed_first})")
            # Up to that tick even the complete lines are identical.
            require(a.raw_lines[: tick] == b.raw_lines[: tick], f"{name} seed {seed}: lines differ before tick {tick}")
        else:
            require(a.raw_lines == b.raw_lines or failed_first is not None,
                    f"{name} seed {seed}: identical states but different lines")

        # R: engine's own Random left untouched. Must match A until the first timeout.
        r = play(oracle, seed, ticks, extra + ["--raw-rng"], replay=a.commands)
        def strip(raw: bytes) -> bytes:
            return re.sub(rb'"rng_calls":-?\d+', b'"rng_calls":0', raw)

        raw_div = first_difference([strip(s) for s in a.raw_states], [strip(s) for s in r.raw_states])
        raw_failed_first = first_failed_tick(a, r)
        require(raw_div is None or (raw_failed_first is not None and raw_div + 1 >= raw_failed_first),
                f"{name} seed {seed}: --raw-rng diverges from the counted run at tick "
                f"{None if raw_div is None else raw_div + 1}, before any timeout ({raw_failed_first})")
        raw_agree = len(a.raw_states) if raw_div is None else raw_div

        # C/D: forced timeout after `cap` draws -> fully deterministic, provided the machine
        # manages `cap` draws within the engine's 10 ms (a search cut short by the real timeout
        # shows up as a shorter run; such a pair proves nothing and is played again).
        capped = extra + ["--search-cap", str(cap)]
        retries = 0
        while True:
            c = play(oracle, seed, ticks, capped, policy=Policy(seed))
            d = play(oracle, seed, ticks, capped, replay=c.commands)
            if all(draws == cap for g in (c, d) for (_, _, draws) in g.failed):
                break
            retries += 1
            require(retries <= 3, f"{name} seed {seed}: searches keep timing out before --search-cap {cap} draws; "
                                  f"machine too loaded, lower --search-cap")
        require(all(draws <= cap for g in (c, d) for draws in g.found),
                f"{name} seed {seed}: a capped search took more than {cap} draws")
        require(c.raw_lines == d.raw_lines,
                f"{name} seed {seed}: --search-cap {cap} runs differ at line "
                f"{first_difference(c.raw_lines, d.raw_lines)}")
        return seed, a, b, r, c, raw_agree, diverged, retries

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(one_seed, seeds))

    report(f"--- settings: {name} ({'engine appsettings.json' if overlay is None else json.dumps(overlay)})")
    all_draws, cold_draws, found_draws, capped_draws, walls, capped_walls = [], [], [], [], [], []
    for seed, a, b, r, c, raw_agree, diverged, retries in results:
        last = a.lines[-1]
        scores = [animal["score"] for animal in last["state"]["animals"]]
        captures = sum(animal["captured"] for animal in last["state"]["animals"])
        used = sum(animal["power_ups_used"] for animal in last["state"]["animals"])
        rejected = sum(line["enqueue"].count(-1) for line in a.lines)
        sent = sum(len(cmds) for cmds in a.commands)
        for g in (a, b):
            all_draws += [draws for entry in g.failed if entry not in g.cold_failed for draws in entry[2:]]
            cold_draws += [draws for (_, _, draws) in g.cold_failed]
            found_draws += g.found
            walls.append(g.wall)
        capped_draws += [draws for (_, _, draws) in c.failed]
        capped_walls.append(c.wall)
        fa = [t for (t, _, _) in a.failed]
        obstacle_failures = sum(1 for g in (a, b) for (_, kind, _) in g.failed if kind == "obstacle")
        report(
            f"seed {seed}: {len(a.lines)} ticks, wall {a.wall:.2f}s/{b.wall:.2f}s, scores {scores}, "
            f"captures {captures}, zookeepers {a.max_zookeepers}, power-ups used {used}, "
            f"commands {sent} ({rejected} rejected), rng_calls {last['state']['rng_calls']}; "
            f"timed-out searches A {len(a.failed)} / B {len(b.failed)} (first in A at tick {fa[0] if fa else '-'}), "
            f"obstacle-search timeouts in A+B {obstacle_failures}; "
            f"A vs B identical for {len(a.lines) if diverged is None else diverged} of {len(a.lines)} ticks; "
            f"raw-rng identical for {raw_agree} ticks; "
            f"capped: {len(c.failed)} timeouts, {len(c.lines) + 1} lines byte-identical twice"
            + (f" (after {retries} replays because of early real timeouts)" if retries else "")
        )
    n_ticks = sum(len(a.lines) + len(b.lines) for _, a, b, *_ in results)
    report(f"{name}: wall time per uncapped game (process start and this driver included): "
           f"mean {statistics.mean(walls):.2f}s, min {min(walls):.2f}s, max {max(walls):.2f}s; "
           f"capped: mean {statistics.mean(capped_walls):.2f}s")
    report(f"{name}: draws per successful spawn-cell search: {summarize(found_draws)}")
    n_failed = len(all_draws) + len(cold_draws)
    report(f"{name}: timed-out searches in uncapped runs: {n_failed} in {n_ticks} ticks "
           f"({100.0 * n_failed / n_ticks:.2f}% of ticks)")
    report(f"{name}:   draws per timed-out search (how many fit into the engine's 10 ms): {summarize(all_draws)}")
    report(f"{name}:   not counted above, the game's first power-up / first obstacle search timing out "
           f"(the 10 ms then mostly go to JIT-compiling the search code): {len(cold_draws)} of "
           f"{2 * len(results)} games, draws {sorted(cold_draws)}")
    report(f"{name}: capped (--search-cap {cap}) timed-out searches: {len(capped_draws)}, draws: {summarize(capped_draws)}")
    return all_draws


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--oracle", default=DEFAULT_ORACLE, help="path to Oracle.dll")
    parser.add_argument("--seeds", default="1,2,3,4,5", help="comma separated game seeds")
    parser.add_argument("--ticks", type=int, default=2000, help="MaxTicks per game")
    parser.add_argument("--search-cap", type=int, default=10, help="draw cap for the deterministic runs")
    parser.add_argument("--jobs", type=int, default=1,
                        help="seeds played in parallel (keep 1 for meaningful timings / draw counts)")
    parser.add_argument("--skip-dense", action="store_true", help="skip the third (dense power-up) settings")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s]
    require(os.path.isfile(args.oracle), f"{args.oracle} not found; run dotnet/Oracle/build.sh first")

    def report(text):
        print(text, flush=True)

    started = time.perf_counter()
    try:
        test_selftest(args.oracle, report)
        test_rng(args.oracle, report)
        test_map_and_astar(args.oracle, seeds, report)
        test_protocol_edges(args.oracle, report)
        with tempfile.TemporaryDirectory() as tmpdir:
            configs = [("competition", None), ("fast-spawn", FAST_OVERLAY)]
            if not args.skip_dense:
                configs.append(("dense-powerups", DENSE_OVERLAY))
            for name, overlay in configs:
                test_games(args.oracle, name, overlay, seeds, args.ticks, args.search_cap, args.jobs, tmpdir, report)
    except CheckFailed as failure:
        print(f"FAILED: {failure}", flush=True)
        return 1
    print(f"ALL CHECKS PASSED in {time.perf_counter() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
