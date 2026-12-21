#!/usr/bin/env python3
"""Smoke test for BotBridge: replays a real tournament match log through the bridge.

Plays the driver side of docs/BOT_PROTOCOL.md for one animal of a recorded game (the bot computes
its moves as if it were that animal; the game itself of course follows the recording) and checks

  * every stdout line is a valid protocol line (ready, then exactly one action per state),
  * actions are 1..5 or null and carry the tick they answer,
  * stdout carries nothing else, for at least --min-states consecutive states,
  * the bridge exits cleanly on "end" and writes nothing into the directory it was started in,

and reports the bot's own think time, exceptions it threw and what it answered.

Logs: EC2025_submit/*_match_*.json, gzip-compressed JSON lines despite the name. Two formats are
understood: one full engine state per line, and the newer {"type":"full"|"diff","data":...} lines
(jsondiffpatch deltas, with Cells stored as the engine's Cells[x][y] array).

Standard library only:  python3 dotnet/BotBridge/smoke_test.py [--log FILE] [--animal WHO]
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DEFAULT_BRIDGE = os.path.join(REPO, "dotnet", "out", "botbridge", "BotBridge.dll")
DEFAULT_LOG_DIR = os.path.join(os.path.dirname(REPO), "EC2025_submit")

ACTION_NAMES = {1: "Up", 2: "Down", 3: "Left", 4: "Right", 5: "UseItem", None: "null"}
# What each direction does to (x, y); the engine's Up is y - 1.
MOVES = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}


# --------------------------------------------------------------------------- reading the logs


def open_log(path):
    with open(path, "rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    opener = gzip.open if gz else open
    return opener(path, "rt", encoding="utf-8-sig")


def is_diff_log(path):
    with open_log(path) as f:
        for line in f:
            if line.strip():
                return "type" in json.loads(line)
    return False


def default_log():
    """The largest full-state (non-diff) match log."""
    paths = glob.glob(os.path.join(DEFAULT_LOG_DIR, "*_match_*.json"))
    for path in sorted(paths, key=os.path.getsize, reverse=True):
        if not is_diff_log(path):
            return path
    sys.exit(f"no full-state match log found in {DEFAULT_LOG_DIR}")


_DELETED = object()


def apply_delta(value, delta):
    """jsondiffpatch delta, as far as the engine's logger uses it (no moves, no text diffs)."""
    if isinstance(delta, list):
        if len(delta) == 1:
            return delta[0]
        if len(delta) == 2:
            return delta[1]
        if len(delta) == 3 and delta[2] == 0:
            return _DELETED
        raise ValueError(f"unsupported delta {delta!r:.80}")
    if delta.get("_t") == "a":
        out = list(value)
        removed = [int(k[1:]) for k in delta if k != "_t" and k.startswith("_")]
        for i in sorted(removed, reverse=True):
            if delta[f"_{i}"][2] != 0:
                raise ValueError("array moves are not supported")
            del out[i]
        added = [(int(k), d) for k, d in delta.items() if k[0] != "_" and isinstance(d, list) and len(d) == 1]
        for i, d in sorted(added):
            out.insert(i, d[0])
        for k, d in delta.items():
            if k[0] != "_" and not (isinstance(d, list) and len(d) == 1):
                out[int(k)] = apply_delta(out[int(k)], d)
        return out
    out = dict(value)
    for k, d in delta.items():
        v = apply_delta(out.get(k), d)
        if v is _DELETED:
            out.pop(k, None)
        else:
            out[k] = v
    return out


def engine_states(path):
    """One engine-format state (TimeStamp, Tick, Cells, Animals, Zookeepers) per tick."""
    state = None
    with open_log(path) as f:
        for line in f:
            if not line.strip():
                continue
            msg = json.loads(line)
            if "type" in msg and "data" in msg:
                state = msg["data"] if msg["type"] == "full" else apply_delta(state, msg["data"])
                yield state
            else:
                yield msg


def to_protocol(state):
    """Engine state -> protocol "state" message."""
    cells = state["Cells"]
    if cells and isinstance(cells[0], dict):
        width = max(c["X"] for c in cells) + 1
        height = max(c["Y"] for c in cells) + 1
        grid = [[None] * width for _ in range(height)]
        for c in cells:
            grid[c["Y"]][c["X"]] = c["Content"]
    else:
        width, height = len(cells), len(cells[0])
        grid = [[cells[x][y] for x in range(width)] for y in range(height)]
    if any(v is None for row in grid for v in row):
        raise ValueError(f"tick {state['Tick']}: incomplete cell list")

    def active(p):
        return None if p is None else {"type": p["Type"], "ticks": p["TicksRemaining"], "value": p["Value"]}

    msg = {
        "type": "state",
        "tick": state["Tick"],
        "cells": ["".join(str(v) for v in row) for row in grid],
        "animals": [
            {
                "id": a["Id"],
                "nickname": a.get("Nickname") or "",
                "x": a["X"],
                "y": a["Y"],
                "spawn_x": a["SpawnX"],
                "spawn_y": a["SpawnY"],
                "score": a["Score"],
                "captured": a["CapturedCounter"],
                "distance": a["DistanceCovered"],
                "viable": a["IsViable"],
                "held": a.get("HeldPowerUp"),
                "active": active(a.get("ActivePowerUp")),
            }
            for a in state["Animals"]
        ],
        "zookeepers": [
            {
                "id": z["Id"],
                "nickname": z.get("Nickname") or "",
                "x": z["X"],
                "y": z["Y"],
                "spawn_x": z["SpawnX"],
                "spawn_y": z["SpawnY"],
            }
            for z in state["Zookeepers"]
        ],
    }
    # Catches a transposed grid: nobody ever stands inside a wall.
    for who in msg["animals"] + msg["zookeepers"]:
        if msg["cells"][who["y"]][who["x"]] == "1":
            raise ValueError(f"tick {state['Tick']}: {who['id']} stands on a wall; grid transposed?")
    return msg


def pick_animal(first_state, who):
    animals = first_state["animals"]
    if who is None:
        # Prefer the entrant over the engine's ReferenceBot fillers.
        for a in animals:
            if a["nickname"] != "ReferenceBot":
                return a
        return animals[0]
    for a in animals:
        if who.lower() == a["id"].lower():
            return a
    if who.isdigit() and int(who) < len(animals):
        return animals[int(who)]
    for a in animals:
        if who == a["nickname"]:
            return a
    sys.exit(f"--animal {who}: not an id, index or nickname in this log ({[(a['id'], a['nickname']) for a in animals]})")


# --------------------------------------------------------------------------- talking to the bridge


def pump(stream, sink):
    for line in iter(stream.readline, b""):
        sink.put(line)
    sink.put(None)


def check_ready(obj):
    if set(obj) != {"type", "name"} or obj["type"] != "ready":
        return "not a ready message"
    if not isinstance(obj["name"], str) or not obj["name"]:
        return "ready.name is not a non-empty string"
    return None


def check_action(obj, tick):
    if set(obj) != {"type", "tick", "action", "ms"} or obj["type"] != "action":
        return "not an action message with exactly type/tick/action/ms"
    if type(obj["tick"]) is not int or obj["tick"] != tick:
        return f"tick {obj['tick']!r}, expected {tick}"
    if obj["action"] is not None and (type(obj["action"]) is not int or not 1 <= obj["action"] <= 5):
        return f"action {obj['action']!r} is not null or 1..5"
    if type(obj["ms"]) not in (int, float) or not math.isfinite(obj["ms"]) or obj["ms"] < 0:
        return f"ms {obj['ms']!r} is not a non-negative number"
    return None


def parse_line(raw):
    """A protocol line is one JSON object, UTF-8, newline-terminated, nothing else."""
    if not raw.endswith(b"\n"):
        raise ValueError("line is not newline-terminated")
    body = raw[:-1]
    if any(b < 0x20 for b in body):
        raise ValueError("control characters (escape sequences?) on stdout")
    obj = json.loads(body.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("not a JSON object")
    return obj


def percentile(sorted_values, p):
    if not sorted_values:
        return float("nan")
    k = (len(sorted_values) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def summary(values):
    s = sorted(values)
    return (
        f"mean {sum(s) / len(s):.2f}  p50 {percentile(s, 50):.2f}  p95 {percentile(s, 95):.2f}  "
        f"p99 {percentile(s, 99):.2f}  max {s[-1]:.2f}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", help="match log (default: the largest full-state log in EC2025_submit)")
    ap.add_argument("--animal", help="id, index or nickname of the animal to play (default: first non-ReferenceBot)")
    ap.add_argument("--bridge", default=DEFAULT_BRIDGE, help="BotBridge.dll (default: %(default)s)")
    ap.add_argument("--dotnet", default=None, help="dotnet host (default: ~/.dotnet/dotnet or PATH)")
    ap.add_argument("--max-states", type=int, default=0, help="stop after this many states (0 = whole log)")
    ap.add_argument("--min-states", type=int, default=1000, help="fail if fewer states were answered cleanly")
    ap.add_argument("--pace-ms", type=float, default=0, help="minimum time between states (0 = as fast as the bot answers)")
    ap.add_argument("--log-stderr", action="store_true", help="run the bridge with --log-stderr and require bot output on stderr")
    ap.add_argument("--stderr-out", help="write the bridge's stderr to this file")
    ap.add_argument("--actions-out", help="write one {tick, action, ms} JSON line per state to this file")
    ap.add_argument("--timeout", type=float, default=60, help="seconds to wait for any single reply")
    args = ap.parse_args()

    log = args.log or default_log()
    dotnet = args.dotnet or shutil.which("dotnet", path=os.path.expanduser("~/.dotnet") + os.pathsep + os.environ.get("PATH", ""))
    if not dotnet:
        sys.exit("dotnet not found")
    if not os.path.exists(args.bridge):
        sys.exit(f"{args.bridge} not found; run dotnet/BotBridge/build.sh first")
    # The bridge is started in an empty directory of its own, so relative paths must not survive.
    bridge = os.path.abspath(args.bridge)
    if os.sep in dotnet:
        dotnet = os.path.abspath(dotnet)

    scratch = tempfile.mkdtemp(prefix="botbridge-smoke-")
    try:
        return run(args, log, dotnet, bridge, scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def run(args, log, dotnet, bridge, scratch):
    failures = []
    launch_dir = os.path.join(scratch, "launch")  # must stay empty
    work_dir = os.path.join(scratch, "work")  # where the bot may drop files
    os.mkdir(launch_dir)

    cmd = [dotnet, bridge, "--workdir", work_dir] + (["--log-stderr"] if args.log_stderr else [])
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=launch_dir)
    out_q, err_q = queue.Queue(), queue.Queue()
    threading.Thread(target=pump, args=(proc.stdout, out_q), daemon=True).start()
    threading.Thread(target=pump, args=(proc.stderr, err_q), daemon=True).start()

    def send(obj):
        proc.stdin.write(json.dumps(obj, separators=(",", ":")).encode("utf-8") + b"\n")
        proc.stdin.flush()

    def receive():
        try:
            raw = out_q.get(timeout=args.timeout)
        except queue.Empty:
            raise RuntimeError(f"no reply within {args.timeout} s")
        if raw is None:
            raise RuntimeError("bridge closed stdout")
        return parse_line(raw)

    replies = []  # (tick, action, ms)
    round_trips = []
    played = []  # (tick, my x, my y) per state sent
    me = None
    clean_lines = 0
    states = (to_protocol(s) for s in engine_states(log))
    try:
        first = next(states)
        me = pick_animal(first, args.animal)
        send({"type": "init", "bot_id": me["id"], "tick_ms": 200})
        error = check_ready(receive())
        if error:
            raise RuntimeError(f"ready: {error}")
        clean_lines += 1
        ready_at = time.perf_counter()

        state = first
        last_sent = 0.0
        while state is not None:
            payload = state
            mine = next(a for a in payload["animals"] if a["id"] == me["id"])
            if args.pace_ms:
                time.sleep(max(0.0, last_sent + args.pace_ms / 1000.0 - time.perf_counter()))
            last_sent = time.perf_counter()
            send(payload)
            reply = receive()
            round_trips.append((time.perf_counter() - last_sent) * 1000.0)
            error = check_action(reply, payload["tick"])
            if error:
                raise RuntimeError(f"tick {payload['tick']}: {error}: {reply!r}")
            clean_lines += 1
            replies.append((reply["tick"], reply["action"], float(reply["ms"])))
            played.append((payload["tick"], mine["x"], mine["y"], len(payload["cells"][0]), len(payload["cells"])))
            if args.max_states and len(replies) >= args.max_states:
                break
            state = next(states, None)
        elapsed = time.perf_counter() - ready_at

        send({"type": "end"})
        proc.stdin.close()
        try:
            code = proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise RuntimeError("bridge did not exit within 20 s of 'end'")
        if code != 0:
            failures.append(f"bridge exit code {code}")
        extra = []
        while (raw := out_q.get(timeout=10)) is not None:
            extra.append(raw)
        if extra:
            failures.append(f"{len(extra)} unexpected stdout line(s) after the last reply: {extra[0]!r:.120}")
    except (RuntimeError, ValueError, StopIteration, BrokenPipeError, queue.Empty) as e:
        failures.append(f"{type(e).__name__}: {e}")
        proc.kill()
        elapsed = float("nan")

    proc.wait()
    stderr_lines = []
    while True:
        try:
            raw = err_q.get(timeout=10)
        except queue.Empty:
            break
        if raw is None:
            break
        stderr_lines.append(raw.decode("utf-8", "replace"))
    if args.stderr_out:
        with open(args.stderr_out, "w", encoding="utf-8") as f:
            f.writelines(stderr_lines)
    if args.actions_out:
        with open(args.actions_out, "w", encoding="utf-8") as f:
            for tick, action, ms in replies:
                f.write(json.dumps({"tick": tick, "action": action, "ms": ms}) + "\n")

    # ---------------------------------------------------------------- checks on the whole run
    if len(replies) < args.min_states:
        failures.append(f"only {len(replies)} states answered cleanly, need {args.min_states}")
    stray = os.listdir(launch_dir)
    if stray:
        failures.append(f"bridge wrote into the directory it was started in: {stray[:5]}")
    dropped = os.listdir(work_dir) if os.path.isdir(work_dir) else []
    threw = [line for line in stderr_lines if "ProcessState threw" in line]
    bridge_notes = [line for line in stderr_lines if line.startswith("[botbridge]") and "ProcessState threw" not in line]
    if args.log_stderr and not any("Sending command" in line for line in stderr_lines):
        failures.append("--log-stderr: no bot output arrived on stderr")
    leaked = [line for line in stderr_lines if not line.startswith("[botbridge] ")]
    if not args.log_stderr and leaked:
        failures.append(f"{len(leaked)} stderr line(s) that are not bridge diagnostics, without --log-stderr: {leaked[0]!r:.120}")

    # ---------------------------------------------------------------- report
    print(f"log        {log}")
    print(f"bridge     {' '.join(cmd)}")
    if me:
        print(f"playing    {me['nickname']!r} {me['id']}")
    print(f"states     {len(replies)} answered, {clean_lines} consecutive clean stdout lines (1 ready + actions), {elapsed:.1f} s")
    if replies:
        think = [ms for _, _, ms in replies]
        print(f"think ms   {summary(think)}   (bot's own ProcessState time)")
        if len(think) > 1:
            print(f"           first state {think[0]:.2f}, second {think[1]:.2f}; without the first: max {max(think[1:]):.2f}")
        print("           over budget: " + ", ".join(f">{b} ms: {sum(ms > b for ms in think)}" for b in (20, 50, 100, 150, 200)))
        print(f"roundtrip  {summary(round_trips)}   (driver wall clock, includes bridge parsing)")
        counts = {}
        for _, action, _ in replies:
            counts[action] = counts.get(action, 0) + 1
        print("actions    " + ", ".join(f"{ACTION_NAMES[a]} {counts.get(a, 0)}" for a in (1, 2, 3, 4, 5, None)))

        # How often the bridged bot wants the step the recorded animal actually took next. Only
        # meaningful when that animal was this bot; even then old builds, its random tie-breaks
        # and command latency in the real game keep it below 100 %.
        same = moved = 0
        for i in range(len(replies) - 1):
            action = replies[i][1]
            _, x0, y0, w, h = played[i]
            _, x1, y1, _, _ = played[i + 1]
            if action in MOVES and (x0, y0) != (x1, y1):
                dx, dy = MOVES[action]
                moved += 1
                same += ((x0 + dx) % w, (y0 + dy) % h) == (x1, y1)
        if moved:
            print(
                f"vs. log    bot's direction == the recorded animal's next step in {same}/{moved} "
                f"({100.0 * same / moved:.1f} %) of moving ticks (informational: the recording may be another bot or build)"
            )

    print(f"exceptions {len(threw)} ProcessState exception(s) reported on stderr (each answered with null)")
    kinds = {}
    for line in threw:
        kind = line.split("ProcessState threw: ", 1)[1].split(":", 1)[0]
        tick = line.split("tick ", 1)[1].split(":", 1)[0]
        kinds.setdefault(kind, []).append(tick)
    for kind, ticks in kinds.items():
        print(f"           {kind}: {len(ticks)} (ticks {', '.join(ticks[:12])}{' ...' if len(ticks) > 12 else ''})")
    for line in bridge_notes[:10]:
        print(f"bridge     {line.rstrip()}")
    print(f"stderr     {len(stderr_lines)} line(s)")
    print(f"files      launch dir: {len(stray)}, bot workdir: {len(dropped)} {dropped[:5] if dropped else ''}")

    for f in failures:
        print(f"FAIL       {f}")
    print("RESULT     " + ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
