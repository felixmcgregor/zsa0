#!/usr/bin/env python3
"""Scavenger uses and points per bot, from the replays of one or more batches.

scripts/scavengers.py runs/engine/fourway-az [MORE_RUN_DIRS]   # reads RUN_DIR/replays/*.gz
"""

import glob
import gzip
import json
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor

SCAVENGER = 2  # docs/REPLAY_FORMAT.md


def read_game(path):
    """Names, Scavenger uses, points scored while one is active, and final scores, by seat."""
    with gzip.open(path, "rt") as fh:
        names = [p["name"] for p in json.loads(fh.readline())["players"]]
        uses, points, last, before = ([0] * len(names) for _ in range(4))
        for tick in map(json.loads, fh):
            if tick["type"] != "tick":
                continue
            for i, animal in enumerate(tick["state"]["animals"]):
                now = bool(animal["active"]) and animal["active"]["type"] == SCAVENGER
                uses[i] += now and not before[i]
                if now or before[i]:
                    points[i] += animal["score"] - last[i]
                before[i], last[i] = now, animal["score"]
    return names, uses, points, last


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for run in sys.argv[1:]:
        with ProcessPoolExecutor(6) as pool:
            games = list(pool.map(read_game, sorted(glob.glob(f"{run}/replays/*.gz"))))
        total = sum(sum(g[1]) for g in games)
        print(f"{run}: {len(games)} games, {total} Scavengers used")
        for bot in dict.fromkeys(n for g in games for n in g[0]):
            seats = [(g[1][i], g[2][i], g[3][i]) for g in games for i, n in enumerate(g[0]) if n == bot]
            uses = sum(u for u, _, _ in seats)
            print(
                f"  {bot:15s} {uses / len(seats):.2f} per game, {uses / max(total, 1):.0%} of all;"
                f" {sum(p for _, p, _ in seats) / max(uses, 1) / 1000:.0f}k points per use;"
                f" per game {st.mean(p for _, p, _ in seats) / 1000:.0f}k from Scavengers,"
                f" {st.mean(s - p for _, p, s in seats) / 1000:.0f}k from the rest"
            )


if __name__ == "__main__":
    main()
