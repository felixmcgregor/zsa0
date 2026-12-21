#!/usr/bin/env python3
"""Random-walk bot for docs/BOT_PROTOCOL.md: every tick a uniformly random legal direction.

A direction is legal when the neighbouring cell (animals wrap around the map edges) is neither a
wall nor a cage. Set BOT_SEED to make the walk reproducible.
"""

import json
import os
import random
import sys
import time

MOVES = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}  # Up, Down, Left, Right
BLOCKED = "14"  # Wall, AnimalSpawn (nobody can walk into a cage)


def send(message):
    sys.stdout.write(json.dumps(message, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def choose(state, bot_id, rng):
    me = next((a for a in state["animals"] if a["id"].lower() == bot_id), None)
    if me is None:
        return None
    cells = state["cells"]
    height, width = len(cells), len(cells[0])
    legal = [
        action
        for action, (dx, dy) in MOVES.items()
        if cells[(me["y"] + dy) % height][(me["x"] + dx) % width] not in BLOCKED
    ]
    return rng.choice(legal) if legal else None


def main():
    seed = os.environ.get("BOT_SEED")
    rng = random.Random(int(seed)) if seed else random.Random()
    bot_id = ""
    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        kind = message.get("type")
        if kind == "init":
            bot_id = message["bot_id"].lower()
            send({"type": "ready", "name": "random"})
        elif kind == "state":
            started = time.perf_counter()
            action = choose(message, bot_id, rng)
            send(
                {
                    "type": "action",
                    "tick": message["tick"],
                    "action": action,
                    "ms": round((time.perf_counter() - started) * 1000, 3),
                }
            )
        elif kind == "end":
            break


if __name__ == "__main__":
    main()
