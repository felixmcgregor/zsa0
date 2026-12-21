#!/usr/bin/env python3
"""Greedy bot for docs/BOT_PROTOCOL.md: walk to the nearest thing worth picking up.

Breadth-first search from the animal's cell (animals wrap around the map edges; walls and cages
block) to the nearest pellet, power pellet or power-up, and take the first step of that path.
A held power-up is used immediately. It ignores zookeepers and other animals entirely.
"""

import json
import sys
import time
from collections import deque

MOVES = ((1, 0, -1), (2, 0, 1), (3, -1, 0), (4, 1, 0))  # (action, dx, dy): Up, Down, Left, Right
USE_ITEM = 5
BLOCKED = "14"  # Wall, AnimalSpawn (nobody can walk into a cage)
TARGETS = "25678"  # Pellet, PowerPellet, ChameleonCloak, Scavenger, BigMooseJuice


def send(message):
    sys.stdout.write(json.dumps(message, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def first_step_to_nearest_target(cells, x, y):
    """Action of the first step of a shortest path to the nearest target, or None."""
    height, width = len(cells), len(cells[0])
    seen = {(x, y)}
    queue = deque()
    for action, dx, dy in MOVES:
        nx, ny = (x + dx) % width, (y + dy) % height
        if cells[ny][nx] not in BLOCKED and (nx, ny) not in seen:
            seen.add((nx, ny))
            queue.append((nx, ny, action))
    while queue:
        cx, cy, first = queue.popleft()
        if cells[cy][cx] in TARGETS:
            return first
        for _, dx, dy in MOVES:
            nx, ny = (cx + dx) % width, (cy + dy) % height
            if cells[ny][nx] not in BLOCKED and (nx, ny) not in seen:
                seen.add((nx, ny))
                queue.append((nx, ny, first))
    return None


def choose(state, bot_id):
    me = next((a for a in state["animals"] if a["id"].lower() == bot_id), None)
    if me is None:
        return None
    if me["held"] is not None:
        # The engine repeats an animal's last command; the direction sent on the next tick keeps
        # a repeated UseItem from mattering.
        return USE_ITEM
    return first_step_to_nearest_target(state["cells"], me["x"], me["y"])


def main():
    bot_id = ""
    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        kind = message.get("type")
        if kind == "init":
            bot_id = message["bot_id"].lower()
            send({"type": "ready", "name": "greedy"})
        elif kind == "state":
            started = time.perf_counter()
            action = choose(message, bot_id)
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
