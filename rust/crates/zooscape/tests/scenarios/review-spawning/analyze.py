#!/usr/bin/env python3
"""Evidence that the review-spawning scenarios hit their branches, from recorded replays
(runs/review-spawning/replays; every recorded state equalled the oracle's state).

    analyze.py [replay dir]
"""
import gzip
import json
import pathlib
import sys
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[6]
DIR = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs/review-spawning/replays"
POWER_UPS = "5678"


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        lines = [json.loads(line) for line in f]
    return lines[0], [line["state"] for line in lines[1:]]


def scenario(name):
    name = name.split("_seed")[0].replace("review-spawning_", "")
    for prefix in ("script-sc_powerup_under_animal",):
        if name.startswith(prefix):
            return prefix
    return name.rsplit("_rec", 1)[0]


def analyze(states):
    out = Counter()
    types = Counter()
    for t in range(1, len(states)):
        prev, cur = states[t - 1], states[t]
        tick = cur["tick"]
        animals = cur["animals"]
        n = len(cur["cells"])
        for y in range(n):
            pr, cr = prev["cells"][y], cur["cells"][y]
            if pr == cr:
                continue
            for x in range(n):
                if pr[x] in "02" and cr[x] in POWER_UPS:
                    out["spawns"] += 1
                    types[cr[x]] += 1
                    if pr[x] == "2":
                        out["spawn_on_pellet"] += 1
                    d2 = min((a["x"] - x) ** 2 + (a["y"] - y) ** 2 for a in animals)
                    out[f"spawn_min_dist2<={min(d2, 10)}" if d2 <= 9 else "spawn_min_dist2>=10"] += 1
                    if d2 == 0:
                        out["spawn_under_animal"] += 1
                    others = [(ox, oy) for oy in range(n) for ox in range(n)
                              if cur["cells"][oy][ox] in POWER_UPS and (ox, oy) != (x, y)]
                    cheb = min((max(abs(ox - x), abs(oy - y)) for ox, oy in others), default=None)
                    if cheb is not None and cheb <= 1:
                        out["spawn_adjacent_to_power_up"] += 1
                    if others and x <= 10 and y <= 10:
                        out["spawn_top_left_11x11_while_others_exist"] += 1
                    if others and (x > 10 or y > 10):
                        out["spawn_outside_top_left_while_others_exist"] += 1
        # power-up picked up / eaten by an animal that did not move this tick
        for i, a in enumerate(animals):
            b = prev["animals"][i]
            if (a["x"], a["y"]) == (b["x"], b["y"]) and prev["cells"][a["y"]][a["x"]] in POWER_UPS \
                    and cur["cells"][a["y"]][a["x"]] == "0":
                out["pickup_without_moving"] += 1
            if a["score"] < 0:
                out["negative_score_animal_ticks"] += 1
            act = a["active"]
            if act and act["type"] == 2:
                v = act["value"]
                x0, x1 = max(0, a["x"] - v), min(n - 1, a["x"] + v)
                y0, y1 = max(0, a["y"] - v), min(n - 1, a["y"] + v)
                box = [cur["cells"][yy][xx] for xx in range(x0, x1 + 1) for yy in range(y0, y1 + 1)]
                if "5" in box and "2" in box:
                    out["scavenger_box_with_pellets_and_power_pellets"] += 1
                if x0 > a["x"] - v or x1 < a["x"] + v or y0 > a["y"] - v or y1 < a["y"] + v:
                    out["scavenger_box_clipped"] += 1
        for key in ("ticks_until_powerup", "ticks_until_obstacle", "ticks_until_zookeeper"):
            if cur[key] <= 0:
                out[f"{key}<=0"] += 1
        past = sum(len(cells) for k, cells in cur["respawn"] if k < tick)
        if past:
            out["respawn_entries_in_the_past(max)"] = max(out["respawn_entries_in_the_past(max)"], past)
        same = [cells for k, cells in cur["respawn"] if k == tick]
        if same:
            out["respawn_key_equal_to_tick_left_after_tick"] += 1
        multi = sum(1 for k, cells in cur["respawn"] if len(cells) > 1)
        if multi:
            out["ticks_with_multi_pellet_respawn_lists"] += 1
        if cur["ticks_until_zookeeper"] != prev["ticks_until_zookeeper"]:
            out["zookeeper_timer_changed"] += 1
        out["zookeepers_max"] = max(out["zookeepers_max"], len(cur["zookeepers"]))
    out["ticks"] = len(states) - 1
    return out, types


def main():
    per = defaultdict(Counter)
    per_types = defaultdict(Counter)
    files = sorted(DIR.glob("*.replay.jsonl*"))
    for path in files:
        _, states = load(path)
        name = scenario(path.name)
        out, types = analyze(states)
        per[name]["games"] += 1
        for k, v in out.items():
            if k.endswith("(max)") or k == "zookeepers_max":
                per[name][k] = max(per[name][k], v)
            else:
                per[name][k] += v
        per_types[name].update(types)
        if name.startswith("script-sc_"):
            first, last = states[0], states[-1]
            if "banker" in name:
                print(f"{path.name}: init ticks_until_powerup={first['ticks_until_powerup']} "
                      f"ticks_until_obstacle={first['ticks_until_obstacle']}")
            if "last_pellet" in name or "one_cell" in name:
                print(f"{path.name}: ticks={last['tick']} pellets_left="
                      f"{sum(r.count('2') for r in last['cells'])} center={last['cells'][2][2]} "
                      f"rng_calls={[s['rng_calls'] for s in states]}")
            if "scavenger_corners" in name:
                for s in states[:7]:
                    print(f"  corners tick {s['tick']}: scores {[a['score'] for a in s['animals']]} "
                          f"streaks {[a['streak_mult'] for a in s['animals']]} "
                          f"active {[a['active'] for a in s['animals']]}")
            if "zk_max0" in name:
                print(f"{path.name}: ticks_until_zookeeper values "
                      f"{sorted({s['ticks_until_zookeeper'] for s in states})}, zookeepers "
                      f"{sorted({len(s['zookeepers']) for s in states})}")
    for name in sorted(per):
        print(f"== {name}: " + ", ".join(f"{k}={v}" for k, v in sorted(per[name].items())))
        if per_types[name]:
            print(f"   power-up types spawned (cell digit): {dict(sorted(per_types[name].items()))}")


if __name__ == "__main__":
    main()
