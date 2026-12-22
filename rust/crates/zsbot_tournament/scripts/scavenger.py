#!/usr/bin/env python3
"""Scavenger windows in replays: where each Scavenger was used and what it was worth.

usage: scavenger.py REPLAY.jsonl.gz [...] [--seat-kind uct]  (or a run name: T1 -> all replays)

For every activation (power_ups_used +1 while holding a Scavenger) prints: the seat's bot, tick,
ticks held, the pellets in the 11x11 box at the activation cell and over the 5 active ticks
(power pellets count 10, as the engine scores them x10), the points gained, the best box
reachable (path distance <= 10 with wrap) at activation, and whether a capture happened inside
the window. A summary per bot follows, with: activations after tick 1995 (window cut by the game
end), Scavengers still held at the end, and, at every Scavenger spawn, which item (if any) each
bot held (a held item blocks picking up another).
"""

import glob
import gzip
import json
import sys
from collections import defaultdict, deque

PELLET, POWER_PELLET, WALL, ANIMAL_SPAWN, SCAVENGER = 2, 5, 1, 4, 7
HELD = {None: "none", 1: "cloak", 2: "scavenger", 3: "moose_juice"}


def box(cells, w, h, x, y, r=5):
    n = 0
    for dy in range(-r, r + 1):
        yy = y + dy
        if yy < 0 or yy >= h:
            continue
        row = yy * w
        for dx in range(-r, r + 1):
            xx = x + dx
            if xx < 0 or xx >= w:
                continue
            c = cells[row + xx]
            if c == PELLET:
                n += 1
            elif c == POWER_PELLET:
                n += 10
    return n


def bfs(cells, w, h, x, y, maxd):
    dist = {(x, y): 0}
    q = deque([(x, y)])
    while q:
        cx, cy = q.popleft()
        d = dist[(cx, cy)]
        if d >= maxd:
            continue
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = (cx + dx) % w, (cy + dy) % h
            c = cells[ny * w + nx]
            if c in (WALL, ANIMAL_SPAWN) or (nx, ny) in dist:
                continue
            dist[(nx, ny)] = d + 1
            q.append((nx, ny))
    return dist


def analyse(path):
    lines = [json.loads(line) for line in gzip.open(path, "rt")]
    header = lines[0]
    players = [p["kind"] for p in header["players"]]
    ticks = [line["state"] for line in lines if line["type"] == "tick"]
    for t in ticks:  # rows of digit strings -> flat list of ints
        t["cells"] = [ord(ch) - 48 for row in t["cells"] for ch in row]
    w = h = int(len(ticks[0]["cells"]) ** 0.5)
    out = []
    picked = {}
    spawns = []
    for k in range(1, len(ticks)):
        p, c = ticks[k - 1], ticks[k]
        new_scav = sum(1 for a, b in zip(p["cells"], c["cells"]) if b == SCAVENGER and a != SCAVENGER)
        for _ in range(new_scav):
            spawns.append({"replay": path, "tick": c["tick"],
                           "held": [(players[s], a["held"]) for s, a in enumerate(c["animals"])]})
        for s, (ap, ac) in enumerate(zip(p["animals"], c["animals"])):
            if ac["held"] is not None and ac["held"] != ap["held"]:
                picked[s] = c["tick"]
            if ac["power_ups_used"] > ap["power_ups_used"] and ap["held"] == 2:
                # activation at tick c; window = this tick and the next 4
                x, y = ac["x"], ac["y"]
                b0 = box(p["cells"], w, h, x, y)
                win = []
                captured = False
                for j in range(k, min(k + 5, len(ticks))):
                    a = ticks[j]["animals"][s]
                    win.append(box(ticks[j - 1]["cells"], w, h, a["x"], a["y"]))
                    if ticks[j]["animals"][s]["captured"] > ticks[j - 1]["animals"][s]["captured"]:
                        captured = True
                end = min(k + 4, len(ticks) - 1)
                pts = ticks[end]["animals"][s]["score"] - p["animals"][s]["score"]
                reach = bfs(p["cells"], w, h, ap["x"], ap["y"], 10)
                best = max(box(p["cells"], w, h, xx, yy) for (xx, yy) in reach)
                out.append({"replay": path, "seat": s, "bot": players[s], "tick": c["tick"],
                            "held": c["tick"] - picked.get(s, c["tick"]), "box_at_use": b0,
                            "box_window": win, "points": pts, "best_box_10": best,
                            "captured": captured})
    end = [(players[s], a["held"]) for s, a in enumerate(ticks[-1]["animals"])]
    return out, spawns, end


def main():
    args = sys.argv[1:]
    paths = []
    for a in args:
        if a.endswith(".gz"):
            paths.append(a)
        else:
            paths += sorted(glob.glob(f"/home/felix/personal/zsa0/runs/tournament/{a}/replays/*/*.replay.jsonl.gz"))
    rows, spawns, ends = [], [], []
    for p in paths:
        r, sp, e = analyse(p)
        rows += r
        spawns += sp
        ends += e
    by = defaultdict(list)
    for r in rows:
        by[r["bot"]].append(r)
        if len(paths) <= 3:
            print(f"{r['bot']:<22} t{r['tick']:>5} held {r['held']:>4}  box at use {r['box_at_use']:>3}  window {r['box_window']}"
                  f"  best within 10 {r['best_box_10']:>3}  points {r['points']:>6}{'  CAPTURED' if r['captured'] else ''}")
    print(f"{'bot':<22}{'uses':>6}{'points/use':>12}{'box at use':>12}{'mean window box':>17}{'best box <=10':>15}"
          f"{'held ticks':>12}{'captured':>10}")
    for bot, rs in sorted(by.items()):
        n = len(rs)
        print(f"{bot:<22}{n:>6}{sum(r['points'] for r in rs) / n:>12.0f}{sum(r['box_at_use'] for r in rs) / n:>12.1f}"
              f"{sum(sum(r['box_window']) / max(1, len(r['box_window'])) for r in rs) / n:>17.1f}"
              f"{sum(r['best_box_10'] for r in rs) / n:>15.1f}{sum(r['held'] for r in rs) / n:>12.1f}"
              f"{sum(1 for r in rs if r['captured']):>10}")
    print()
    print(f"{'bot':<22}{'held p50':>9}{'held p90':>9}{'held max':>9}{'used >t1995':>12}{'held at end':>12}"
          f"   item held at Scavenger spawns (share of bot-spawns)")
    for bot in sorted(set(b for b, _ in ends) | set(by)):
        hs = sorted(r["held"] for r in by.get(bot, []))
        q = (lambda f: hs[int(f * (len(hs) - 1))]) if hs else (lambda f: 0)
        late = sum(1 for r in by.get(bot, []) if r["tick"] > 1995)
        at_end = sum(1 for b, h in ends if b == bot and h == 2)
        cnt = defaultdict(int)
        tot = 0
        for e in spawns:
            for b, h in e["held"]:
                if b == bot:
                    cnt[HELD.get(h, str(h))] += 1
                    tot += 1
        held_txt = "  ".join(f"{k} {100 * cnt[k] / max(1, tot):.1f}%" for k in ["none", "cloak", "moose_juice", "scavenger"])
        print(f"{bot:<22}{q(0.5):>9}{q(0.9):>9}{(hs[-1] if hs else 0):>9}{late:>12}{at_end:>12}   {held_txt}  (n={tot})")


if __name__ == "__main__":
    main()
