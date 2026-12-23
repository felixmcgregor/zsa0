#!/usr/bin/env python3
"""Builds docs/how-the-bots-think.html from scripts/figures/think.html and scripts/figures/think.json.

    python3 scripts/figures/think.py                         # build the page from the stored numbers
    .venv/bin/python scripts/figures/think.py --refresh      # first recompute the numbers from runs/

What --refresh needs (git-ignored, so only on the machine that made it):
  runs/arena/az-final/   games of the final AlphaZero network, `explain/` with replays
  runs/az/night/bench/sp-gpu/   176 self-play games of the final network, never trained on
  runs/az/compute/moves/moves.json   from scripts/move_times.py
and `zs-az-explain`:
  cd rust && CARGO_TARGET_DIR=target-az cargo build --release -p zsbot_az \\
      --features sister,uct,macro,beam --bin zs-az-explain
"""

import argparse
import gzip
import json
import math
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATA, TEMPLATE, PAGE = HERE / "think.json", HERE / "think.html", ROOT / "docs/how-the-bots-think.html"
MODEL = ROOT / "models/alphazero-gen17.safetensors"
FINAL = ROOT / "runs/arena/az-final"
# (name, game, AlphaZero's seat, tick, ticks to play back)
MOMENTS = [("caught", "g0000_seed97200", 0, 276, 24), ("junction", "g0000_seed97200", 0, 873, 0),
           ("escape", "g0002_seed97202", 2, 842, 0)]


def moments():
    out = {}
    for name, game, seat, tick, after in MOMENTS:
        replay = FINAL / f"explain/replays/{game}.replay.jsonl.gz"
        cmd = [ROOT / "rust/target-az/release/zs-az-explain", "--model", MODEL, "--replay", replay,
               "--seat", seat, "--ticks", tick]
        done = subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True)
        m = json.loads(done.stdout)["moments"][0]
        with gzip.open(replay, "rt") as fh:
            states = {j["state"]["tick"]: j["state"] for j in map(json.loads, fh) if j["type"] == "tick"}
        m["home"] = [states[tick]["animals"][seat]["spawn_x"], states[tick]["animals"][seat]["spawn_y"]]
        frames, before = [], states[tick]["cells"]
        for t in range(tick, tick + after + 1):
            s = states[t]
            changed = [[x, y, int(c)] for y, (a, b) in enumerate(zip(before, s["cells"]))
                       for x, (o, c) in enumerate(zip(a, b)) if o != c]
            before = s["cells"]
            me = s["animals"][seat]
            frames.append({"animals": [[a["x"], a["y"]] for a in s["animals"]], "score": me["score"],
                           "zookeepers": [[z["x"], z["y"]] for z in s["zookeepers"]], "changed": changed,
                           "held": me["held"], "active": me["active"]})
        m["frames"] = frames if after else []
        out[name] = m
    return out


def strength():
    """The final network with more and more search: the same 64 simulator maps, three sisterbottinas."""
    out = []
    for tries, folder in ((0, "vs-sister-policy1"), (16, "vs-sister-sims16"), (64, "vs-sister-64"), (300, "vs-sister")):
        games = [json.loads(line) for line in open(FINAL / folder / "results.jsonl")]
        lead, wins = [], 0
        for g in games:
            mine = next(s for s in g["seats"] if ":az:" in s["spec"])
            lead.append(mine["score"] - st.mean(s["score"] for s in g["seats"] if s is not mine))
            wins += mine["placement"] == 1
        half = 1.9983 * st.stdev(lead) / math.sqrt(len(lead))  # Student t, 63 degrees of freedom
        out.append({"tries": tries, "games": len(games), "lead": round(st.mean(lead)), "half": round(half), "wins": wins})
    return out


def network(sample=30_000):
    """What the final network relies on and how right it is, on self-play games it never saw."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(ROOT / "src"))
    from zsa0.az import safetensors
    from zsa0.az.shards import load_dirs

    rng = np.random.default_rng(0)
    w = {k: torch.tensor(np.array(v)) for k, v in safetensors.load(MODEL)[0].items()}
    ds = load_dirs([ROOT / "runs/az/night/bench/sp-gpu"])
    scalars, layers = ds.layout["scalars"], ds.layout["planes"]
    at = scalars.index

    def dense(x, name):
        return F.linear(x, w[f"{name}.weight"], w[f"{name}.bias"])

    def conv(x, name):
        return F.conv2d(x, w[f"{name}.weight"], w[f"{name}.bias"], padding=1)

    def forward(p, s):
        x = F.relu(conv(p, "stem") + dense(s, "inject")[:, :, None, None])
        x = F.relu(x + conv(F.relu(conv(x, "blocks.0.conv1")), "blocks.0.conv2"))
        r = x.shape[-1] // 2
        near = [x[:, :, r, r], x[:, :, r - 1, r], x[:, :, r + 1, r], x[:, :, r, r - 1], x[:, :, r, r + 1]]
        h = F.relu(dense(torch.cat([x.mean((2, 3)), x.amax((2, 3)), *near, F.relu(dense(s, "embed"))], 1), "fc"))
        return dense(h, "policy"), dense(h, "value"), dense(h, "aux")

    def softmax(x):
        e = np.exp(x - x.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def answers(p, s, legal):
        """Chance of every move, chance of every place, points to come."""
        parts = []
        with torch.no_grad():
            for i in range(0, len(p), 4096):
                parts.append([y.numpy() for y in forward(*(torch.from_numpy(a[i:i + 4096].astype(np.float32)) for a in (p, s)))])
        move, place, aux = (np.concatenate(x) for x in zip(*parts))
        return softmax(np.where(legal, move, -1e9)), softmax(place), aux[:, 3] * 20_000

    full = np.flatnonzero((ds.policy_weight > 0) & (ds.meta[:, 1] > 5))
    idx = np.sort(rng.choice(full, sample, replace=False))
    p, s = ds.planes[idx], ds.scalars[idx]
    legal = ((ds.legal[idx][:, None] >> np.arange(5)) & 1).astype(bool)
    move, place, points = answers(p, s, legal)
    choice = legal.sum(1) > 1

    def has(*parts):
        return [i for i, n in enumerate(scalars) if any(x in n for x in parts)]

    groups = {
        "Food nearby": (["pellet", "power_pellet", "respawn"], has(".near_pellet", ".p6", ".p12", ".p24", "nearest_pellet", "pellets_left")),
        "Other animals": (["opp0", "opp1", "opp2", "territory"], [i for i in has("opp", ".terr12") if "score_diff" not in scalars[i]]),
        "Zookeepers": (["zookeeper", "danger", "chaser"], has("zk", ".danger", "zookeepers")),
        "Walls and distances": (["wall", "my_dist"], has(".legal")),
        "Power-ups, now and next": (["cloak", "scavenger", "bmj", "power_pellet"], has("pu.", "pu_", ".near_power", ".to_", ".race")),
        "Its direction": ([], has("me.dir_")),
        "Scores and rank": ([], has("rank", "tied", "me.score", "score_diff")),
        "The clock": ([], has("tick", "endgame")[:0] + [at("tick"), at("endgame")]),
        "The item it holds": ([], has("me.held", "me.active")),
    }
    scramble = []
    for name, (planes, numbers) in groups.items():
        other = rng.permutation(len(p))
        p2, s2 = p.copy(), s.copy()
        for q in planes:
            p2[:, layers.index(q)] = p[other][:, layers.index(q)]
        s2[:, numbers] = s[other][:, numbers]
        m2, w2, r2 = answers(p2, s2, legal)
        scramble.append({"what": name, "move": float((m2.argmax(1) != move.argmax(1))[choice].mean()),
                         "place": float((w2.argmax(1) != place.argmax(1)).mean()), "points": float(np.abs(r2 - points).mean())})

    # Its own price list: the same positions, with one input changed.
    def change(where, **values):
        s2 = s[where].astype(np.float32)
        for k, v in values.items():
            s2[:, at("me." + k)] = v
        m2 = answers(p[where], s2, legal[where])
        return [round(float((m2[2] - points[where]).mean())), round(float((m2[1] - place[where])[:, 0].mean()), 3)]

    empty = (s[:, has("me.held", "me.active_scav")] == 0).all(1) & (s[:, at("tick")] < 0.9) & (s[:, at("me.caged")] == 0)
    prices = {"positions": int(empty.sum()), "scavenger": change(empty, held_scav=1), "cloak": change(empty, held_cloak=1),
              "juice": change(empty, held_bmj=1), "streak": [-v for v in change(s[:, at("me.streak")] > 0.99, streak=0)]}

    # "I have a 70 % chance to win": how often is that right? And is it better than the scoreboard?
    every = np.flatnonzero(ds.meta[:, 1] % 20 == 0)
    win = answers(ds.planes[every], ds.scalars[every], np.ones((len(every), 5), bool))[1]
    real, tick, game = ds.placement[every], ds.meta[every, 1], ds.game_uid[every]
    ids = np.unique(game)
    draws = rng.integers(0, len(ids), (400, len(ids)))
    calibration = []
    for k in range(10):
        m = np.minimum((win[:, 0] * 10).astype(int), 9) == k
        won = np.array([(real[m & (game == g)] == 0).sum() for g in ids])
        n = np.array([(m & (game == g)).sum() for g in ids])
        lo, hi = np.percentile(won[draws].sum(1) / np.maximum(1, n[draws].sum(1)), [2.5, 97.5])
        calibration.append([round(float(x), 4) for x in (win[m, 0].mean(), won.sum() / n.sum(), lo, hi)] + [int(m.sum())])
    rank = np.round(ds.scalars[every][:, at("rank")].astype(np.float32) * 3).astype(int)
    order = [[lo, *(round(float((x == real)[(tick >= lo) & (tick < lo + 200)].mean()), 3) for x in (win.argmax(1), rank))]
             for lo in range(0, 2000, 200)]
    target = ds.policy[idx].argmax(1)
    return {"games": len(ids), "positions": sample, "scramble": scramble, "prices": prices, "calibration": calibration,
            "order": order, "first_choice_kept": round(float((move.argmax(1) == target)[choice].mean()), 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true")
    if ap.parse_args().refresh:
        data = {"moments": moments(), "strength": strength(), "network": network(),
                "times": json.loads((ROOT / "runs/az/compute/moves/moves.json").read_text()),
                "learning": json.loads((HERE / "headline.json").read_text())["learning"]}
        DATA.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    text = DATA.read_text().strip().replace("</", "<\\/")
    page = TEMPLATE.read_text()
    assert page.count("/*DATA*/null") == 1
    page = re.sub(r"(\d) %", "\\1\u00a0%", page.replace("/*DATA*/null", text))  # no line break inside "10 %"
    PAGE.write_text(page)
    print(f"{PAGE.relative_to(ROOT)}: {PAGE.stat().st_size // 1024} kB")


if __name__ == "__main__":
    main()
