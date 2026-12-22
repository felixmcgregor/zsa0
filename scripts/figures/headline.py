#!/usr/bin/env python3
"""Draws the README's headline charts into images/ (light and dark PNGs).

    python3 scripts/figures/headline.py             # draw from scripts/figures/headline.json
    python3 scripts/figures/headline.py --refresh   # first recompute that file from runs/

runs/ is git-ignored, so --refresh only works where the games were played.
"""

import argparse
import glob
import gzip
import json
import math
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).with_suffix(".json")
BOTS = ["beam", "macro", "uct"]
NAMES = {"beam": "Beam search", "macro": "Macro MCTS", "uct": "UCT (MCTS)", "sister": "sisterbottina"}
T975 = {15: 2.1314, 63: 1.9983}  # Student t, by degrees of freedom
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", soft="#666666", grid="#e4e4e4",
                  beam="#257de0", macro="#f47230", uct="#00b894",
                  places=["#0f4a96", "#257de0", "#84b9f3", "#dcdcdc"], on=["#ffffff", "#ffffff", "#191919", "#191919"]),
    "dark": dict(bg="#0d1117", ink="#efefef", soft="#9c9c9c", grid="#30363d",
                 beam="#338ced", macro="#e76624", uct="#00a888",
                 places=["#9dc8f7", "#338ced", "#1757ac", "#3d444d"], on=["#191919", "#ffffff", "#ffffff", "#efefef"]),
}


def interval(x):
    m, h = st.mean(x), T975[len(x) - 1] * st.stdev(x) / math.sqrt(len(x))
    return [m, m - h, m + h]


def refresh():
    def rows(path):
        return [json.loads(line) for line in open(ROOT / "runs" / path / "results.jsonl")]

    def margins(games, key, bot):
        out = []
        for g in games:
            mine = [p["score"] for p in g[key] if bot in p["spec"]]
            if mine:
                out.append(mine[0] - st.mean(p["score"] for p in g[key] if "sister" in p["spec"]))
        return out

    t1 = rows("tournament/T1")
    data = {
        "real": {b: interval(margins(rows(f"engine/{d}"), "players", b))
                 for b, d in (("beam", "beam-v7-vs-3sister"), ("macro", "macro-final-vs-3sister"))},
        "simulator": {b: interval(margins(t1, "seats", b)) for b in BOTS},
    }
    places = {b: [0] * 4 for b in [*BOTS, "sister"]}
    for g in rows("tournament/T2"):
        for s in g["seats"]:
            places[next(b for b in places if b in s["spec"])][s["placement"] - 1] += 1
    data["places"] = places
    curves = {b: [] for b in BOTS}
    for path in sorted(glob.glob(str(ROOT / "runs/engine/fourway-sister-beam-macro-uct/replays/*.gz"))):
        with gzip.open(path, "rt") as f:
            head = json.loads(f.readline())
            names = [p["name"] for p in head["players"]]
            scores = [[a["score"] for a in j["state"]["animals"]]
                      for j in map(json.loads, f) if j["type"] == "tick"]
        seat = {b: next(i for i, n in enumerate(names) if b in n) for b in [*BOTS, "sister"]}
        for b in BOTS:
            curves[b].append([s[seat[b]] - s[seat["sister"]] for s in scores[::20]])
    data["race"] = {b: [round(st.mean(v)) for v in zip(*curves[b])] for b in BOTS}
    data["race_games"] = len(curves["beam"])
    DATA.write_text(json.dumps(data, indent=1) + "\n")


def canvas(c, size, title, subtitle):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Inter", "Noto Sans", "DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=size, dpi=200, facecolor=c["bg"])
    ax.set_facecolor(c["bg"])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelsize=10, labelcolor=c["soft"])
    ax.set_axisbelow(True)
    fig.text(0.03, 0.955, title, fontsize=14, fontweight="bold", color=c["ink"], va="top")
    fig.text(0.03, 0.955 - 0.31 / size[1], subtitle, fontsize=10, color=c["soft"], va="top")
    return fig, ax


def margin_chart(d, c):
    fig, ax = canvas(c, (8.4, 3.9), "All three search bots beat sisterbottina",
                     "Points per game ahead of the average of three sisterbottinas, with 95% confidence intervals")
    fig.subplots_adjust(left=0.36, right=0.95, top=0.76, bottom=0.13)
    rows = [("real", b) for b in ("beam", "macro")] + [("simulator", b) for b in BOTS]
    ys = [5.0, 4.2, 2.6, 1.8, 1.0]
    games = {"real": 16, "simulator": 64}
    ax.axvline(0, color=c["soft"], lw=1.5, ls=(0, (6, 4)), zorder=1)
    for (where, b), y in zip(rows, ys):
        m, lo, hi = (v / 1000 for v in d[where][b])
        ax.plot([lo, hi], [y, y], color=c[b], lw=2, solid_capstyle="round", zorder=2)
        ax.plot(m, y, "o", ms=10, color=c[b], mec=c["bg"], mew=2, zorder=3)
        ax.text(m, y + 0.27, f"+{m:.0f}k", ha="center", va="bottom", fontsize=10, fontweight="bold", color=c["ink"])
        ax.text(-0.03, y, NAMES[b], transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=11, color=c["ink"])
    for where, y, label in (("real", 4.6, "Real engine"), ("simulator", 1.8, "Exact simulator")):
        ax.text(-0.57, y, f"{label}\n{games[where]} games each", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=10, color=c["soft"], linespacing=1.4)
    ax.text(4, 3.4, "level with sisterbottina: 0", ha="left", va="center", fontsize=9, color=c["soft"],
            bbox=dict(facecolor=c["bg"], edgecolor="none", pad=2))
    ax.set(xlim=(-12, 285), ylim=(0.5, 5.8), yticks=[], xticks=[0, 50, 100, 150, 200, 250])
    ax.set_xticklabels(["0", "50k", "100k", "150k", "200k", "250k"])
    ax.grid(axis="x", color=c["grid"], lw=1)
    return fig


def race_chart(d, c):
    fig, ax = canvas(c, (8.4, 4.1), "In a shared game, beam pulls away and the others stay close",
                     f"Points ahead of sisterbottina during the game: average of {d['race_games']} four-way games, real engine")
    fig.subplots_adjust(left=0.09, right=0.80, top=0.78, bottom=0.14)
    ax.grid(axis="y", color=c["grid"], lw=1)
    ax.axhline(0, color=c["soft"], lw=1.5, ls=(0, (6, 4)), zorder=1)
    x = [min(20 * i, 2000) for i in range(len(d["race"]["beam"]))]
    for b in BOTS:
        y = [v / 1000 for v in d["race"][b]]
        ax.plot(x, y, color=c[b], lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        ax.plot(x[-1], y[-1], "o", ms=8, color=c[b], mec=c["bg"], mew=2, zorder=4, clip_on=False)
        ax.text(2035, y[-1] + (4 if b == "uct" else 0), f"{NAMES[b]}  {y[-1]:+.0f}k", va="center", fontsize=10,
                color=c["ink"])
    ax.text(2035, -7, "sisterbottina  0", va="center", fontsize=10, color=c["soft"])
    ax.set(xlim=(0, 2000), xticks=[0, 500, 1000, 1500, 2000])
    ax.set_xticklabels(["0", "500", "1,000", "1,500", "2,000"])
    ax.yaxis.set_major_formatter(lambda v, _: "0" if v == 0 else f"{v:.0f}k".replace("-", "−"))
    ax.set_xlabel("Game tick", fontsize=10, color=c["soft"])
    return fig


def places_chart(d, c):
    n = sum(d["places"]["beam"])
    fig, ax = canvas(c, (8.4, 3.5), "Who finishes where when all four play together",
                     f"Number of games in each place, {n} four-way games in the exact simulator")
    fig.subplots_adjust(left=0.18, right=0.97, top=0.66, bottom=0.05)
    order = [*BOTS, "sister"]
    gap = 0.25
    for y, b in zip(range(3, -1, -1), order):
        left = 0
        for k, v in enumerate(d["places"][b]):
            ax.barh(y, v - gap, left=left, height=0.52, color=c["places"][k])
            if v >= 2:
                ax.text(left + (v - gap) / 2, y, str(v), ha="center", va="center", fontsize=10, color=c["on"][k])
            left += v
    ax.set(xlim=(0, n), ylim=(-0.5, 3.5), xticks=[], yticks=range(4))
    ax.set_yticklabels([NAMES[b] for b in reversed(order)], fontsize=11, color=c["ink"])
    keys = [plt.Rectangle((0, 0), 1, 1, color=p) for p in c["places"]]
    ax.legend(keys, ["1st", "2nd", "3rd", "4th"], ncols=4, loc="lower left", bbox_to_anchor=(-0.01, 1.0),
              frameon=False, fontsize=10, labelcolor=c["ink"], handlelength=1, handleheight=1, columnspacing=1.6)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--refresh", action="store_true", help="recompute headline.json from runs/")
    if ap.parse_args().refresh:
        refresh()
    data = json.loads(DATA.read_text())
    for theme, c in THEMES.items():
        for name, draw in (("margin", margin_chart), ("race", race_chart), ("places", places_chart)):
            fig = draw(data, c)
            fig.savefig(ROOT / "images" / f"{name}-{theme}.png", facecolor=c["bg"])
            plt.close(fig)


if __name__ == "__main__":
    main()
