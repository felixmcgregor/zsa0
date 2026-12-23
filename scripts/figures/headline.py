#!/usr/bin/env python3
"""Draws the README's headline charts into images/ (light and dark PNGs).

    python3 scripts/figures/headline.py             # draw from scripts/figures/headline.json
    python3 scripts/figures/headline.py --refresh   # first recompute that file from runs/

runs/ is git-ignored, so --refresh recomputes only the parts whose games are on this machine and keeps
the stored numbers of the others.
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
NAMES = {"beam": "Beam search", "macro": "Macro MCTS", "uct": "UCT (MCTS)", "uct2": "Improved UCT", "az": "AlphaZero",
         "sister": "sisterbottina"}
T975 = {15: 2.1314, 63: 1.9983, 199: 1.9720}  # Student t, by degrees of freedom
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", soft="#666666", grid="#e4e4e4",
                  beam="#257de0", macro="#f47230", uct="#00b894", uct2="#00b894", az="#6a4ce2",
                  places=["#0f4a96", "#257de0", "#84b9f3", "#dcdcdc"], on=["#ffffff", "#ffffff", "#191919", "#191919"]),
    "dark": dict(bg="#0d1117", ink="#efefef", soft="#9c9c9c", grid="#30363d",
                 beam="#338ced", macro="#e76624", uct="#00a888", uct2="#00a888", az="#9887ef",
                 places=["#9dc8f7", "#338ced", "#1757ac", "#3d444d"], on=["#191919", "#ffffff", "#ffffff", "#efefef"]),
}


def interval(x):
    m, h = st.mean(x), T975[len(x) - 1] * st.stdev(x) / math.sqrt(len(x))
    return [m, m - h, m + h]


def seat_kind(spec):
    """`native:sisterbottina`, `builtin:sister-rs`, `stdio:az`, `builtin:az:model=...` -> sister, az, ..."""
    name = spec.split(":", 1)[1].split("=")[0].split(":")[0]
    return "sister" if name.startswith("sister") else name


def refresh():
    def rows(path):
        return [json.loads(line) for line in open(ROOT / "runs" / path / "results.jsonl")]

    def margins(games, key, bot):
        out = []
        for g in games:
            mine = [p["score"] for p in g[key] if seat_kind(p["spec"]) == bot]
            if mine:
                out.append(mine[0] - st.mean(p["score"] for p in g[key] if seat_kind(p["spec"]) == "sister"))
        return out

    def race(path, bots):
        curves = {b: [] for b in bots}
        files = sorted(glob.glob(str(ROOT / "runs" / path / "replays/*.gz")))
        if not files:
            raise FileNotFoundError(path)
        for f in files:
            with gzip.open(f, "rt") as fh:
                head = json.loads(fh.readline())
                names = [p["name"] for p in head["players"]]
                scores = [[a["score"] for a in j["state"]["animals"]]
                          for j in map(json.loads, fh) if j["type"] == "tick"]
            seat = {b: next(i for i, n in enumerate(names) if b in n) for b in [*bots, "sister"]}
            for b in bots:
                curves[b].append([s[seat[b]] - s[seat["sister"]] for s in scores[::20]])
        return {"games": len(files), "bots": {b: [round(st.mean(v)) for v in zip(*curves[b])] for b in bots}}

    def places():
        out = {b: [0] * 4 for b in [*BOTS, "sister"]}
        for g in rows("tournament/T2"):
            for s in g["seats"]:
                out[seat_kind(s["spec"])][s["placement"] - 1] += 1
        return out

    def learning():
        out = []
        for d in sorted((ROOT / "runs/arena/az-policy").glob("gen*/")):
            games = rows(f"arena/az-policy/{d.name}")
            if len(games) == 200:
                caught = st.mean(p["captured"] for g in games for p in g["seats"] if seat_kind(p["spec"]) == "az")
                out.append([int(d.name[3:]), *map(round, interval(margins(games, "seats", "az"))), round(caught, 3)])
        if not out:
            raise FileNotFoundError("arena/az-policy")
        return out

    def real(path, bot):
        return lambda: interval(margins(rows(f"engine/{path}"), "players", bot))

    parts = {
        ("real", "beam"): real("beam-v7-vs-3sister", "beam"),
        ("real", "macro"): real("macro-final-vs-3sister", "macro"),
        ("real", "uct2"): real("uct-graft-vs-3sister", "uct"),
        ("real", "az"): real("az-vs-3sister", "az"),
        **{("simulator", b): lambda b=b: interval(margins(rows("tournament/T1"), "seats", b)) for b in BOTS},
        ("simulator", "az"): lambda: interval(margins(rows("arena/az-final/vs-sister"), "seats", "az")),
        ("places",): places,
        ("race",): lambda: race("engine/fourway-az", ["beam", "uct", "az"]),
        ("learning",): learning,
    }
    data = json.loads(DATA.read_text()) if DATA.exists() else {}
    for path, compute in parts.items():
        try:
            value = compute()
        except FileNotFoundError:
            print(f"{'/'.join(path)}: games not on this machine, stored numbers kept")
            continue
        at = data
        for k in path[:-1]:
            at = at.setdefault(k, {})
        at[path[-1]] = value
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
    order = ["beam", "az", "macro", "uct2", "uct"]
    groups = [(w, [b for b in order if b in d[w]]) for w in ("real", "simulator")]
    n = sum(len(g) for _, g in groups)
    fig, ax = canvas(c, (8.4, 1.75 + 0.42 * n), "All search bots finish ahead of sisterbottina, all but one clearly",
                     "Points per game ahead of the average of three sisterbottinas, with 95% confidence intervals")
    fig.subplots_adjust(left=0.36, right=0.95, top=1 - 0.95 / fig.get_figheight(), bottom=0.5 / fig.get_figheight())
    games = {"real": 16, "simulator": 64}
    ax.axvline(0, color=c["soft"], lw=1.5, ls=(0, (6, 4)), zorder=1)
    y, top = 0.0, 0.0
    for where, bots in groups:
        ys = []
        for b in bots:
            m, lo, hi = (v / 1000 for v in d[where][b])
            ax.plot([lo, hi], [y, y], color=c[b], lw=2, solid_capstyle="round", zorder=2)
            ax.plot(m, y, "o", ms=10, color=c[b], mec=c["bg"], mew=2, zorder=3)
            ax.text(m, y + 0.27, f"{m:+.0f}k".replace("-", "−"), ha="center", va="bottom", fontsize=10, fontweight="bold",
                    color=c["ink"])
            ax.text(-0.03, y, NAMES[b], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=11,
                    color=c["ink"])
            ys.append(y)
            y -= 0.85
        label = {"real": "Real engine", "simulator": "Exact simulator"}[where]
        ax.text(-0.57, st.mean(ys), f"{label}\n{games[where]} games each", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=10, color=c["soft"], linespacing=1.4)
        if where == "real":
            ax.text(4, y + 0.02, "level with sisterbottina: 0", ha="left", va="center", fontsize=9, color=c["soft"],
                    bbox=dict(facecolor=c["bg"], edgecolor="none", pad=2))
            y -= 0.65
    low = min(0.0, *(d[w][b][1] / 1000 for w, g in groups for b in g))
    ax.set(xlim=(low - 12, 285), ylim=(y + 0.35, top + 0.75), yticks=[], xticks=[0, 50, 100, 150, 200, 250])
    ax.set_xticklabels(["0", "50k", "100k", "150k", "200k", "250k"])
    ax.grid(axis="x", color=c["grid"], lw=1)
    return fig


def race_chart(d, c):
    bots, games = d["race"]["bots"], d["race"]["games"]
    # The second league and later play the improved UCT.
    key = {b: "uct2" if b == "uct" else b for b in bots}
    fig, ax = canvas(c, (8.4, 4.1), "In shared games, the search bots pull away from sisterbottina",
                     f"Points ahead of sisterbottina during the game: average of {games} four-way games, real engine")
    fig.subplots_adjust(left=0.09, right=0.79, top=0.78, bottom=0.14)
    ax.grid(axis="y", color=c["grid"], lw=1)
    ax.axhline(0, color=c["soft"], lw=1.5, ls=(0, (6, 4)), zorder=1)
    ends = {b: v[-1] / 1000 for b, v in bots.items()}
    x = [min(20 * i, 2000) for i in range(len(next(iter(bots.values()))))]
    for b, v in bots.items():
        ax.plot(x, [q / 1000 for q in v], color=c[b], lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        ax.plot(x[-1], ends[b], "o", ms=8, color=c[b], mec=c["bg"], mew=2, zorder=4, clip_on=False)
    # Names beside the line ends, kept at least a line of text apart (with a leader when moved).
    span = max(*ends.values(), 0) - min(*ends.values(), 0)
    at, last = {}, None
    for b, v in sorted([*ends.items(), ("sister", 0.0)], key=lambda e: e[1]):
        at[b] = v if last is None else max(v, last + 0.062 * span)
        last = at[b]
    for b, y in at.items():
        v = ends.get(b, 0.0)
        name = "sisterbottina  0" if b == "sister" else f"{NAMES[key[b]]}  {v:+.0f}k".replace("-", "−")
        if abs(y - v) > 0.01 * span:
            ax.plot([2015, 2050], [v, y], color=c["soft"], lw=0.8, clip_on=False)
        ax.text(2055, y, name, va="center", fontsize=10, color=c["soft"] if b == "sister" else c["ink"])
    ax.set(xlim=(0, 2000), xticks=[0, 500, 1000, 1500, 2000])
    ax.set_xticklabels(["0", "500", "1,000", "1,500", "2,000"])
    ax.yaxis.set_major_formatter(lambda v, _: "0" if v == 0 else f"{v:.0f}k".replace("-", "−"))
    ax.set_xlabel("Game tick", fontsize=10, color=c["soft"])
    return fig


def learning_chart(d, c):
    fig, ax = canvas(c, (8.4, 3.9), "AlphaZero's network improves by playing itself",
                     "Network alone, no search: points per game ahead of three sisterbottinas (200 simulator games, 95% CI)")
    fig.subplots_adjust(left=0.10, right=0.95, top=0.78, bottom=0.15)
    x = [r[0] for r in d["learning"]]
    m, lo, hi = ([r[k] / 1000 for r in d["learning"]] for k in (1, 2, 3))
    ax.grid(axis="y", color=c["grid"], lw=1)
    ax.axhline(0, color=c["soft"], lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.fill_between(x, lo, hi, color=c["az"], alpha=0.12, lw=0, zorder=2)
    ax.plot(x, m, color=c["az"], lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
    ax.plot(x, m, "o", ms=8, color=c["az"], mec=c["bg"], mew=2, zorder=4, clip_on=False)
    for k in (0, len(x) - 1):
        below = m[k] < 0  # keep the label off the zero line
        ax.annotate(f"{m[k]:+.0f}k".replace("-", "−"), (x[k], lo[k] if below else hi[k]), xytext=(0, -5 if below else 5),
                    textcoords="offset points", ha="center", va="top" if below else "bottom", fontsize=10,
                    fontweight="bold", color=c["ink"])
    ax.text(x[-1], -1.5, "level with sisterbottina: 0", ha="right", va="top", fontsize=9, color=c["soft"])
    ax.set(xlim=(-0.4, x[-1] + 0.4), xticks=x)
    ax.margins(y=0.18)
    ax.yaxis.set_major_formatter(lambda v, _: "0" if v == 0 else f"{v:.0f}k".replace("-", "−"))
    ax.set_xlabel("Generation (0 = imitating beam search, before any self-play)", fontsize=10, color=c["soft"])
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
        for name, draw in (("margin", margin_chart), ("race", race_chart), ("places", places_chart),
                           ("learning", learning_chart)):
            if name == "learning" and name not in data:
                continue
            fig = draw(data, c)
            fig.savefig(ROOT / "images" / f"{name}-{theme}.png", facecolor=c["bg"])
            plt.close(fig)


if __name__ == "__main__":
    main()
