#!/usr/bin/env python3
"""Tables for the tournament runs (runs/tournament/<run>/games/*.json, written by zs-tournament).

usage: analyze.py T1 [T2 ...]      prints the tables and writes <run>/summary.{txt,json}
       analyze.py --compare BASE OTHER [--seeds N]
                                   per search-bot kind: placement and margin over the opponents in
                                   OTHER minus in BASE on the seeds both ran (e.g. T1 T1x, T1 T4@b150);
                                   RUN@ARM keeps only that arm's games; writes compare-BASE-OTHER.txt

In T4 the arms share a spec string, so search seats are labelled spec@arm (beam@b75, ...).

Statistics: every interval is a 95% Student-t interval over games (a bot's per-game value is the
mean over its seats in that game, as in zsbots::stats); paired comparisons also give a percentile
bootstrap interval (10,000 resamples, fixed seed), a two-sided paired t-test p-value and the
games where each side was ahead.
"""

import glob
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

OUT = Path("/home/felix/personal/zsa0/runs/tournament")
SEARCH = {"uct", "macro", "beam"}

T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179,
        2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
        2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t975(df):
    if df <= 0:
        return float("nan")
    if df <= 30:
        return T975[df - 1]
    z = 1.959964
    return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df * df)


def betacf(a, b, x):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        de = d * c
        h *= de
        if abs(de - 1.0) < 3e-14:
            break
    return h


def betai(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x)
                  + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * betacf(a, b, x) / a
    return 1.0 - bt * betacf(b, a, 1 - x) / b


def t_pvalue(t, df):
    """Two-sided p-value of Student's t."""
    if df <= 0 or not math.isfinite(t):
        return float("nan")
    return betai(df / 2.0, 0.5, df / (df + t * t))


class CI:
    def __init__(self, values):
        v = [float(x) for x in values]
        self.n = len(v)
        self.mean = sum(v) / self.n if self.n else float("nan")
        if self.n > 1:
            var = sum((x - self.mean) ** 2 for x in v) / (self.n - 1)
            self.sd = math.sqrt(var)
            self.half = t975(self.n - 1) * self.sd / math.sqrt(self.n)
        else:
            self.sd, self.half = 0.0, float("nan")
        self.values = v

    def p(self):
        if self.n < 2 or self.sd == 0:
            return float("nan")
        return t_pvalue(self.mean / (self.sd / math.sqrt(self.n)), self.n - 1)

    def boot(self, seed=0xB00):
        if self.n < 2:
            return (float("nan"), float("nan"))
        rng = random.Random(seed)
        n = self.n
        means = sorted(sum(self.values[rng.randrange(n)] for _ in range(n)) / n
                       for _ in range(10000))
        return (means[250], means[9749])

    def fmt(self, d=0, scale=1.0):
        if self.n < 2:
            return f"{self.mean * scale:.{d}f}"
        return f"{self.mean * scale:.{d}f} ± {self.half * scale:.{d}f}"

    def js(self):
        return {"n": self.n, "mean": self.mean, "half": self.half, "sd": self.sd,
                "lo": self.mean - self.half, "hi": self.mean + self.half}


def short(spec):
    if spec.startswith("builtin:"):
        return spec[len("builtin:"):]
    if spec.startswith("stdio:sister"):
        return "sister(real)"
    return spec


def kind(spec):
    return short(spec).split(":")[0]


def load_games(run):
    """Games of RUN, or of one arm with RUN@ARM."""
    run, _, arm = run.partition("@")
    games = []
    for f in sorted(glob.glob(str(OUT / run / "games" / "*.json"))):
        d = json.load(open(f))
        if arm and (d.get("meta") or {}).get("arm") != arm:
            continue
        games.append(d)
    return games


def seat_rows(d):
    """Per seat: dict of figures."""
    r, rec = d["result"], d["record"]
    meta = d.get("meta") or {}
    label_arm = meta.get("run") == "T4" and meta.get("arm")
    rows = []
    for s in r["seats"]:
        i = s["seat"]
        play = rec["play"][i] if i < len(rec["play"]) else {}
        inst = rec["instrumented"][i] if i < len(rec["instrumented"]) else None
        pk = play.get("pickups", {})
        us = play.get("uses", {})
        spec = short(s["spec"])
        if label_arm and kind(s["spec"]) in SEARCH:
            spec = f"{spec}@{label_arm}"
        rows.append({
            "seat": i, "spec": spec, "kind": kind(s["spec"]),
            "score": s["score"], "place": s["placement"], "win": 1.0 if s["placement"] == 1 else 0.0,
            "captured": s["captured"], "pu_used": s["power_ups_used"],
            "late": s["late_commands"], "enq": s["enqueued"], "queued": s["queued_behind"],
            "missed": s["missed_ticks"], "failed": s["failed"],
            "think_mean": s["think_ms_mean"], "think_p95": s["think_ms_p95"],
            "think_max": s["think_ms_max"], "think_first": s["think_ms_first"],
            "scav_won": pk.get("scavenger", 0), "cloak_won": pk.get("cloak", 0),
            "bmj_won": pk.get("moose_juice", 0), "pp_won": pk.get("power_pellet", 0),
            "scav_used": us.get("scavenger", 0), "cloak_used": us.get("cloak", 0),
            "bmj_used": us.get("moose_juice", 0),
            "scav_points": play.get("scavenger_points", []),
            "moose_pp": play.get("moose_power_pellets", 0),
            "capture_loss": play.get("capture_loss", 0),
            "streak_resets": play.get("streak_resets", 0),
            "scoring_ticks": play.get("scoring_ticks", 0),
            "hold_ticks": play.get("hold_ticks", []),
            "score_at": play.get("score_at", []),
            "inst": inst,
        })
    return rows


def per_game(games, spec, key):
    """Per game: mean over the seats of `spec` of `key` (callable or field)."""
    out = []
    for d in games:
        rows = [x for x in seat_rows(d) if x["spec"] == spec]
        if not rows:
            continue
        vals = [key(x) if callable(key) else x[key] for x in rows]
        out.append(sum(vals) / len(vals))
    return out


def specs_of(games):
    seen = []
    for d in games:
        for x in seat_rows(d):
            if x["spec"] not in seen:
                seen.append(x["spec"])
    return seen


def bot_table(games, lines, js):
    specs = specs_of(games)
    stats = {}
    for sp in specs:
        rows = [x for d in games for x in seat_rows(d) if x["spec"] == sp]
        place = CI(per_game(games, sp, "place"))
        score = CI(per_game(games, sp, "score"))
        win = CI(per_game(games, sp, "win"))
        capt = CI(per_game(games, sp, "captured"))
        pu = CI(per_game(games, sp, "pu_used"))
        scav = CI(per_game(games, sp, "scav_won"))
        sp_pts = [p for x in rows for p in x["scav_points"]]
        enq = sum(x["enq"] for x in rows)
        late = sum(x["late"] for x in rows)
        queued = sum(x["queued"] for x in rows)
        st = {"games": place.n, "player_games": len(rows), "place": place.js(), "score": score.js(),
              "win": win.js(), "captured": capt.js(), "pu_used": pu.js(), "scav_won": scav.js(),
              "scav_points_per_use": (sum(sp_pts) / len(sp_pts)) if sp_pts else None,
              "scav_uses": len(sp_pts),
              "late_rate": late / enq if enq else 0.0, "late": late, "enqueued": enq,
              "queued_rate": queued / enq if enq else 0.0,
              "failures": sum(1 for x in rows if x["failed"]),
              "cloak_won": sum(x["cloak_won"] for x in rows) / len(rows),
              "bmj_won": sum(x["bmj_won"] for x in rows) / len(rows),
              "pp_won": sum(x["pp_won"] for x in rows) / len(rows),
              "moose_pp": sum(x["moose_pp"] for x in rows) / len(rows),
              "capture_loss": sum(x["capture_loss"] for x in rows) / len(rows),
              "streak_resets": sum(x["streak_resets"] for x in rows) / len(rows),
              "scoring_ticks": sum(x["scoring_ticks"] for x in rows) / len(rows),
              "think_mean": sum(x["think_mean"] for x in rows) / len(rows),
              "think_p95_mean": sum(x["think_p95"] for x in rows) / len(rows),
              "think_max": max(x["think_max"] for x in rows),
              "think_first_max": max(x["think_first"] for x in rows)}
        insts = [x["inst"] for x in rows if x["inst"]]
        if insts:
            st["think_p50_mean"] = sum(i["think_ms"]["p50"] for i in insts) / len(insts)
            st["think_p99_mean"] = sum(i["think_ms"]["p99"] for i in insts) / len(insts)
            st["think_p99_max"] = max(i["think_ms"]["p99"] for i in insts)
            st["over_150"] = sum(i["think_over_150"] for i in insts)
            st["over_160"] = sum(i["think_over_160"] for i in insts)
            st["over_180"] = sum(i["think_over_180"] for i in insts)
            st["over_200"] = sum(i["think_over_200"] for i in insts)
            st["moves"] = sum(i["moves"] for i in insts)
            if insts[0]["work_unit"]:
                wm = [i["work"]["mean"] for i in insts if i["work"]["n"]]
                st["work_unit"] = insts[0]["work_unit"]
                st["work_mean"] = sum(wm) / len(wm) if wm else None
                st["work_game_min"] = min(wm) if wm else None
                st["work_game_max"] = max(wm) if wm else None
                st["work_p10_mean"] = sum(i["work"]["p10"] for i in insts) / len(insts)
                if insts[0]["work2_unit"]:
                    w2 = [i["work2"]["mean"] for i in insts if i["work2"]["n"]]
                    st["work2_unit"] = insts[0]["work2_unit"]
                    st["work2_mean"] = sum(w2) / len(w2) if w2 else None
            st["fallbacks"] = sum(i["fallbacks"] for i in insts)
            st["safety_overrides"] = sum(i["safety_overrides"] for i in insts)
            st["queue_waits"] = sum(i["queue_waits"] for i in insts)
        stats[sp] = st
    order = sorted(specs, key=lambda s: stats[s]["place"]["mean"])
    lines.append(f"{'bot':<22}{'games':>9}{'mean place':>15}{'mean score':>22}{'win %':>14}"
                 f"{'captures':>13}{'pwr used':>12}{'scav won':>12}{'scav pts/use':>14}{'late %':>8}")
    for sp in order:
        st = stats[sp]
        g = st["games"] if st["games"] == st["player_games"] else f"{st['games']}/{st['player_games']}"
        def f(k, d=2, sc=1.0, st=st):
            return CIfmt(st[k], d, sc)

        lines.append(f"{sp:<22}{g:>9}{f('place'):>15}{f('score', 0):>22}{f('win', 1, 100):>14}"
                     f"{f('captured'):>13}{f('pu_used'):>12}{f('scav_won'):>12}"
                     f"{(st['scav_points_per_use'] or 0):>14.0f}{100 * st['late_rate']:>8.2f}")
    lines.append("")
    lines.append(f"{'bot':<22}{'think mean':>11}{'p50':>8}{'p95':>8}{'p99 mean':>9}{'p99 max':>9}"
                 f"{'max':>8}{'first max':>10}{'>150':>6}{'>180':>6}{'>200':>6}  work per move")
    for sp in order:
        st = stats[sp]
        work = ""
        if st.get("work_unit"):
            work = (f"{st['work_unit']} {st['work_mean']:.0f} (game means {st['work_game_min']:.0f}-"
                    f"{st['work_game_max']:.0f})")
            if st.get("work2_unit") and st.get("work2_mean") is not None:
                work += f", {st['work2_unit']} {st['work2_mean']:.0f}"
        lines.append(f"{sp:<22}{st['think_mean']:>11.1f}{st.get('think_p50_mean', float('nan')):>8.1f}"
                     f"{st['think_p95_mean']:>8.1f}{st.get('think_p99_mean', float('nan')):>9.1f}"
                     f"{st.get('think_p99_max', float('nan')):>9.1f}{st['think_max']:>8.1f}"
                     f"{st['think_first_max']:>10.1f}{st.get('over_150', 0):>6}{st.get('over_180', 0):>6}"
                     f"{st.get('over_200', 0):>6}  {work}")
    lines.append("")
    lines.append(f"{'bot':<22}{'cloak won':>10}{'bmj won':>9}{'pp won':>8}{'bmj+pp':>8}{'capt loss':>11}"
                 f"{'streak rst':>11}{'scoring ticks':>14}{'fallbk':>8}{'safety':>8}{'q-wait':>8}")
    for sp in order:
        st = stats[sp]
        lines.append(f"{sp:<22}{st['cloak_won']:>10.2f}{st['bmj_won']:>9.2f}{st['pp_won']:>8.2f}"
                     f"{st['moose_pp']:>8.2f}{st['capture_loss']:>11.0f}{st['streak_resets']:>11.2f}"
                     f"{st['scoring_ticks']:>14.1f}{st.get('fallbacks', 0):>8}{st.get('safety_overrides', 0):>8}"
                     f"{st.get('queue_waits', 0):>8}")
    js["bots"] = stats
    js["ranking"] = order
    return stats, order


def CIfmt(c, d, sc=1.0):
    if c["n"] < 2 or not math.isfinite(c["half"]):
        return f"{c['mean'] * sc:.{d}f}"
    return f"{c['mean'] * sc:.{d}f} ± {c['half'] * sc:.{d}f}"


def paired(games, a, b, key):
    diffs = []
    ahead = [0, 0]
    for d in games:
        rows = seat_rows(d)
        ra = [x for x in rows if x["spec"] == a]
        rb = [x for x in rows if x["spec"] == b]
        if not ra or not rb:
            continue
        va = sum(x[key] for x in ra) / len(ra)
        vb = sum(x[key] for x in rb) / len(rb)
        diffs.append(va - vb)
        pa = sum(x["place"] for x in ra) / len(ra)
        pb = sum(x["place"] for x in rb) / len(rb)
        if pa < pb:
            ahead[0] += 1
        elif pb < pa:
            ahead[1] += 1
    return CI(diffs), ahead


def paired_lines(games, pairs, lines, js):
    out = {}
    lines.append("paired comparisons (A minus B per game; placement < 0 = A ahead):")
    for a, b in pairs:
        pl, ahead = paired(games, a, b, "place")
        sc, _ = paired(games, a, b, "score")
        if pl.n == 0:
            continue
        bp, bs = pl.boot(), sc.boot(0xB01)
        lines.append(f"  {a} vs {b}: {pl.n} games, A ahead {ahead[0]} / B ahead {ahead[1]}")
        lines.append(f"    placement {pl.mean:+.3f}  95% CI [{pl.mean - pl.half:+.3f}, {pl.mean + pl.half:+.3f}]"
                     f"  boot [{bp[0]:+.3f}, {bp[1]:+.3f}]  p={pl.p():.2g}")
        lines.append(f"    score     {sc.mean:+.0f}  95% CI [{sc.mean - sc.half:+.0f}, {sc.mean + sc.half:+.0f}]"
                     f"  boot [{bs[0]:+.0f}, {bs[1]:+.0f}]  p={sc.p():.2g}")
        out[f"{a} vs {b}"] = {"placement": pl.js(), "placement_boot": bp, "placement_p": pl.p(),
                              "score": sc.js(), "score_boot": bs, "score_p": sc.p(),
                              "a_ahead": ahead[0], "b_ahead": ahead[1]}
    js["paired"] = out


def cross_variant(games, lines, js):
    """T1-style: per seed, each variant's placement and margin over the mean opponent."""
    by_seed = defaultdict(dict)
    for d in games:
        rows = seat_rows(d)
        v = [x for x in rows if x["kind"] in SEARCH]
        if len(v) != 1:
            continue
        v = v[0]
        opp = [x for x in rows if x is not v]
        margin = v["score"] - sum(x["score"] for x in opp) / len(opp)
        by_seed[d["result"]["seed"]][v["spec"]] = {"place": v["place"], "margin": margin,
                                                    "score": v["score"]}
    variants = sorted({sp for s in by_seed.values() for sp in s})
    out = {}
    lines.append("variant vs variant on the same seeds (seat and opponents' seeds identical):")
    for i in range(len(variants)):
        for j in range(i + 1, len(variants)):
            a, b = variants[i], variants[j]
            common = [s for s in by_seed if a in by_seed[s] and b in by_seed[s]]
            if len(common) < 2:
                continue
            dp = CI([by_seed[s][a]["place"] - by_seed[s][b]["place"] for s in common])
            dm = CI([by_seed[s][a]["margin"] - by_seed[s][b]["margin"] for s in common])
            better = sum(1 for s in common if by_seed[s][a]["place"] < by_seed[s][b]["place"])
            worse = sum(1 for s in common if by_seed[s][a]["place"] > by_seed[s][b]["place"])
            bp, bm = dp.boot(), dm.boot(0xB01)
            lines.append(f"  {a} minus {b}: {len(common)} seeds, {a} placed better on {better}, worse on {worse}")
            lines.append(f"    placement {dp.mean:+.3f} [{dp.mean - dp.half:+.3f}, {dp.mean + dp.half:+.3f}]"
                         f" boot [{bp[0]:+.3f}, {bp[1]:+.3f}] p={dp.p():.2g}")
            lines.append(f"    margin over opponents {dm.mean:+.0f} [{dm.mean - dm.half:+.0f}, {dm.mean + dm.half:+.0f}]"
                         f" boot [{bm[0]:+.0f}, {bm[1]:+.0f}] p={dm.p():.2g}")
            out[f"{a} minus {b}"] = {"seeds": len(common), "better": better, "worse": worse,
                                     "placement": dp.js(), "placement_boot": bp, "placement_p": dp.p(),
                                     "margin": dm.js(), "margin_boot": bm, "margin_p": dm.p()}
    js["cross_variant"] = out


def spawn_lines(games, lines, js):
    """Who gets the power-ups: share won, how often nearest at spawn, conversion."""
    agg = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    totals = defaultdict(int)
    for d in games:
        rows = seat_rows(d)
        spec_of = {x["seat"]: x["spec"] for x in rows}
        nseat = defaultdict(int)
        for x in rows:
            nseat[x["spec"]] += 1
        for e in d["record"]["spawns"]:
            k = e["kind"]
            totals[k] += 1
            dist = e["dist"]
            elig = [s for s in range(len(dist)) if dist[s] >= 0 and (k == "power_pellet" or not e["holding"][s])]
            nearest = None
            if elig:
                m = min(dist[s] for s in elig)
                near = [s for s in elig if dist[s] == m]
                nearest = near[0] if len(near) == 1 else None
            alld = [x for x in dist if x >= 0]
            for s, sp in spec_of.items():
                a = agg[k][sp]
                a["seat_spawns"] += 1
                if dist[s] >= 0 and alld and dist[s] == min(alld) and alld.count(dist[s]) == 1:
                    a["nearest_all"] += 1
                if e["taken_by"] == s:
                    a["won"] += 1
                if nearest == s:
                    a["nearest"] += 1
                    if e["taken_by"] == s:
                        a["won_when_nearest"] += 1
                elif e["taken_by"] == s:
                    a["won_not_nearest"] += 1
                if e["holding"][s] and k != "power_pellet":
                    a["blocked"] += 1
                    if dist[s] >= 0 and alld and dist[s] == min(alld) and alld.count(dist[s]) == 1:
                        a["blocked_nearest"] += 1
            if e["taken_by"] is None:
                totals[k + "_untaken"] += 1
    out = {}
    lines.append("power-ups (per seat-spawn: won = share of spawns this seat took; nearest-all = strictly"
                 " nearest of all animals by path at the spawn tick, holding or not; nearest = strictly"
                 " nearest eligible animal (not holding, for held items); conv = won when nearest; steal ="
                 " won when not nearest; blocked = holding an item at the spawn):")
    for k in ["scavenger", "power_pellet", "moose_juice", "cloak"]:
        lines.append(f"  {k}: {totals[k]} spawned, {totals[k + '_untaken']} never taken")
        for sp, a in sorted(agg[k].items()):
            n = a["seat_spawns"] or 1
            conv = a["won_when_nearest"] / a["nearest"] if a["nearest"] else float("nan")
            lines.append(f"    {sp:<22} won {100 * a['won'] / n:5.1f}%  nearest-all {100 * a['nearest_all'] / n:5.1f}%"
                         f"  nearest {100 * a['nearest'] / n:5.1f}%"
                         f"  conv {100 * conv:5.1f}%  steal {100 * a['won_not_nearest'] / n:5.1f}%"
                         f"  blocked {100 * a['blocked'] / n:5.1f}%"
                         f" (of which nearest of all {100 * a['blocked_nearest'] / n:4.1f}%)")
            out.setdefault(k, {})[sp] = {kk: v for kk, v in a.items()}
    js["powerups"] = out
    js["powerup_totals"] = dict(totals)


def decomposition(games, lines, js):
    """Where the score comes from, per bot per game: Scavenger windows, capture losses, the rest
    (pellets, power pellets, Big Moose Juice bonuses), early/late score."""
    specs = specs_of(games)
    out = {}
    lines.append("score decomposition per game (mean ± 95% CI over games; scav = points scored in"
                 " Scavenger windows, capt = points lost to captures, rest = score - scav + capt;"
                 " score@1000 = score after tick 1000):")
    lines.append(f"  {'bot':<22}{'score':>20}{'scav':>18}{'capt loss':>16}{'rest':>20}{'score@1000':>20}")
    for sp in specs:
        sc = CI(per_game(games, sp, "score"))
        sv = CI(per_game(games, sp, lambda x: sum(x["scav_points"])))
        cl = CI(per_game(games, sp, "capture_loss"))
        rest = CI(per_game(games, sp, lambda x: x["score"] - sum(x["scav_points"]) + x["capture_loss"]))
        mid = CI(per_game(games, sp, lambda x: x["score_at"][3] if len(x["score_at"]) > 3 else 0))
        lines.append(f"  {sp:<22}{sc.fmt():>20}{sv.fmt():>18}{cl.fmt():>16}{rest.fmt():>20}{mid.fmt():>20}")
        out[sp] = {"score": sc.js(), "scav": sv.js(), "capture_loss": cl.js(), "rest": rest.js(),
                   "score_1000": mid.js()}
    js["decomposition"] = out


_LOAD = None


def game_load(d):
    """Mean of the 60 s load samples taken while the game ran (its start load if none)."""
    global _LOAD
    if _LOAD is None:
        _LOAD = []
        path = OUT / "load.log"
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                _LOAD.append((e["t"], e["load1"]))
    m = d.get("meta") or {}
    t0, t1 = m.get("started"), m.get("finished")
    v = [load for t, load in _LOAD if t0 and t1 and t0 <= t <= t1]
    v += [x for x in (m.get("load1_start"), m.get("load1_end")) if x is not None]
    return sum(v) / len(v) if v else None


def calibration(games, lines, js):
    """Search work per move and think-time tails against the machine load while the game ran."""
    bins = [(0, 13), (13, 16), (16, 20), (20, 25), (25, 99)]
    out = {}
    lines.append("calibration: per search-bot game, mean work per move, think p99 and late commands,"
                 " by the game's mean 1-minute load (60 s samples during the game plus start and end):")
    for sp in specs_of(games):
        if kind(sp) not in SEARCH:
            continue
        cells = []
        for lo, hi in bins:
            w, p99, late, n = [], [], 0, 0
            for d in games:
                ld = game_load(d)
                if ld is None or not (lo <= ld < hi):
                    continue
                for x in seat_rows(d):
                    if x["spec"] != sp or not x["inst"]:
                        continue
                    n += 1
                    if x["inst"]["work"]["n"]:
                        w.append(x["inst"]["work"]["mean"])
                    p99.append(x["inst"]["think_ms"]["p99"])
                    late += x["late"]
            unit = next((x["inst"]["work_unit"] for d in games for x in seat_rows(d)
                         if x["spec"] == sp and x["inst"]), "")
            cell = {"load": f"{lo}-{hi}", "games": n, "work_mean": sum(w) / len(w) if w else None,
                    "p99_mean": sum(p99) / len(p99) if p99 else None, "p99_max": max(p99) if p99 else None,
                    "late": late, "unit": unit}
            cells.append(cell)
        out[sp] = cells
        txt = "; ".join(f"load {c['load']}: n={c['games']}" + (
            f" {c['unit']} {c['work_mean']:.0f}, p99 {c['p99_mean']:.1f} (max {c['p99_max']:.1f}), late {c['late']}"
            if c["games"] else "") for c in cells)
        lines.append(f"  {sp:<16} {txt}")
    js["calibration"] = out


def holds(games, lines, js):
    """Ticks from picking up a held item (Cloak, Scavenger, Big Moose Juice) to using it."""
    out = {}
    lines.append("held items (all kinds): ticks from pickup to use, mean / p50 / p90 / max over uses"
                 " (per-kind Scavenger holds: scavenger.py):")
    for sp in specs_of(games):
        v = sorted(h for d in games for x in seat_rows(d) if x["spec"] == sp for h in x["hold_ticks"])
        if not v:
            lines.append(f"  {sp:<22} no uses")
            continue
        def q(f, v=v):
            return v[int(f * (len(v) - 1))]

        lines.append(f"  {sp:<22} {sum(v) / len(v):6.1f} / {q(0.5)} / {q(0.9)} / {v[-1]}  (n={len(v)})")
        out[sp] = {"n": len(v), "mean": sum(v) / len(v), "p50": q(0.5), "p90": q(0.9), "max": v[-1]}
    js["holds"] = out


def load_lines(run, games, lines, js):
    starts = [d["meta"].get("load1_start") for d in games if d.get("meta")]
    ends = [d["meta"].get("load1_end") for d in games if d.get("meta") and d["meta"].get("load1_end") is not None]
    t0 = min((d["meta"].get("started", "") for d in games if d.get("meta")), default="")
    t1 = max((d["meta"].get("finished", "") for d in games if d.get("meta")), default="")
    samples = []
    path = OUT / "load.log"
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if any(j.startswith(run + "-") for j in e.get("running", [])):
                samples.append(e["load1"])
    def st(v):
        v = [x for x in v if x is not None]
        if not v:
            return "n/a"
        v = sorted(v)
        return f"mean {sum(v) / len(v):.1f}, median {v[len(v) // 2]:.1f}, min {v[0]:.1f}, max {v[-1]:.1f} (n={len(v)})"
    lines.append(f"load (1-minute average): {t0} .. {t1}")
    lines.append(f"  sampled every 60 s while this run had games running: {st(samples)}")
    lines.append(f"  at game starts: {st(starts)}; at game ends: {st(ends)}")
    em = sum(1 for d in games if d.get("meta", {}).get("engine_match"))
    lines.append(f"  games started while a real-engine batch (engine_match.py) was running: {em}/{len(games)}")
    js["load"] = {"samples": samples, "starts": starts, "ends": ends, "first_start": t0, "last_end": t1,
                  "engine_match_games": em}


def analyse(run):
    games = load_games(run)
    lines, js = [], {"run": run, "games": len(games)}
    if not games:
        print(f"{run}: no games")
        return
    lines.append(f"===== {run}: {len(games)} games")
    load_lines(run, games, lines, js)
    lines.append("")
    stats, order = bot_table(games, lines, js)
    lines.append("")
    specs = specs_of(games)
    others = [s for s in specs if kind(s) not in SEARCH]
    searchers = [s for s in specs if kind(s) in SEARCH]
    pairs = [(a, b) for a in searchers for b in others]
    pairs += [(searchers[i], searchers[j]) for i in range(len(searchers)) for j in range(i + 1, len(searchers))]
    paired_lines(games, pairs, lines, js)
    lines.append("")
    if run.startswith("T1") or run.startswith("T3") or run.startswith("T4"):
        cross_variant(games, lines, js)
        lines.append("")
    decomposition(games, lines, js)
    lines.append("")
    holds(games, lines, js)
    lines.append("")
    calibration(games, lines, js)
    lines.append("")
    spawn_lines(games, lines, js)
    text = "\n".join(lines) + "\n"
    print(text)
    (OUT / run / "summary.txt").write_text(text)
    (OUT / run / "summary.json").write_text(json.dumps(js, indent=1, default=str) + "\n")


def per_seed_margins(run):
    """kind -> seed -> the lone search bot's placement, score and margin over its opponents."""
    out = defaultdict(dict)
    for d in load_games(run):
        rows = seat_rows(d)
        v = [x for x in rows if x["kind"] in SEARCH]
        if len(v) != 1:
            continue
        v = v[0]
        opp = [x for x in rows if x is not v]
        om = sum(x["score"] for x in opp) / len(opp)
        out[v["kind"]][d["result"]["seed"]] = {"place": v["place"], "score": v["score"],
                                                "margin": v["score"] - om, "opp_mean": om,
                                                "opp_max": max(x["score"] for x in opp),
                                                "opp_late": sum(x["late"] for x in opp),
                                                "opp_enq": sum(x["enq"] for x in opp)}
    return out


def compare(base, other, nseeds=None):
    a, b = per_seed_margins(base), per_seed_margins(other)
    lines = [f"===== {other} minus {base}: the same search bot on the same seeds and seat"
             f" (opponents differ only as the runs define)"]
    js = {}
    for k in sorted(b):
        common = sorted(set(a.get(k, {})) & set(b[k]))
        if nseeds:
            common = common[:nseeds]
        if len(common) < 2:
            continue
        A = [a[k][s] for s in common]
        B = [b[k][s] for s in common]
        pa, pb = CI([x["place"] for x in A]), CI([x["place"] for x in B])
        ma, mb = CI([x["margin"] for x in A]), CI([x["margin"] for x in B])
        oa, ob = CI([x["opp_mean"] for x in A]), CI([x["opp_mean"] for x in B])
        sa, sb = CI([x["score"] for x in A]), CI([x["score"] for x in B])
        dp = CI([y["place"] - x["place"] for x, y in zip(A, B)])
        dm = CI([y["margin"] - x["margin"] for x, y in zip(A, B)])
        ds = CI([y["score"] - x["score"] for x, y in zip(A, B)])
        do = CI([y["opp_mean"] - x["opp_mean"] for x, y in zip(A, B)])
        wa = sum(1 for x in A if x["place"] == 1) / len(A)
        wb = sum(1 for x in B if x["place"] == 1) / len(B)
        la = sum(x["opp_late"] for x in A) / max(1, sum(x["opp_enq"] for x in A))
        lb = sum(x["opp_late"] for x in B) / max(1, sum(x["opp_enq"] for x in B))
        lines.append(f"  {k}: {len(common)} seeds ({common[0]}..{common[-1]})")
        lines.append(f"    {base:>10}: place {pa.fmt(2)}  win {100 * wa:.0f}%  score {sa.fmt()}  opp mean {oa.fmt()}"
                     f"  margin {ma.fmt()}  opp late {100 * la:.2f}%")
        lines.append(f"    {other:>10}: place {pb.fmt(2)}  win {100 * wb:.0f}%  score {sb.fmt()}  opp mean {ob.fmt()}"
                     f"  margin {mb.fmt()}  opp late {100 * lb:.2f}%")
        bm = dm.boot(0xB01)
        lines.append(f"    paired {other} - {base}: place {dp.mean:+.3f} [{dp.mean - dp.half:+.3f}, {dp.mean + dp.half:+.3f}]"
                     f" p={dp.p():.2g}; margin {dm.mean:+.0f} [{dm.mean - dm.half:+.0f}, {dm.mean + dm.half:+.0f}]"
                     f" boot [{bm[0]:+.0f}, {bm[1]:+.0f}] p={dm.p():.2g}; own score {ds.mean:+.0f}"
                     f" [{ds.mean - ds.half:+.0f}, {ds.mean + ds.half:+.0f}]; opp mean {do.mean:+.0f}"
                     f" [{do.mean - do.half:+.0f}, {do.mean + do.half:+.0f}]")
        js[k] = {"seeds": common, "base": {"place": pa.js(), "margin": ma.js(), "score": sa.js(), "opp_mean": oa.js(),
                                           "win": wa, "opp_late_rate": la},
                 "other": {"place": pb.js(), "margin": mb.js(), "score": sb.js(), "opp_mean": ob.js(),
                           "win": wb, "opp_late_rate": lb},
                 "d_place": dp.js(), "d_place_p": dp.p(), "d_margin": dm.js(), "d_margin_boot": bm,
                 "d_margin_p": dm.p(), "d_score": ds.js(), "d_opp_mean": do.js()}
    text = "\n".join(lines) + "\n"
    print(text)
    tag = f"{base}-{other}".replace("@", "_")
    (OUT / f"compare-{tag}.txt").write_text(text)
    (OUT / f"compare-{tag}.json").write_text(json.dumps(js, indent=1, default=str) + "\n")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--compare":
        n = None
        if "--seeds" in args:
            i = args.index("--seeds")
            n = int(args[i + 1])
            del args[i:i + 2]
        compare(args[1], args[2], n)
    else:
        for run in args:
            analyse(run)
