#!/usr/bin/env python3
"""Tournament scheduler: plays the tournament runs with `zs-tournament game`, one process per game.

Runs (job lists are fixed and recorded in runs/tournament/<run>/plan.json):
  T1   for each variant V in uct, macro, beam: [V, sister-rs x3], 64 seeds, the same seeds and the
       same seat for V on a given seed (balanced: V sits in each seat 16 times), seed-major order.
  T2   [uct, macro, beam, sister-rs]: 12 seeds x 4 rotations; the base order of each seed is one of
       the 6 cyclic orders, so every bot sits in every seat 12 times and every cyclic neighbour
       arrangement occurs equally often.
  T3   BEST with the tracker vs BEST with act_with_truth (truth=1), the first 24 T1 seeds, same seats.
  T4   BEST at 75 ms, at 150 ms (control), and at 150 ms with the real engine's tick schedule
       (--engine-first-tick-ms 286 --engine-tick-ms 5), the first 24 T1 seeds, same seats.
  T1x  BEST and SECOND vs three real sisterbottinas (BotBridge, stdio), the first 24 T1 seeds,
       same seats; a game starts only while the 1-minute load is below 16.

Scheduling: every run has a slot share; slots are split between the runs that still have jobs.
A game uses 1 slot per search bot (T2: 3; T1x counts 3 for the three .NET processes). Within a
run jobs start in plan order (seed-major). Before starting any game: if a process running
scripts/engine_match.py exists, the 1-minute load must be below 18 (and gated starts are spaced
45 s apart so the load average can catch up). After each game, if a search bot's think-time p99
was above 160 ms or it had late commands, the slot limit drops by one (min 3); after 8 clean games
in a row it rises by one again (up to --max-slots). The 1-minute load is logged every 60 s.

usage:
  tournament.py run T1 [T2 ...] [--best beam --second macro] [--max-slots 6] [--dry-run]
  touch runs/tournament/STOP   -> no new games; exits when the running ones are done
"""

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/felix/personal/zsa0")
OUT = ROOT / "runs" / "tournament"
BIN = OUT / "bin" / "zs-tournament"
VARIANTS = ["uct", "macro", "beam"]
SISTER_RS = "builtin:sister-rs"
REAL_SISTER = ('stdio:sister=dotnet /home/felix/personal/zsa0/dotnet/out/botbridge/BotBridge.dll '
               '--workdir "$ZS_ARENA_WORKDIR"')
T1_SEEDS = list(range(31001, 31065))
T2_SEEDS = list(range(32001, 32013))
SEARCH_KINDS = {"uct", "macro", "beam"}

ENGINE_LOAD_MAX = 18.0
T1X_LOAD_MAX = 16.0
GATED_SPACING_S = 45.0
P99_MAX = 160.0


def t1_seat(i):
    """Seat of the variant in T1 game i: each block of 4 games is a seeded permutation of 0..3."""
    block = i // 4
    perm = [0, 1, 2, 3]
    random.Random(910_000 + block).shuffle(perm)
    return perm[i % 4]


def job(run, jid, gi, seed, players, weight=1, budget=150, efirst=0.0, etick=0.0, gate=None,
        arm=None):
    return {"run": run, "id": jid, "game_index": gi, "seed": seed, "players": players,
            "weight": weight, "budget_ms": budget, "engine_first_tick_ms": efirst,
            "engine_tick_ms": etick, "max_ticks": 2000, "gate_load": gate, "arm": arm}


def plan_t1():
    jobs = []
    for i, seed in enumerate(T1_SEEDS):
        seat = t1_seat(i)
        for v in VARIANTS:
            players = [SISTER_RS] * 4
            players[seat] = f"builtin:{v}"
            jobs.append(job("T1", f"T1-{v}-{seed}", i, seed, players, arm=v))
    return jobs


def cyclic_orders(items):
    """The 6 distinct cyclic orders of 4 items (first item fixed)."""
    first, rest = items[0], items[1:]
    out = []
    for a in rest:
        for b in rest:
            for c in rest:
                if len({a, b, c}) == 3:
                    out.append([first, a, b, c])
    return out


def plan_t2():
    bots = ["builtin:uct", "builtin:macro", "builtin:beam", SISTER_RS]
    cyc = cyclic_orders(bots)
    jobs = []
    for j, seed in enumerate(T2_SEEDS):
        base = cyc[j % 6]
        for r in range(4):
            players = base[r:] + base[:r]
            jobs.append(job("T2", f"T2-{seed}-r{r}", 4 * j + r, seed, players, weight=3, arm=f"r{r}"))
    return jobs


def plan_t3(best):
    jobs = []
    for i, seed in enumerate(T1_SEEDS[:24]):
        seat = t1_seat(i)
        for arm, spec in [("tracker", f"builtin:{best}"), ("truth", f"builtin:{best}:truth=1")]:
            players = [SISTER_RS] * 4
            players[seat] = spec
            jobs.append(job("T3", f"T3-{arm}-{seed}", i, seed, players, arm=arm))
    return jobs


def plan_t4(best):
    jobs = []
    for i, seed in enumerate(T1_SEEDS[:24]):
        seat = t1_seat(i)
        players = [SISTER_RS] * 4
        players[seat] = f"builtin:{best}"
        jobs.append(job("T4", f"T4-b75-{seed}", i, seed, players, budget=75, arm="b75"))
        jobs.append(job("T4", f"T4-b150-{seed}", i, seed, players, budget=150, arm="b150"))
        jobs.append(job("T4", f"T4-eng-{seed}", i, seed, players, budget=150, efirst=286.0,
                        etick=5.0, arm="eng"))
    return jobs


def plan_t1x(best, second):
    jobs = []
    for i, seed in enumerate(T1_SEEDS[:24]):
        seat = t1_seat(i)
        for v in [best, second]:
            players = [REAL_SISTER] * 4
            players[seat] = f"builtin:{v}"
            jobs.append(job("T1x", f"T1x-{v}-{seed}", i, seed, players, weight=3,
                            gate=T1X_LOAD_MAX, arm=v))
    return jobs


def plan_smoke():
    """Short games of every kind, to test the pipeline (not results)."""
    jobs = []
    for i, seed in enumerate([99001, 99002]):
        for v in VARIANTS:
            players = [SISTER_RS] * 4
            players[i % 4] = f"builtin:{v}"
            jobs.append(job("SMOKE", f"S-{v}-{seed}", i, seed, players, arm=v))
    jobs.append(job("SMOKE", "S-t2-99003", 2, 99003,
                    ["builtin:beam", "builtin:uct", SISTER_RS, "builtin:macro"], weight=3, arm="t2"))
    jobs.append(job("SMOKE", "S-real-99004", 3, 99004,
                    [REAL_SISTER, "builtin:beam", REAL_SISTER, REAL_SISTER], weight=3, arm="real"))
    for j in jobs:
        j["max_ticks"] = 300
    return jobs


SHARES = {"T1": 6, "T2": 3, "T3": 2, "T4": 2, "T1x": 6, "SMOKE": 6}
MAX_CONCURRENT = {"T1x": 2}


def build_plan(runs, best, second):
    plans = {}
    for r in runs:
        if r == "SMOKE":
            plans[r] = plan_smoke()
        elif r == "T1":
            plans[r] = plan_t1()
        elif r == "T2":
            plans[r] = plan_t2()
        elif r in ("T3", "T4", "T1x") and not best:
            sys.exit(f"{r} needs --best")
        elif r == "T3":
            plans[r] = plan_t3(best)
        elif r == "T4":
            plans[r] = plan_t4(best)
        elif r == "T1x":
            if not second:
                sys.exit("T1x needs --second")
            plans[r] = plan_t1x(best, second)
        else:
            sys.exit(f"unknown run {r}")
    return plans


# ------------------------------------------------------------------------------------ system

def load1():
    with open("/proc/loadavg") as f:
        return float(f.read().split()[0])


def loadavg():
    with open("/proc/loadavg") as f:
        p = f.read().split()
        return float(p[0]), float(p[1]), float(p[2])


def engine_match_running():
    """True if a python process runs scripts/engine_match.py (the lead's real-engine batches)."""
    me = os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
        except OSError:
            continue
        if len(argv) >= 2 and "python" in os.path.basename(argv[0]) and any(
                a.endswith("engine_match.py") for a in argv[1:]):
            return True
    return False


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg, path=OUT / "scheduler.log"):
    line = f"{now()} {msg}"
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------------------- running

def job_done(j):
    return (OUT / j["run"] / "games" / f"{j['id']}.json").exists()


def start_job(j, ctx):
    run_dir = OUT / j["run"]
    replay_dir = run_dir / "replays" / (j["arm"] or "all")
    meta = dict(j)
    meta.update({"started": now(), "load1_start": load1(), "max_slots": ctx["max_slots"],
                 "running_games": len(ctx["running"]),
                 "running_slots": sum(r["job"]["weight"] for r in ctx["running"].values()),
                 "engine_match": ctx["engine_match"]})
    cmd = [str(BIN), "game", "--run-dir", str(run_dir), "--job", j["id"], "--seed", str(j["seed"]),
           "--game-index", str(j["game_index"]), "--budget-ms", str(j["budget_ms"]),
           "--max-ticks", str(j["max_ticks"]), "--engine-first-tick-ms",
           str(j["engine_first_tick_ms"]), "--engine-tick-ms", str(j["engine_tick_ms"]),
           "--replay-dir", str(replay_dir), "--meta", json.dumps(meta), "--players"] + j["players"]
    env = dict(os.environ)
    env["PATH"] = f"{Path.home()}/.dotnet:" + env.get("PATH", "")
    env.update({"DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_NOLOGO": "1", "HUSKY": "0"})
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    out = open(run_dir / "logs" / f"{j['id']}.log", "w")
    p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=str(run_dir),
                         start_new_session=True)
    ctx["running"][j["id"]] = {"proc": p, "job": j, "t0": time.time(), "out": out,
                               "load_start": meta["load1_start"]}
    log(f"start {j['id']} pid={p.pid} load1={meta['load1_start']:.1f} slots="
        f"{meta['running_slots'] + j['weight']}/{ctx['max_slots']} engine_match={ctx['engine_match']}")


def finish_job(jid, ctx):
    r = ctx["running"].pop(jid)
    r["out"].close()
    j = r["job"]
    code = r["proc"].returncode
    path = OUT / j["run"] / "games" / f"{jid}.json"
    if code != 0 or not path.exists():
        log(f"FAILED {jid} exit={code} (see {OUT / j['run'] / 'logs' / (jid + '.log')})")
        ctx["failures"][jid] = ctx["failures"].get(jid, 0) + 1
        return
    d = json.loads(path.read_text())
    d["meta"]["load1_end"] = load1()
    d["meta"]["finished"] = now()
    path.write_text(json.dumps(d) + "\n")
    with open(OUT / j["run"] / "results.jsonl", "a") as f:
        f.write(json.dumps(d["result"]) + "\n")
    # Adaptive concurrency on the search bots' timing.
    bad = []
    rec = d["record"]
    for seat, st in enumerate(rec["instrumented"]):
        if not st or st.get("kind") not in SEARCH_KINDS:
            continue
        late = d["result"]["seats"][seat]["late_commands"]
        p99 = st["think_ms"]["p99"]
        if p99 > P99_MAX or late > 0:
            bad.append(f"{st['kind']}@s{seat} p99={p99:.1f} late={late}")
    desc = " ".join(f"{s['spec'].replace('builtin:', '')}={s['score']}({s['placement']})"
                    for s in d["result"]["seats"])
    log(f"done  {jid} {time.time() - r['t0']:.0f}s load1 {r['load_start']:.1f}->{d['meta']['load1_end']:.1f} {desc}"
        + (f" TIMING: {'; '.join(bad)}" if bad else ""))
    if bad:
        ctx["clean"] = 0
        if ctx["max_slots"] > ctx["min_slots"]:
            ctx["max_slots"] -= 1
            log(f"slots -> {ctx['max_slots']} (timing)")
    else:
        ctx["clean"] += 1
        if ctx["clean"] >= 8 and ctx["max_slots"] < ctx["cap_slots"]:
            ctx["max_slots"] += 1
            ctx["clean"] = 0
            log(f"slots -> {ctx['max_slots']} (8 clean games)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "plan"])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--best")
    ap.add_argument("--second")
    ap.add_argument("--max-slots", type=int, default=6)
    ap.add_argument("--min-slots", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-gate", action="store_true",
                    help="ignore the engine_match.py load gate (only for the short SMOKE run)")
    a = ap.parse_args()
    plans = build_plan(a.runs, a.best, a.second)
    OUT.mkdir(parents=True, exist_ok=True)
    for r, jobs in plans.items():
        d = OUT / r
        d.mkdir(parents=True, exist_ok=True)
        plan_path = d / "plan.json"
        new = {"run": r, "best": a.best, "second": a.second, "jobs": jobs}
        if plan_path.exists():
            old = json.loads(plan_path.read_text())
            if old["jobs"] != jobs:
                sys.exit(f"{plan_path} exists with a different job list; refusing to mix plans")
        else:
            plan_path.write_text(json.dumps(new, indent=1) + "\n")
    pending = {r: [j for j in jobs if not job_done(j)] for r, jobs in plans.items()}
    log(f"scheduler pid={os.getpid()} runs={a.runs} best={a.best} second={a.second} pending="
        + ", ".join(f"{r}:{len(v)}" for r, v in pending.items()))
    if a.cmd == "plan" or a.dry_run:
        for r, jobs in pending.items():
            for j in jobs[:6]:
                print(r, j["id"], j["seed"], j["players"], j["budget_ms"], j["engine_first_tick_ms"])
        return
    ctx = {"running": {}, "max_slots": a.max_slots, "cap_slots": a.max_slots,
           "min_slots": a.min_slots, "clean": 0, "failures": {}, "engine_match": False,
           "last_gated": 0.0, "last_load_log": 0.0}
    stop_file = OUT / "STOP"
    stopping = False

    def on_signal(sig, frame):
        nonlocal stopping
        stopping = True
        log(f"signal {sig}: no new games; waiting for the running ones")

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    while True:
        for jid in [k for k, r in ctx["running"].items() if r["proc"].poll() is not None]:
            finish_job(jid, ctx)
        for r in pending:
            pending[r] = [j for j in pending[r] if not job_done(j) and j["id"] not in ctx["running"]
                          and ctx["failures"].get(j["id"], 0) < 2]
        t = time.time()
        ctx["engine_match"] = engine_match_running() and not a.no_gate
        if t - ctx["last_load_log"] >= 60:
            ctx["last_load_log"] = t
            l1, l5, l15 = loadavg()
            with open(OUT / "load.log", "a") as f:
                f.write(json.dumps({"t": now(), "epoch": round(t), "load1": l1, "load5": l5,
                                    "load15": l15, "running": sorted(ctx["running"]),
                                    "slots": sum(r["job"]["weight"] for r in ctx["running"].values()),
                                    "max_slots": ctx["max_slots"],
                                    "engine_match": ctx["engine_match"]}) + "\n")
        if stop_file.exists() and not stopping:
            stopping = True
            log("STOP file: no new games; waiting for the running ones")
        if not any(pending.values()) and not ctx["running"]:
            log("all jobs done")
            break
        if stopping:
            if not ctx["running"]:
                log("stopped")
                break
            time.sleep(2)
            continue
        used = sum(r["job"]["weight"] for r in ctx["running"].values())

        def run_used(r):
            return sum(x["job"]["weight"] for x in ctx["running"].values() if x["job"]["run"] == r)

        # Fair share: the run with the lowest used/share ratio goes first; a run with nothing
        # running whose next game does not fit yet reserves the slots that free up.
        cands = sorted((r for r in pending if pending[r]),
                       key=lambda r: (run_used(r) / SHARES[r], a.runs.index(r)))
        for r in cands:
            j = pending[r][0]
            if sum(1 for x in ctx["running"].values() if x["job"]["run"] == r) >= MAX_CONCURRENT.get(r, 99):
                continue
            gated = ctx["engine_match"] or j["gate_load"] is not None
            if gated:
                limit = min(ENGINE_LOAD_MAX if ctx["engine_match"] else 99.0,
                            j["gate_load"] if j["gate_load"] is not None else 99.0)
                if t - ctx["last_gated"] < GATED_SPACING_S or load1() >= limit:
                    continue
            if used + j["weight"] > ctx["max_slots"]:
                if run_used(r) == 0:
                    break
                continue
            if gated:
                ctx["last_gated"] = t
            start_job(j, ctx)
            pending[r].pop(0)
            break  # one start per loop iteration
        time.sleep(2)


if __name__ == "__main__":
    main()
