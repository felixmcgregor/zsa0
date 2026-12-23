#!/usr/bin/env python3
"""How long AlphaZero needs for a move on one CPU thread, for different numbers of tries.

    python3 scripts/move_times.py [--arena rust/target-az/release/zs-az-arena] [--out runs/az/compute/moves]

Plays the first 260 ticks of two simulator maps per setting (one for the 150 ms bot), one game at a time,
and reads the bot's own times from the replays' notes. Run it on an otherwise idle machine: it takes a
minute and a half.
"""

import argparse
import gzip
import json
import re
import shutil
import statistics as st
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def notes(folder, last):
    """AlphaZero's notes (seat 0) for ticks 11 to `last`; not the ticks on which it only waited."""
    for f in sorted(folder.glob("*.gz")):
        with gzip.open(f, "rt") as fh:
            for line in map(json.loads, fh):
                note = line.get("note", {}).get("0", "")
                if line["type"] == "tick" and 10 < line["state"]["tick"] < last and note and "drain" not in note:
                    yield note


def ms(note):
    us = re.search(r"(\d+)us$", note)
    return int(us[1]) / 1000 if us else float(re.search(r"([\d.]+)ms", note)[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arena", default="rust/target-az/release/zs-az-arena")
    ap.add_argument("--model", default="models/alphazero-gen17.safetensors")
    ap.add_argument("--out", default="runs/az/compute/moves")
    ap.add_argument("--tries", default="0,16,64,300", help="0: the network's favourite move, no search")
    args = ap.parse_args()
    out = ROOT / args.out
    rows = []
    for n in [int(x) for x in args.tries.split(",")] + ["150 ms"]:
        spec = {0: "policy=1", "150 ms": "ms=150"}.get(n, f"sims={n}")
        folder = out / str(n).replace(" ", "")
        shutil.rmtree(folder, ignore_errors=True)
        cmd = [ROOT / args.arena, "run", "--players", f"builtin:az:model={ROOT / args.model},points=10,{spec}"]
        cmd += ["builtin:sister-rs"] * 3 + ["--games", "1" if n == "150 ms" else "2", "--seed", "97101", "--max-ticks", "260"]
        cmd += ["--timing", "fixed", "--jobs", "1", "--quiet", "--replay-dir", folder / "replays", "--out", folder]
        subprocess.run([str(c) for c in cmd], check=True, stdout=subprocess.DEVNULL)
        found = list(notes(folder / "replays", 225))
        times = sorted(map(ms, found))
        tries = n if n != "150 ms" else st.median(int(re.search(r"sims=(\d+)", x)[1]) for x in found)
        rows.append({"setting": n, "tries": tries, "moves": len(times), "median_ms": st.median(times),
                     "p99_ms": times[int(0.99 * len(times))]})
        print(rows[-1])
    (out / "moves.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
