"""Adversarial review (search and systems lens): self-play is fixed-work, so its shards must not
depend on the number of generator threads or on the run.

Needs `zs-az-selfplay` (built into `rust/target-az-review-sys` or `rust/target-az`) and the
smoke model; skipped otherwise.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from zsa0.az import safetensors
from zsa0.az.config import REPO_ROOT, RUNS_DIR

MODEL = RUNS_DIR / "smoke" / "best.safetensors"


def _bin() -> Path:
    for d in (
        os.environ.get("ZSAZ_REVIEW_TARGET", ""),
        str(REPO_ROOT / "rust" / "target-az-review-sys"),
        str(REPO_ROOT / "rust" / "target-az"),
    ):
        if d and (Path(d) / "release" / "zs-az-selfplay").exists():
            return Path(d) / "release" / "zs-az-selfplay"
    pytest.skip("zs-az-selfplay not built")


def _run(out: Path, threads: int) -> dict[str, dict[str, np.ndarray]]:
    if not MODEL.exists():
        pytest.skip("no smoke model")
    cmd = [str(_bin()), "--out", str(out), "--model", str(MODEL), "--games", "3",
           "--threads", str(threads), "--sims", "16", "--fast-sims", "4", "--max-ticks", "150",
           "--seed-base", "31337"]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, timeout=600)
    return {f.name: safetensors.load(f)[0] for f in sorted(out.glob("g*.safetensors.gz"))}


def test_selfplay_shards_do_not_depend_on_threads_or_run(tmp_path):
    a = _run(tmp_path / "t1", 1)
    b = _run(tmp_path / "t2", 2)
    assert sorted(a) == sorted(b) and len(a) == 3
    diffs = []
    for name in a:
        for k in a[name]:
            if not np.array_equal(a[name][k], b[name][k]):
                diffs.append(f"{name}:{k}")
    print("shards:", {n: int(t["legal"].shape[0]) for n, t in a.items()}, "differences:", diffs)
    assert not diffs, f"self-play output differs between runs: {diffs}"
