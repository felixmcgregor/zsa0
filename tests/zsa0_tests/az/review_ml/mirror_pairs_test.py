"""az-review-ml (learning-correctness lens): `shards.Mirror` on real encoder output.

`rust/crates/zsbot_az/tests/review_ml_mirror.rs` (run with `ZSAZ_REVIEW_DUMP=DIR`) writes the
inputs of 84 (state, animal) pairs and of the same states mirrored in x (and in y), built by
mirroring the game itself. `Mirror.apply` on the original inputs must give the mirrored game's
inputs, and its legal-bit swap must give the mirrored game's legal mask. Skipped unless
`ZSAZ_REVIEW_DUMP` points at that directory.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from zsa0.az.config import N_SCALARS
from zsa0.az.shards import Mirror, read_shard


@pytest.mark.parametrize("axis", ["x", "y"])
def test_python_mirror_matches_mirrored_games(axis: str):
    d = os.environ.get("ZSAZ_REVIEW_DUMP")
    if not d or not (Path(d) / f"mirror_pairs_{axis}_orig.safetensors.gz").exists():
        pytest.skip("ZSAZ_REVIEW_DUMP not set (run review_ml_mirror.rs with it first)")
    a, info = read_shard(Path(d) / f"mirror_pairs_{axis}_orig.safetensors.gz")
    b, _ = read_shard(Path(d) / f"mirror_pairs_{axis}_mirrored.safetensors.gz")
    m = Mirror(info["layout"], N_SCALARS)
    n = len(a["legal"])
    flip = torch.ones(n, dtype=torch.bool)
    keep = torch.zeros(n, dtype=torch.bool)
    fx, fy = (flip, keep) if axis == "x" else (keep, flip)
    planes, scalars, policy, legal = m.apply(
        torch.from_numpy(a["planes"].astype(np.float32)),
        torch.from_numpy(a["scalars"].astype(np.float32)),
        torch.from_numpy(a["policy"].copy()),
        torch.from_numpy(a["legal"].astype(np.int64)),
        fx,
        fy,
    )
    assert np.array_equal(planes.numpy(), b["planes"].astype(np.float32))
    assert np.array_equal(scalars.numpy(), b["scalars"].astype(np.float32))
    assert np.array_equal(legal.numpy(), b["legal"].astype(np.int64)), (
        "legal bits vs the mirrored game"
    )
    want = [0.1, 0.2, 0.4, 0.3, 0.0] if axis == "x" else [0.2, 0.1, 0.3, 0.4, 0.0]
    assert np.allclose(policy.numpy(), np.tile(want, (n, 1)))
    assert n >= 80
