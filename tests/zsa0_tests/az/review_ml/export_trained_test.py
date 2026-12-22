"""az-review-ml (learning-correctness lens): the nets the smoke campaign really trained.

* `test_trained_checkpoints_match_rust_on_real_inputs`: `parity_test.py` checks random nets on
  random inputs. Here: each generation's `ckpt.pt` (PyTorch, eval mode, trained batch-norm
  statistics) against its exported `net.safetensors` in Rust (`zs-az-tool parity`) and in
  PyTorch (`load_exported`), on real self-play inputs read from the shards.
* `test_best_is_the_promoted_generation`: `best.safetensors` (what self-play and the bot load) is
  byte-identical to the net `state.json` names as best.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from zsa0.az.export import load_exported, parity_vectors

from ._smoke import load_ckpt, need_smoke, shards


def _real_inputs(smoke: Path, n: int) -> dict[str, np.ndarray]:
    t, _ = shards(smoke / "data" / "gen002")[0]
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(t["legal"]), size=n, replace=False))
    return {
        "planes": t["planes"][idx].astype(np.float32),
        "scalars": t["scalars"][idx].astype(np.float32),
    }


def test_trained_checkpoints_match_rust_on_real_inputs(tool: Path, tmp_path: Path):
    smoke = need_smoke()
    inputs = _real_inputs(smoke, 300)
    for gen in ("gen000", "gen001", "gen002"):
        model = load_ckpt(smoke / gen / "ckpt.pt")
        exported = smoke / gen / "net.safetensors"
        # PyTorch: checkpoint vs the folded export.
        folded = load_exported(exported).eval()
        with torch.no_grad():
            x = (
                torch.from_numpy(inputs["planes"]),
                torch.from_numpy(inputs["scalars"]),
            )
            for a, b in zip(model(*x), folded(*x)):
                assert (a - b).abs().max().item() < 1e-4, gen
        # Rust: the export vs the checkpoint's outputs.
        vec = tmp_path / f"{gen}.safetensors"
        parity_vectors(model, len(inputs["planes"]), vec, inputs=inputs)
        out = subprocess.run(
            [str(tool), "parity", "--model", str(exported), "--vectors", str(vec)],
            capture_output=True,
            text=True,
        )
        res = json.loads(out.stdout)
        print(gen, res)
        assert res["samples"] == 300 and res["ok"] and res["worst"] <= 1e-4, (gen, res)


def test_best_is_the_promoted_generation():
    smoke = need_smoke()
    state = json.loads((smoke / "state.json").read_text())
    assert (smoke / "best.safetensors").read_bytes() == (
        smoke / state["best"]
    ).read_bytes()
