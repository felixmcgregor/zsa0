"""PyTorch side of the Rust parity check (the Rust side: `rust/crates/zsbot_az/tests/parity.rs`)."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from zsa0.az import safetensors
from zsa0.az.config import NET_PRESETS, RUST_DIR
from zsa0.az.export import export_model, load_exported, parity_vectors, randomize_bn
from zsa0.az.model import AzNet

FIXTURES = RUST_DIR / "crates" / "zsbot_az" / "tests" / "fixtures"


def test_committed_fixture_matches_pytorch():
    model = load_exported(FIXTURES / "parity_net.safetensors").eval()
    t, _ = safetensors.load(FIXTURES / "parity_vectors.safetensors.gz")
    assert t["planes"].shape[0] >= 100
    with torch.no_grad():
        p, v, a = model(
            torch.from_numpy(t["planes"].copy()), torch.from_numpy(t["scalars"].copy())
        )
    for got, name in ((p, "policy"), (v, "value"), (a, "aux")):
        assert np.abs(got.numpy() - t[name]).max() <= 1e-5, name


@pytest.mark.parametrize("name", list(NET_PRESETS))
def test_rust_matches_pytorch(tool: Path, tmp_path: Path, name: str):
    torch.manual_seed(1)
    m = AzNet(NET_PRESETS[name])
    randomize_bn(m, 2)
    m.eval()
    export_model(m, tmp_path / "net.safetensors")
    parity_vectors(m, 128, tmp_path / "vectors.safetensors", seed=4)
    out = subprocess.run(
        [
            str(tool),
            "parity",
            "--model",
            str(tmp_path / "net.safetensors"),
            "--vectors",
            str(tmp_path / "vectors.safetensors"),
        ],
        capture_output=True,
        text=True,
    )
    res = json.loads(out.stdout)
    assert res["samples"] == 128
    assert res["ok"] and res["worst"] <= 1e-4, res
