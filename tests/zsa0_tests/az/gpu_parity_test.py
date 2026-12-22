"""Batched evaluation gives the network outputs the competition bot computes: the PyTorch
batcher (CPU, fp32) against the Rust kernels on positions from real games, and
BatchedEvaluator + batcher against the Rust `NetEvaluator` inside the search.

Needs the zsaz extension (skipped otherwise); docs/GPU.md has the build command."""

from pathlib import Path

import numpy as np
import pytest
import torch

from zsa0.az.config import NET_PRESETS
from zsa0.az.export import export_model, randomize_bn
from zsa0.az.gpu import OUT_WIDTH, Batcher, load_zsaz, run_driver
from zsa0.az.model import AzNet


@pytest.fixture(scope="module")
def zsaz():
    try:
        return load_zsaz()
    except ImportError as e:
        pytest.skip(str(e))


def _model(tmp: Path, name: str, seed: int) -> Path:
    torch.manual_seed(seed)
    m = AzNet(NET_PRESETS[name])
    randomize_bn(m, seed)
    return export_model(m.eval(), tmp / f"{name}-{seed}.safetensors")


@pytest.mark.parametrize("name", ["tiny", "small"])
def test_batcher_matches_the_rust_kernels_on_game_positions(zsaz, tmp_path: Path, name: str):
    path = _model(tmp_path, name, 4)
    cfg = NET_PRESETS[name]
    planes, scalars, legal = zsaz.greedy_positions(cfg.radius, games=2, every=15, max_ticks=300, seed=11)
    n = planes.shape[0]
    assert n >= 60 and planes.shape[1:] == (cfg.planes, cfg.side, cfg.side) and scalars.shape == (n, cfg.scalars)
    assert legal.shape == (n,) and (legal > 0).all()
    want = zsaz.rust_forward(str(path), planes, scalars, 64)
    got = Batcher(path, device="cpu", max_batch=48, threads=2).forward_numpy(planes, scalars)
    assert got.shape == want.shape == (n, OUT_WIDTH)
    assert np.abs(got - want).max() < 1e-5


def test_batched_evaluator_matches_net_evaluator_in_search(zsaz, tmp_path: Path):
    path = _model(tmp_path, "tiny", 5)
    drv = zsaz.parity_run(str(path), games=2, every=25, max_ticks=400, threads=3, search_sims=24, seed=7)
    res, rep = run_driver(drv, Batcher(path, device="cpu", max_batch=64, threads=2))
    assert res["states"] >= 20 and rep is not None and rep["rows"] >= res["rows"]
    assert res["max_abs_logit_diff"] < 1e-5
    assert res["max_abs_prior_diff"] < 1e-6 and res["max_abs_value_diff"] < 1e-6
    # The same search (seed, root) with either evaluator visits the same children the same number of times.
    assert res["identical_searches"] == res["searches"] == res["states"]
    assert res["mean_visit_l1_share"] == 0.0


def test_model_config_and_feature_layout(zsaz, tmp_path: Path):
    path = _model(tmp_path, "tiny", 6)
    cfg = zsaz.model_config(str(path))
    assert cfg["radius"] == NET_PRESETS["tiny"].radius
    layout = zsaz.feature_layout()
    assert len(layout["scalars"]) == zsaz.N_SCALARS
    assert zsaz.OUT_WIDTH == OUT_WIDTH and zsaz.MAX_REQUEST_ROWS == 4
