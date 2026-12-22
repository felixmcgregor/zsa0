"""Batched self-play plays the games the CPU generator plays and writes the same shards, bit for
bit, unless PyTorch's rounding tips a near-tie in a search (once in 80,000 simulations with a
trained net; the batcher runs fp32 on the CPU here). Needs a zsaz build with batched self-play, i.e. zsbot_az with the `run_with` hook
(docs/GPU.md); skipped otherwise. To run it against a hooked build elsewhere, point
`ZSAZ_LIB` at its `libzsaz.so`."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from zsa0.az.config import NET_PRESETS
from zsa0.az.export import export_model, randomize_bn
from zsa0.az.gpu import Batcher, batched_selfplay, load_zsaz, run_driver
from zsa0.az.model import AzNet
from zsa0.az.shards import load_dirs, read_shard

TIMING = ("elapsed_s", "ms_per_tick")


@pytest.fixture(scope="module")
def zsaz():
    try:
        return load_zsaz()
    except ImportError as e:
        pytest.skip(str(e))


def _gen_cfg(model: Path) -> dict:
    return {"games": 3, "threads": 2, "seed_base": 777, "model": str(model), "sims": 12, "fast_sims": 4,
            "full_prob": 0.5, "record_prob": 1.0, "fast_record_prob": 0.3, "max_ticks": 60}  # fmt: skip


def _model(tmp: Path) -> Path:
    torch.manual_seed(2)
    m = AzNet(NET_PRESETS["tiny"])
    randomize_bn(m, 3)
    return export_model(m.eval(), tmp / "tiny.safetensors")


def _strip(meta: dict) -> dict:
    return {k: ({kk: vv for kk, vv in v.items() if kk not in TIMING} if k == "game" else v) for k, v in meta.items()}


def test_without_the_hook_selfplay_says_why(zsaz, tmp_path: Path):
    if zsaz.HAS_SELFPLAY:
        pytest.skip("this build has batched self-play")
    with pytest.raises(RuntimeError, match="run_with"):
        zsaz.selfplay(json.dumps(_gen_cfg(tmp_path / "x.safetensors")), str(tmp_path / "out"))


def test_batched_shards_equal_cpu_shards(zsaz, tmp_path: Path):
    if not zsaz.HAS_SELFPLAY:
        pytest.skip("zsaz built without batched self-play (zsbot_az lacks the run_with hook)")
    cfg = _gen_cfg(_model(tmp_path))
    cpu_games = zsaz.selfplay(json.dumps(cfg), str(tmp_path / "cpu"), backend="cpu").join()
    summary = batched_selfplay(cfg, tmp_path / "batched", device="cpu", max_batch=64, torch_threads=2)
    assert summary["games"] == len(cpu_games) == 3 and summary["backend"] == "torch"
    assert summary["batcher"]["rows"] > 0 and summary["batcher"]["nonfinite_batches"] == 0
    names = sorted(p.name for p in (tmp_path / "cpu").glob("g*.safetensors.gz"))
    identical: list[int] = []
    assert names == sorted(p.name for p in (tmp_path / "batched").glob("g*.safetensors.gz")) and len(names) == 3
    for name in names:
        ta, ma = read_shard(tmp_path / "cpu" / name)
        tb, mb = read_shard(tmp_path / "batched" / name)
        assert {k: (v.dtype, v.shape[1:]) for k, v in ta.items()} == {k: (v.dtype, v.shape[1:]) for k, v in tb.items()}
        assert ma["config"] == mb["config"]
        if _strip(ma) == _strip(mb) and all(np.array_equal(ta[k], tb[k]) for k in ta):
            identical.append(int(name[1:7]))
    assert len(identical) >= 2, identical  # a near-tie may change one of the three games
    def games(d: str) -> list:
        return sorted((json.loads(line) for line in (tmp_path / d / "games.jsonl").open()), key=lambda g: g["index"])
    def lines(d: str) -> list:
        return [{k: v for k, v in g.items() if k not in TIMING} for g in games(d) if g["index"] in identical]
    assert lines("cpu") == lines("batched")
    # train.py's loader reads them.
    assert len(load_dirs([tmp_path / "batched"])) == summary["samples"]
    # A rerun skips the games whose shards exist (resume), like the CPU generator.
    again = batched_selfplay(cfg, tmp_path / "batched", device="cpu", max_batch=64, torch_threads=2)
    assert again["games"] == 0


def test_the_progress_log_shows_a_running_game(zsaz, tmp_path: Path):
    if not zsaz.HAS_SELFPLAY:
        pytest.skip("zsaz built without batched self-play")
    cfg = {**_gen_cfg(_model(tmp_path)), "games": 1, "max_ticks": 150}
    lines: list[str] = []
    driver = zsaz.selfplay(json.dumps(cfg), str(tmp_path / "out"))
    run_driver(driver, Batcher(cfg["model"], device="cpu", max_batch=64), log=lines.append, every_s=0.05)
    first = json.loads(lines[0])["progress"]
    assert first["games"] == 0 and first["states_per_s"] > 0
    assert set(first) == {"elapsed_s", "games", "states_per_s"}  # no counters that self-play does not keep


def test_a_broken_net_stops_selfplay(zsaz, tmp_path: Path):
    if not zsaz.HAS_SELFPLAY:
        pytest.skip("zsaz built without batched self-play")
    m = AzNet(NET_PRESETS["tiny"])
    m.value.weight.data.fill_(float("nan"))
    cfg = _gen_cfg(export_model(m.eval(), tmp_path / "nan.safetensors"))
    with pytest.raises(FloatingPointError, match="nan.safetensors"):
        batched_selfplay(cfg, tmp_path / "out", device="cpu", max_batch=64)
    assert not list((tmp_path / "out").glob("g*.safetensors.gz"))
