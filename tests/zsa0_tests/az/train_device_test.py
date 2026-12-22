"""Training across devices: the mixed-precision step, the statistics read-back, and nets trained
on a GPU loading on a machine without one. The CUDA cases run only where there is a GPU
(scripts/gpu/setup.sh runs this suite); the CPU cases run the same code with the autocast type
forced, since CPU autocast supports it."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from zsa0.az import safetensors, train as train_module
from zsa0.az.config import NetConfig, TrainConfig
from zsa0.az.export import export_model, load_exported
from zsa0.az.gpu import load_model
from zsa0.az.model import AzNet
from zsa0.az.train import train

from .train_test import write_fake_shard

NET = NetConfig(radius=2, channels=16, blocks=1, embed=16, hidden=32)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("shards")
    for g in range(4):
        write_fake_shard(d / f"g{g:06d}.safetensors.gz", 256, 5, g)
    return d


def _config(**kw) -> TrainConfig:
    base = dict(steps=150, batch_size=128, lr=3e-3, warmup_steps=10, eval_every=70, holdout_fraction=0.25, threads=2)
    return TrainConfig(**{**base, **kw})  # type: ignore[arg-type]


def _check_files(out: Path) -> None:
    """What a machine without a GPU does with the results, plus the format the Rust net loads."""
    ckpt = torch.load(out / "ckpt.pt", weights_only=False)  # no map_location: CPU tensors only
    assert {v.device.type for v in ckpt["model"].values()} == {"cpu"}
    a, cfg = load_model(out / "ckpt.pt", torch.device("cpu"))
    b = load_exported(out / "net.safetensors")
    x = torch.rand(8, cfg.planes, cfg.side, cfg.side), torch.rand(8, cfg.scalars)
    with torch.no_grad():
        for u, v in zip(a(*x), b(*x)):
            assert torch.allclose(u, v, atol=1e-5)
    tensors, _ = safetensors.load(out / "net.safetensors")
    reference, _ = safetensors.load(export_model(AzNet(NET).eval(), out / "reference.safetensors"))
    assert {k: (v.dtype, v.shape) for k, v in tensors.items()} == {k: (v.dtype, v.shape) for k, v in reference.items()}


@cuda
@pytest.mark.parametrize("amp", ["auto", "fp16", "off"])
def test_training_on_cuda_learns_and_its_files_load_on_the_cpu(data, tmp_path, amp):
    res = train([data], tmp_path, NET, _config(device="cuda", amp=amp))
    assert res["device"].startswith("cuda") and res["holdout"]["policy_top1"] > 0.9, res["holdout"]
    assert res["amp"] == {"off": "fp32", "fp16": "float16"}.get(amp, res["amp"])
    _check_files(tmp_path)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_the_mixed_precision_step_learns(data, tmp_path, monkeypatch, dtype):
    monkeypatch.setattr(train_module, "amp_dtype", lambda device, amp: dtype)
    res = train([data], tmp_path, NET, _config(device="cpu"))
    assert res["amp"] == str(dtype).replace("torch.", "")
    assert res["holdout"]["policy_top1"] > 0.9, res["holdout"]
    _check_files(tmp_path)


def test_the_cpu_ignores_amp_and_how_often_statistics_are_read(data, tmp_path, monkeypatch):
    runs = []
    for i, (amp, every) in enumerate((("auto", 50), ("off", 1), ("bf16", 7))):
        monkeypatch.setattr(train_module, "STATS_EVERY", every)
        res = train([data], tmp_path / str(i), NET, _config(steps=60, device="cpu", amp=amp))
        assert res["amp"] == "fp32"
        log = [json.loads(line) for line in (tmp_path / str(i) / "train.jsonl").open()]
        runs.append((safetensors.load(tmp_path / str(i) / "net.safetensors")[0], [r["train"] for r in log]))
    for tensors, stats in runs[1:]:
        assert stats == runs[0][1]
        assert all(np.array_equal(tensors[k], v) for k, v in runs[0][0].items())


def test_a_checkpoint_with_cuda_tensors_loads_without_a_gpu(data, tmp_path, monkeypatch):
    model = AzNet(NET)
    path = tmp_path / "ckpt.pt"
    with monkeypatch.context() as m:
        m.setattr(torch.serialization, "location_tag", lambda storage: "cuda:0")
        torch.save({"model": model.state_dict(), "net": NET.model_dump()}, path)
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            torch.load(path, weights_only=False)
    loaded, _ = load_model(path, torch.device("cpu"))
    assert torch.equal(loaded.policy.weight, model.policy.weight)
    assert train([data], tmp_path / "out", NET, _config(steps=2, device="cpu"), init=path)["steps"] == 2


def test_non_finite_training_writes_no_checkpoint(data, tmp_path, monkeypatch):
    # One batch overflows in the forward pass, as in fp16: the scaler protects the weights, but the
    # batch-norm statistics become NaN.
    monkeypatch.setattr(train_module, "amp_dtype", lambda device, amp: torch.float16)
    real, calls = train_module._batch, []

    def batch(ds, idx, device):
        b = real(ds, idx, device)
        calls.append(1)
        if len(calls) == 5:
            b["planes"] = b["planes"] * 1e8
        return b

    monkeypatch.setattr(train_module, "_batch", batch)
    with pytest.raises(FloatingPointError, match="train.amp"):
        train([data], tmp_path, NET, _config(steps=20, device="cpu"))
    assert not (tmp_path / "ckpt.pt").exists() and not (tmp_path / "net.safetensors").exists()
