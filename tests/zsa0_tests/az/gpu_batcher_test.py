"""The PyTorch side of batched evaluation (`zsa0.az.gpu`) without the zsaz extension: model
loading with batch norm fused, the batcher's forward pass, summaries and hints."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from zsa0.az.config import NET_PRESETS
from zsa0.az.export import export_model, randomize_bn
from zsa0.az.gpu import OUT_WIDTH, Batcher, amp_dtype, hint, load_model, nvidia_smi_id, selfplay_summary
from zsa0.az.model import AzNet


def _inputs(cfg, n: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    planes = (torch.rand(n, cfg.planes, cfg.side, cfg.side, generator=g) < 0.15).float()
    planes[:, 6:10] = torch.rand(n, 4, cfg.side, cfg.side, generator=g)
    scalars = torch.rand(n, cfg.scalars, generator=g) * 2 - 1
    return planes, scalars


@pytest.mark.parametrize("name", ["tiny", "small"])
def test_fused_model_matches_the_unfused_one(tmp_path: Path, name: str):
    torch.manual_seed(3)
    m = AzNet(NET_PRESETS[name])
    randomize_bn(m, 5)
    m.eval()
    planes, scalars = _inputs(m.cfg, 64)
    with torch.no_grad():
        want = torch.cat(m(planes, scalars), dim=1).numpy()
    # From the export (BN folded) and from a training checkpoint (BN unfolded).
    export_model(m, tmp_path / "net.safetensors")
    torch.save({"model": m.state_dict(), "net": m.cfg.model_dump()}, tmp_path / "ckpt.pt")
    for path in (tmp_path / "net.safetensors", tmp_path / "ckpt.pt"):
        fused, cfg = load_model(path, torch.device("cpu"))
        assert cfg == m.cfg
        assert not any(isinstance(x, torch.nn.BatchNorm2d) for x in fused.modules())
        with torch.no_grad():
            got = torch.cat(fused(planes, scalars), dim=1).numpy()
        assert np.abs(got - want).max() < 1e-5, path.name


def test_batcher_forward_numpy_chunks_and_layout(tmp_path: Path):
    torch.manual_seed(1)
    m = AzNet(NET_PRESETS["tiny"])
    randomize_bn(m, 2)
    export_model(m.eval(), tmp_path / "net.safetensors")
    b = Batcher(tmp_path / "net.safetensors", device="cpu", max_batch=16, threads=2)
    assert b.amp is None and b.plane_len == 15 * 11 * 11
    planes, scalars = _inputs(m.cfg, 40, seed=2)
    out = b.forward_numpy(planes.numpy(), scalars.numpy())  # three chunks: 16, 16, 8
    assert out.shape == (40, OUT_WIDTH) and out.dtype == np.float32
    with torch.no_grad():
        p, v, a = m(planes, scalars)
    assert np.abs(out[:, :5] - p.numpy()).max() < 1e-5
    assert np.abs(out[:, 5:9] - v.numpy()).max() < 1e-5
    assert np.abs(out[:, 9:] - a.numpy()).max() < 1e-5


def test_non_finite_outputs_are_redone_in_fp32_or_stop_the_batcher(tmp_path: Path, monkeypatch):
    m = AzNet(NET_PRESETS["tiny"]).eval()
    export_model(m, tmp_path / "net.safetensors")
    b = Batcher(tmp_path / "net.safetensors", device="cpu", max_batch=16)
    x = [t.numpy() for t in _inputs(m.cfg, 4)]
    want = b.forward_numpy(*x)
    # An overflow in half precision: the batch is redone in fp32.
    real, b.amp = b._launch, torch.float16

    def overflow(slot, n, amp):
        real(slot, n, None)
        if amp is not None:
            slot.h_out[:n] = float("inf")

    monkeypatch.setattr(b, "_launch", overflow)
    assert np.array_equal(b.forward_numpy(*x), want) and b.nonfinite == 1
    monkeypatch.setattr(b, "_launch", real)
    # A broken net: an error in every mode, not a generation of garbage games.
    b.model.value.weight.data.fill_(float("nan"))
    for amp in (None, torch.bfloat16):
        b.amp = amp
        with pytest.raises(FloatingPointError, match="net.safetensors"):
            b.forward_numpy(*x)


def test_nvidia_smi_gets_the_gpu_that_cuda_uses(monkeypatch):
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    props = SimpleNamespace()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props)
    listing = "GPU 0: A (UUID: GPU-1)\n"
    monkeypatch.setattr("zsa0.az.gpu.subprocess.run", lambda *a, **k: SimpleNamespace(stdout=listing))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert nvidia_smi_id(0) == "0"
    listing += "GPU 1: B (UUID: GPU-2)\n"
    assert nvidia_smi_id(0) is None  # CUDA's order is not nvidia-smi's: no numbers rather than another GPU's
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert nvidia_smi_id(0) is None
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    assert nvidia_smi_id(0) == "1"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-2")
    assert nvidia_smi_id(0) == "GPU-2"
    for uuid in ("abc-def", "GPU-abc-def"):  # newer PyTorch
        props.uuid = uuid
        assert nvidia_smi_id(0) == "GPU-abc-def"


def test_amp_dtype_rules():
    cpu = torch.device("cpu")
    assert amp_dtype(cpu, "auto") is None and amp_dtype(cpu, "bf16") is None
    cuda = torch.device("cuda")
    assert amp_dtype(cuda, "off") is None
    assert amp_dtype(cuda, "fp16") == torch.float16 and amp_dtype(cuda, "bf16") == torch.bfloat16
    with pytest.raises(ValueError):
        amp_dtype(cuda, "int8")


def test_selfplay_summary_has_the_generator_keys():
    games = [
        {"ticks": 2000, "samples": 900, "policy_samples": 700, "searches": 1999, "sims": 30000, "mean_depth": 9.0},
        {"ticks": 1000, "samples": 400, "policy_samples": 300, "searches": 999, "sims": 15000, "mean_depth": 11.0},
    ]
    s = selfplay_summary(games, 60.0)
    # The keys `zs-az-selfplay` prints (campaign.py reads them).
    assert set(s) == {"games", "samples", "policy_samples", "ticks", "seconds", "ticks_per_s", "games_per_hour", "sims_per_search", "mean_depth"}
    assert s["games"] == 2 and s["ticks"] == 3000 and s["games_per_hour"] == 120.0
    assert s["sims_per_search"] == 45000 / 2998 and s["mean_depth"] == 10.0


def test_hint_names_the_bottleneck():
    assert "saturated" in hint({"batches": 10, "busy_share": 0.95, "mean_batch_rows": 900})
    assert "CPU-bound" in hint({"batches": 10, "busy_share": 0.2, "mean_batch_rows": 8})
    assert hint({"batches": 0}) == "no batches served"
