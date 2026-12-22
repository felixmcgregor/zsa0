"""Shared helpers for the az-review-ml tests: the smoke campaign written by the builder
(`runs/az/smoke`, generated output; tests that need it skip when it is absent)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from zsa0.az.config import RUNS_DIR, NetConfig
from zsa0.az.model import AzNet
from zsa0.az.shards import read_shard, shard_files

SMOKE = RUNS_DIR / "smoke"


def need_smoke() -> Path:
    if not (SMOKE / "state.json").exists():
        pytest.skip(f"{SMOKE} not present")
    return SMOKE


def load_ckpt(path: Path) -> AzNet:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = AzNet(NetConfig(**state["net"]))
    model.load_state_dict(state["model"])
    return model.eval()


def shards(d: Path) -> list[tuple[dict, dict]]:
    return [read_shard(f) for f in shard_files([d])]


def masked_softmax(logits: torch.Tensor, legal: np.ndarray) -> np.ndarray:
    bits = torch.arange(logits.shape[1])
    mask = (torch.from_numpy(legal.astype(np.int64))[:, None] >> bits) & 1
    return logits.masked_fill(mask == 0, -1e9).softmax(-1).numpy()
