"""Export a trained `AzNet` for the Rust side (batch norm folded, safetensors) and write
PyTorch reference outputs for the Rust parity check (`zs-az-tool parity`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import torch

from zsa0.az import safetensors
from zsa0.az.config import NetConfig
from zsa0.az.model import AzNet


def _fold(
    conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d
) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().double()
    scale = bn.weight.detach().double() / torch.sqrt(
        bn.running_var.detach().double() + bn.eps
    )
    bias = bn.bias.detach().double() - bn.running_mean.detach().double() * scale
    if conv.bias is not None:
        bias = bias + conv.bias.detach().double() * scale
    w = w * scale[:, None, None, None]
    return w.float().numpy(), bias.float().numpy()


def folded_tensors(model: AzNet) -> dict[str, np.ndarray]:
    """The weights the Rust net loads (names and PyTorch layouts, see `zsbot_az::net`)."""
    t: dict[str, np.ndarray] = {}
    t["stem.weight"], t["stem.bias"] = _fold(model.stem, model.stem_bn)
    for i, b in enumerate(model.blocks):
        t[f"blocks.{i}.conv1.weight"], t[f"blocks.{i}.conv1.bias"] = _fold(
            b.conv1, b.bn1
        )
        t[f"blocks.{i}.conv2.weight"], t[f"blocks.{i}.conv2.bias"] = _fold(
            b.conv2, b.bn2
        )
    for name in ("inject", "embed", "fc", "policy", "value", "aux"):
        layer = getattr(model, name)
        t[f"{name}.weight"] = layer.weight.detach().float().numpy()
        t[f"{name}.bias"] = layer.bias.detach().float().numpy()
    return t


def export_model(
    model: AzNet, path: Path | str, meta: Optional[Mapping[str, object]] = None
) -> Path:
    path = Path(path)
    metadata = {"config": model.cfg.model_dump_json()}
    for k, v in (meta or {}).items():
        metadata[str(k)] = v if isinstance(v, str) else json.dumps(v)
    safetensors.save(path, folded_tensors(model.cpu().eval()), metadata)
    return path


def load_exported(path: Path | str) -> AzNet:
    """An `AzNet` from an exported file (batch norm set to identity, conv biases folded in
    through the BN shift). Used by tests and for reading back nets trained elsewhere."""
    tensors, meta = safetensors.load(path)
    cfg = NetConfig.model_validate_json(meta["config"])
    model = AzNet(cfg).eval()
    with torch.no_grad():

        def put_conv(
            conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d, prefix: str
        ) -> None:
            conv.weight.copy_(torch.from_numpy(np.array(tensors[f"{prefix}.weight"])))
            bn.running_mean.zero_()
            bn.running_var.fill_(1.0 - bn.eps)
            bn.weight.fill_(1.0)
            bn.bias.copy_(torch.from_numpy(np.array(tensors[f"{prefix}.bias"])))

        put_conv(model.stem, model.stem_bn, "stem")
        for i, b in enumerate(model.blocks):
            put_conv(b.conv1, b.bn1, f"blocks.{i}.conv1")
            put_conv(b.conv2, b.bn2, f"blocks.{i}.conv2")
        for name in ("inject", "embed", "fc", "policy", "value", "aux"):
            layer = getattr(model, name)
            layer.weight.copy_(torch.from_numpy(np.array(tensors[f"{name}.weight"])))
            layer.bias.copy_(torch.from_numpy(np.array(tensors[f"{name}.bias"])))
    return model


def randomize_bn(model: AzNet, seed: int = 0) -> None:
    """Non-trivial batch-norm statistics, so a parity check also tests the folding."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.copy_(torch.randn(m.num_features, generator=g) * 0.2)
                m.running_var.copy_(
                    torch.rand(m.num_features, generator=g) * 1.5 + 0.25
                )
                m.weight.copy_(torch.rand(m.num_features, generator=g) + 0.5)
                m.bias.copy_(torch.randn(m.num_features, generator=g) * 0.1)


def parity_vectors(
    model: AzNet, n: int, path: Path | str, seed: int = 0, inputs: Optional[dict] = None
) -> Path:
    """Random (or given) inputs and the PyTorch outputs of the unfolded model in eval mode."""
    cfg = model.cfg
    g = torch.Generator().manual_seed(seed)
    if inputs is None:
        # Feature-like inputs: sparse binary planes plus a few dense ones, scalars in [-1, 1].
        planes = (
            torch.rand(n, cfg.planes, cfg.side, cfg.side, generator=g) < 0.15
        ).float()
        planes[:, 6:10] = torch.rand(n, 4, cfg.side, cfg.side, generator=g)
        scalars = torch.rand(n, cfg.scalars, generator=g) * 2 - 1
    else:
        planes = torch.as_tensor(inputs["planes"]).float()
        scalars = torch.as_tensor(inputs["scalars"]).float()
    model = model.eval()
    with torch.no_grad():
        pol, val, aux = model(planes, scalars)
    safetensors.save(
        path,
        {
            "planes": planes.numpy(),
            "scalars": scalars.numpy(),
            "policy": pol.numpy(),
            "value": val.numpy(),
            "aux": aux.numpy(),
        },
        {"config": cfg.model_dump_json()},
    )
    return Path(path)
