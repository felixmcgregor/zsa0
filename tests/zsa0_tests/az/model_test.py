import json
import subprocess

import numpy as np
import torch

from zsa0.az import safetensors
from zsa0.az.config import FEATURE_VERSION, N_PLANES, N_SCALARS, NET_PRESETS
from zsa0.az.export import export_model, load_exported, randomize_bn
from zsa0.az.model import AzNet, count_params, expected_utility


def test_output_shapes_for_every_preset():
    for name, cfg in NET_PRESETS.items():
        m = AzNet(cfg).eval()
        planes = torch.rand(3, cfg.planes, cfg.side, cfg.side)
        scalars = torch.rand(3, cfg.scalars)
        p, v, a = m(planes, scalars)
        assert p.shape == (3, 5) and v.shape == (3, 4) and a.shape == (3, 4), name
        u = expected_utility(v)
        assert torch.all(u.abs() <= 1.0)
        assert count_params(m) > 0


def test_bn_folding_preserves_outputs(tmp_path):
    cfg = NET_PRESETS["small"]
    torch.manual_seed(0)
    m = AzNet(cfg)
    randomize_bn(m, 3)
    m.eval()
    path = export_model(m, tmp_path / "net.safetensors")
    folded = load_exported(path).eval()
    planes = (torch.rand(8, cfg.planes, cfg.side, cfg.side) < 0.2).float()
    scalars = torch.rand(8, cfg.scalars) * 2 - 1
    with torch.no_grad():
        for x, y in zip(m(planes, scalars), folded(planes, scalars)):
            assert torch.allclose(x, y, atol=1e-5), (x - y).abs().max()
    _, meta = safetensors.load(path)
    assert json.loads(meta["config"])["channels"] == cfg.channels


def test_feature_constants_match_rust(tool):
    layout = json.loads(
        subprocess.run(
            [str(tool), "layout"], capture_output=True, text=True, check=True
        ).stdout
    )
    assert layout["feature_version"] == FEATURE_VERSION
    assert len(layout["planes"]) == N_PLANES
    assert len(layout["scalars"]) == N_SCALARS
    groups = np.asarray(layout["dir_groups"])
    assert groups.shape[1] == 4 and len(np.unique(groups)) == groups.size
