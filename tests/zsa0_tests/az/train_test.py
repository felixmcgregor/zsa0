import json

import numpy as np

from zsa0.az import safetensors
from zsa0.az.config import N_SCALARS, NetConfig, TrainConfig
from zsa0.az.train import train


def write_fake_shard(path, n, side, seed):
    rng = np.random.default_rng(seed)
    planes = (rng.random((n, 15, side, side)) < 0.1).astype(np.float16)
    scalars = rng.random((n, N_SCALARS)).astype(np.float16)
    act = rng.integers(0, 4, n)
    # A learnable rule: the target action is the one whose "legal" scalar is largest.
    scalars[:, [29, 37, 45, 53]] = 0
    scalars[np.arange(n), 29 + 8 * act] = 1
    policy = np.zeros((n, 5), np.float32)
    policy[np.arange(n), act] = 1
    layout = {"dir_groups": [[29, 37, 45, 53]], "x_sign": [72], "y_sign": [73]}
    tensors = {
        "planes": planes,
        "scalars": scalars,
        "policy": policy,
        "legal": np.full(n, 0b01111, np.uint8),
        "policy_weight": np.ones(n, np.float32),
        "placement": rng.integers(0, 4, n).astype(np.uint8),
        "aux": rng.random((n, 4)).astype(np.float32),
        "meta": np.stack(
            [np.full(n, seed), np.arange(n), np.zeros(n), np.zeros(n)], 1
        ).astype(np.int32),
    }
    info = {"format": "zsaz-shard-2", "side": side, "layout": layout}
    safetensors.save(path, tensors, {"zsaz": json.dumps(info)})


def test_training_learns_a_simple_rule_and_exports(tmp_path):
    data = tmp_path / "data"
    for g in range(4):
        write_fake_shard(data / f"g{g:06d}.safetensors.gz", 256, 5, g)
    net = NetConfig(radius=2, channels=16, blocks=1, embed=16, hidden=32)
    cfg = TrainConfig(
        steps=150,
        batch_size=128,
        lr=3e-3,
        warmup_steps=10,
        eval_every=150,
        holdout_fraction=0.25,
        threads=2,
    )
    res = train([data], tmp_path / "out", net, cfg)
    assert (tmp_path / "out" / "net.safetensors").exists() and (
        tmp_path / "out" / "ckpt.pt"
    ).exists()
    assert res["holdout"]["policy_top1"] > 0.9, res["holdout"]
