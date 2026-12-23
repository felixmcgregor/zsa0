import json
import subprocess

from pathlib import Path

import numpy as np
import torch

from zsa0.az import safetensors
from zsa0.az.config import N_SCALARS
from zsa0.az.shards import (
    Dataset,
    Mirror,
    cap_teacher,
    legal_mask_tensor,
    load_dirs,
    game_key,
    split_by_game,
)


def test_safetensors_round_trip(tmp_path):
    tensors = {
        "a": np.arange(12, dtype=np.float32).reshape(3, 4),
        "b": np.array([1, 2, 3], dtype=np.uint8),
        "c": np.array([[-1, 5]], dtype=np.int32),
        "d": np.array([0.5, -2.0], dtype=np.float16),
    }
    for name in ("x.safetensors", "x.safetensors.gz"):
        safetensors.save(tmp_path / name, tensors, {"k": "v"})
        back, meta = safetensors.load(tmp_path / name)
        assert meta == {"k": "v"}
        for k, v in tensors.items():
            assert back[k].dtype == v.dtype and np.array_equal(back[k], v)


def synthetic_layout() -> dict:
    return {
        "dir_groups": [[0, 1, 2, 3], [10, 11, 12, 13]],
        "x_sign": [20],
        "y_sign": [21],
    }


def test_mirror_is_an_involution_and_swaps_directions():
    m = Mirror(synthetic_layout(), N_SCALARS)
    planes = torch.rand(4, 3, 5, 5)
    scalars = torch.rand(4, N_SCALARS)
    policy = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.0]] * 4)
    legal = torch.tensor([0b00101, 0b01001, 0b10110, 0b01111])
    fx = torch.tensor([True, False, True, False])
    fy = torch.tensor([False, True, True, False])
    p2, s2, pol2, l2 = m.apply(planes, scalars, policy, legal, fx, fy)
    assert torch.equal(p2[0], planes[0].flip(-1)) and torch.equal(
        p2[1], planes[1].flip(-2)
    )
    assert torch.equal(p2[3], planes[3])
    assert torch.allclose(pol2[0], torch.tensor([0.1, 0.2, 0.4, 0.3, 0.0]))
    assert torch.allclose(pol2[1], torch.tensor([0.2, 0.1, 0.3, 0.4, 0.0]))
    assert torch.allclose(pol2[2], torch.tensor([0.2, 0.1, 0.4, 0.3, 0.0]))
    assert l2.tolist() == [0b01001, 0b01010, 0b11001, 0b01111]
    assert (
        s2[0, 2] == scalars[0, 3]
        and s2[0, 12] == scalars[0, 13]
        and s2[0, 20] == -scalars[0, 20]
    )
    assert s2[1, 0] == scalars[1, 1] and s2[1, 21] == -scalars[1, 21]
    back = m.apply(p2, s2, pol2, l2, fx, fy)
    for x, y in zip(back, (planes, scalars, policy, legal)):
        assert torch.allclose(x.float(), y.float())
    assert legal_mask_tensor(torch.tensor([0b10001])).tolist() == [
        [True, False, False, False, True]
    ]


def test_rust_shard_round_trip(selfplay_bin, tmp_path):
    """`zs-az-selfplay` (teacher mode) -> shards -> `load_dirs`: shapes, targets and layout."""
    out = tmp_path / "teacher"
    subprocess.run(
        [str(selfplay_bin), "--out", str(out), "--teacher", "builtin:greedy", "--games", "2", "--threads", "1",
         "--max-ticks", "80", "--record-prob", "1.0", "--radius", "4"],
        check=True, capture_output=True,
    )  # fmt: skip
    ds = load_dirs([out])
    games = [json.loads(line) for line in (out / "games.jsonl").open()]
    assert len(games) == 2 and len(ds) == sum(g["samples"] for g in games)
    assert ds.planes.shape[1:] == (15, 9, 9) and ds.scalars.shape[1] == N_SCALARS
    assert set(np.unique(ds.placement)) <= {0, 1, 2, 3}
    w = ds.policy_weight > 0
    assert w.mean() > 0.9
    # Teacher targets are one-hot on a legal action.
    assert np.allclose(ds.policy[w].sum(1), 1.0) and np.allclose(
        ds.policy[w].max(1), 1.0
    )
    act = ds.policy[w].argmax(1)
    assert np.all((ds.legal[w] >> act) & 1)
    assert np.all(ds.meta[:, 3] == 1)  # source = teacher
    assert ds.layout["dir_groups"] and ds.layout["x_sign"]
    tr, ho = split_by_game(ds, 0.5, seed=0)
    assert len(tr) and len(ho) and not set(ds.game_uid[tr]) & set(ds.game_uid[ho])
    # Mirrors keep the target on a legal action.
    m = Mirror(ds.layout, N_SCALARS)
    t = lambda a: torch.from_numpy(np.asarray(a))  # noqa: E731
    flips = torch.ones(len(ds), dtype=torch.bool)
    _, _, pol, legal = m.apply(
        t(ds.planes.astype(np.float32)),
        t(ds.scalars.astype(np.float32)),
        t(ds.policy),
        t(ds.legal.astype(np.int64)),
        flips,
        flips,
    )
    a2 = pol.numpy()[w].argmax(1)
    assert np.all((legal.numpy()[w] >> a2) & 1)


def synthetic_dataset(n_teacher: int, n_selfplay: int) -> Dataset:
    n = n_teacher + n_selfplay
    meta = np.zeros((n, 4), dtype=np.int32)
    meta[:n_teacher, 3] = 1
    game_uid = np.concatenate([np.arange(n_teacher) // 50, 1000 + np.arange(n_selfplay) // 50])
    return Dataset(
        planes=np.zeros((n, 1, 3, 3), np.float16),
        scalars=np.zeros((n, 2), np.float16),
        policy=np.full((n, 5), 0.2, np.float32),
        legal=np.full(n, 0x1F, np.uint8),
        policy_weight=np.ones(n, np.float32),
        placement=np.zeros(n, np.uint8),
        aux=np.zeros((n, 4), np.float32),
        meta=meta,
        game_uid=game_uid.astype(np.int64),
        layout={},
    )


def test_cap_teacher_keeps_the_share_spread_over_all_games():
    ds = synthetic_dataset(10_000, 3_000)
    capped = cap_teacher(ds, 0.25, seed=3)
    teacher = capped.meta[:, 3] != 0
    assert int((~teacher).sum()) == 3_000  # self-play untouched
    assert int(teacher.sum()) == 1_000  # 0.25 / 0.75 * 3000
    # Uniform over samples: (nearly) every one of the 200 teacher games keeps some samples.
    assert len(np.unique(capped.game_uid[teacher])) > 190
    again = cap_teacher(ds, 0.25, seed=3)
    assert np.array_equal(capped.game_uid, again.game_uid)
    # Behaviour cloning (no self-play) and a share the data already meets: unchanged.
    assert len(cap_teacher(synthetic_dataset(500, 0), 0.25)) == 500
    assert len(cap_teacher(synthetic_dataset(500, 3_000), 0.25)) == 3_500
    assert int((cap_teacher(ds, 0.0).meta[:, 3] != 0).sum()) == 0


def test_held_out_games_stay_held_out_when_the_window_changes():
    """A net starts from the last generation's weights, so a game must never change sides."""
    keys = {g: [game_key(Path(f"data/gen{g:03d}/g{i:06d}.safetensors")) for i in range(60)] for g in (1, 2, 3)}
    assert len({k for v in keys.values() for k in v}) == 180

    def held(gens: tuple[int, ...]) -> tuple[set[int], set[int]]:
        ds = synthetic_dataset(0, 50 * 60 * len(gens))
        ds.game_uid = np.repeat([k for g in gens for k in keys[g]], 50)
        tr, ho = split_by_game(ds, 0.1, seed=1)
        return set(ds.game_uid[tr].tolist()), set(ds.game_uid[ho].tolist())

    tr12, ho12 = held((1, 2))
    tr23, ho23 = held((2, 3))
    assert ho12 and ho23 and not (ho12 & tr23) and not (ho23 & tr12)
    assert 4 <= len(ho12) <= 24  # about 10% of 120
