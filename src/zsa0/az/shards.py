"""Training shards written by `zs-az-selfplay` (layout: `zsbot_az::shard`), the replay window,
and mirror augmentation.

Augmentation: generated maps are mirror-symmetric in x and in y (`zooscape::engine::mapgen`
mirrors one quadrant), so a mirrored sample is a sample of the same map. Mirroring flips the
crop, swaps the per-direction scalar groups (`layout["dir_groups"]`, each `[U, D, L, R]`), negates
the signed offsets (`x_sign` / `y_sign`) and swaps the policy entries and legal bits. It is not
exact in one respect: engine tie-breaks (zookeeper A* neighbour order, animal order) are not
mirror-symmetric. Transposition is not a map symmetry and is never used.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
from loguru import logger

from zsa0.az import safetensors

SHARD_GLOB = "g*.safetensors.gz"


@dataclass
class Dataset:
    planes: np.ndarray  # float16 [N, P, S, S]
    scalars: np.ndarray  # float16 [N, F]
    policy: np.ndarray  # float32 [N, 5]
    legal: np.ndarray  # uint8 [N]
    policy_weight: np.ndarray  # float32 [N]
    placement: np.ndarray  # uint8 [N]
    aux: np.ndarray  # float32 [N, 4]
    meta: np.ndarray  # int32 [N, 4]: game, tick, animal, source
    game_uid: np.ndarray  # int64 [N]: `game_key` of the shard file (holdout split key)
    layout: dict

    def __len__(self) -> int:
        return int(self.legal.shape[0])

    def subset(self, idx: np.ndarray) -> "Dataset":
        return Dataset(
            planes=self.planes[idx],
            scalars=self.scalars[idx],
            policy=self.policy[idx],
            legal=self.legal[idx],
            policy_weight=self.policy_weight[idx],
            placement=self.placement[idx],
            aux=self.aux[idx],
            meta=self.meta[idx],
            game_uid=self.game_uid[idx],
            layout=self.layout,
        )


def read_shard(path: Path | str) -> tuple[dict[str, np.ndarray], dict]:
    tensors, meta = safetensors.load(path)
    info = json.loads(meta.get("zsaz", "{}"))
    return tensors, info


def game_key(path: Path) -> int:
    """A 63-bit id of a shard's game from its directory and file name (`gen003/g000017...`): the
    same in every generation, whatever else is in the replay window."""
    h = hashlib.blake2b(f"{path.parent.name}/{path.name}".encode(), digest_size=8)
    return int.from_bytes(h.digest(), "little") >> 1


def shard_files(dirs: Iterable[Path | str]) -> list[Path]:
    files: list[Path] = []
    for d in dirs:
        files.extend(sorted(Path(d).glob(SHARD_GLOB)))
    return files


def cap_teacher(ds: Dataset, max_share: float, seed: int = 0) -> Dataset:
    """Subsamples the teacher samples (source != 0) of `ds` uniformly at random (seeded) to at
    most `max_share` of the result; without self-play samples (behaviour cloning) nothing is
    dropped. Samples, not whole games: keeping whole games kept 3 of the 64 smoke teacher
    games, and the held-out teacher game then scored value CE 1.90 (0.58 before training)."""
    teacher = ds.meta[:, 3] != 0
    n_t, n_s = int(teacher.sum()), int((~teacher).sum())
    if n_t == 0 or n_s == 0 or max_share >= 1.0:
        return ds
    quota = 0 if max_share <= 0 else int(max_share / (1.0 - max_share) * n_s)
    if n_t <= quota:
        return ds
    idx = np.flatnonzero(teacher)
    chosen = np.random.default_rng(seed).choice(idx, size=quota, replace=False)
    keep = ~teacher
    keep[chosen] = True
    return ds.subset(np.flatnonzero(keep))


def load_dirs(
    dirs: Iterable[Path | str],
    max_samples: Optional[int] = None,
    teacher_max_share: Optional[float] = None,
    seed: int = 0,
) -> Dataset:
    """Loads every shard of `dirs` (newest directories should come last: with `max_samples`
    the newest samples are kept). `teacher_max_share`: teacher samples are first capped at this
    share of the data (`cap_teacher`).

    A shard that cannot be read (truncated, empty) is skipped with a warning that names it;
    if no shard can be read the error names the first failure. (One corrupt file used to stop
    the campaign's training step with an error that did not say which file it was.)"""
    dirs = list(dirs)
    files = shard_files(dirs)
    if not files:
        raise FileNotFoundError(f"no shards in {dirs}")
    parts: dict[str, list[np.ndarray]] = {}
    uids: list[np.ndarray] = []
    layout = None
    side = None
    bad: list[str] = []
    for f in files:
        try:
            t, info = read_shard(f)
        except Exception as e:  # noqa: BLE001 - any unreadable file is skipped and named
            bad.append(f"{f}: {type(e).__name__}: {e}")
            logger.warning("skipping unreadable shard {}", bad[-1])
            continue
        if layout is None:
            layout, side = info["layout"], info["side"]
        elif info["side"] != side or info["layout"] != layout:
            raise ValueError(f"{f}: feature layout differs from {files[0]}")
        n = t["legal"].shape[0]
        for k, v in t.items():
            parts.setdefault(k, []).append(v)
        uids.append(np.full(n, game_key(f), dtype=np.int64))
    if not uids:
        raise ValueError(f"no readable shard in {dirs} ({len(bad)} failed; first: {bad[0]})")
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    game_uid = np.concatenate(uids)
    ds = Dataset(**cat, game_uid=game_uid, layout=layout)  # type: ignore[arg-type]
    if teacher_max_share is not None:
        ds = cap_teacher(ds, teacher_max_share, seed)
    if max_samples is not None and len(ds) > max_samples:
        ds = ds.subset(np.arange(len(ds) - max_samples, len(ds)))
    return ds


def _unit_hash(game: int, seed: int) -> float:
    h = hashlib.blake2b(f"{seed}:{game}".encode(), digest_size=8)
    return int.from_bytes(h.digest(), "little") / 2**64


def split_by_game(
    ds: Dataset, holdout_fraction: float, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Train / held-out sample indices; whole games go to one side, separately for each data
    source (self-play, teacher) so both are measured. A game is held out by a hash of its own id,
    so it stays held out in every generation: with a fresh draw per generation, over half of the
    held-out games of generation 3 had been trained on before (each net starts from the last one)."""
    hold_games: list[int] = []
    sources = ds.meta[:, 3]
    for src in np.unique(sources):
        games = np.unique(ds.game_uid[sources == src])
        if holdout_fraction <= 0 or len(games) < 2:
            continue
        u = np.array([_unit_hash(int(g), seed) for g in games])
        chosen = u < holdout_fraction
        # At least one game on each side.
        chosen[np.argmin(u)] = True
        chosen[np.argmax(u)] = False
        hold_games += games[chosen].tolist()
    hold = np.isin(ds.game_uid, hold_games)
    return np.flatnonzero(~hold), np.flatnonzero(hold)


class Mirror:
    """Batched x/y mirroring of (planes, scalars, policy, legal).

    The encoder is mirror-equivariant (`tests/review_ml_mirror.rs`), but the game is not quite:
    0.55-0.68% of zookeeper steps differ from the mirror image (A* tie-breaks). Ablation on the
    smoke data (tiny net, 1,500 steps, 2 seeds, held-out games): mirroring *improves* the
    self-play samples' held-out policy CE (0.127 -> 0.107, 0.151 -> 0.129) and value CE
    (1.797 -> 1.762, 1.132 -> 1.123), so the asymmetric dynamics do not show; it *hurts*
    imitation of the greedy teacher (policy CE 0.051 -> 0.096, 0.027 -> 0.089), whose
    tie-breaks follow a fixed direction order, which matters little for play."""

    def __init__(self, layout: dict, n_scalars: int):
        groups = np.asarray(layout["dir_groups"], dtype=np.int64).reshape(-1, 4)
        self.x_perm = np.arange(n_scalars)
        self.y_perm = np.arange(n_scalars)
        self.x_perm[groups[:, 2]], self.x_perm[groups[:, 3]] = (
            groups[:, 3],
            groups[:, 2],
        )
        self.y_perm[groups[:, 0]], self.y_perm[groups[:, 1]] = (
            groups[:, 1],
            groups[:, 0],
        )
        self.x_sign = np.ones(n_scalars, dtype=np.float32)
        self.y_sign = np.ones(n_scalars, dtype=np.float32)
        self.x_sign[np.asarray(layout["x_sign"], dtype=np.int64)] = -1.0
        self.y_sign[np.asarray(layout["y_sign"], dtype=np.int64)] = -1.0
        self._t: dict[torch.device, tuple[torch.Tensor, ...]] = {}

    def _tensors(self, device: torch.device) -> tuple[torch.Tensor, ...]:
        if device not in self._t:
            self._t[device] = tuple(
                torch.as_tensor(a, device=device)
                for a in (self.x_perm, self.y_perm, self.x_sign, self.y_sign)
            )
        return self._t[device]

    @staticmethod
    def _swap_bits(legal: torch.Tensor, a: int, b: int) -> torch.Tensor:
        ba = (legal >> a) & 1
        bb = (legal >> b) & 1
        cleared = legal & ~((1 << a) | (1 << b))
        return cleared | (ba << b) | (bb << a)

    def apply(
        self,
        planes: torch.Tensor,
        scalars: torch.Tensor,
        policy: torch.Tensor,
        legal: torch.Tensor,
        flip_x: torch.Tensor,
        flip_y: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`flip_x` / `flip_y`: bool [B]. `legal` must be an integer tensor."""
        x_perm, y_perm, x_sign, y_sign = self._tensors(planes.device)
        planes, scalars, policy, legal = (
            planes.clone(),
            scalars.clone(),
            policy.clone(),
            legal.clone(),
        )
        if flip_x.any():
            i = flip_x.nonzero(as_tuple=True)[0]
            planes[i] = planes[i].flip(-1)
            scalars[i] = scalars[i][:, x_perm] * x_sign
            policy[i] = policy[i][:, [0, 1, 3, 2, 4]]
            legal[i] = self._swap_bits(legal[i], 2, 3)
        if flip_y.any():
            i = flip_y.nonzero(as_tuple=True)[0]
            planes[i] = planes[i].flip(-2)
            scalars[i] = scalars[i][:, y_perm] * y_sign
            policy[i] = policy[i][:, [1, 0, 2, 3, 4]]
            legal[i] = self._swap_bits(legal[i], 0, 1)
        return planes, scalars, policy, legal


def legal_mask_tensor(legal: torch.Tensor, n_actions: int = 5) -> torch.Tensor:
    """Bit masks [B] -> bool [B, n_actions]."""
    bits = torch.arange(n_actions, device=legal.device)
    return ((legal.long()[:, None] >> bits) & 1).bool()
