"""az-review-ml (learning-correctness lens): the training data the smoke campaign actually
wrote (`runs/az/smoke`, skipped when absent).

* `test_selfplay_policy_targets_are_visit_distributions`: every self-play policy target is a
  visit distribution of the configured search size (fast: `fast_sims` visits; full: at most
  `sims`, since az-fix prunes the visits the root noise bought) on legal actions only, and the
  stored legal mask (true root) equals the legality the inputs (tracker root) show.
* `test_value_targets_are_the_recorded_animals_final_place`: placement target = the game's final
  place of the animal in `meta`, places follow the final scores, one sample per (tick, animal).
* `test_generator_config_round_trips`: the JSON the campaign hands to `zs-az-selfplay` is the
  config the generator used (serde `default` would silently drop a misspelt field).
* `test_selfplay_targets_are_mostly_search_not_noise` (expected to fail, see the report): the
  generating net's prior vs the stored visit targets: how much target mass sits on actions the
  net itself gives < 5 %. `test_policy_entropy_across_generations` (measurement): how the
  policies of the successive smoke nets flatten towards those targets.
* `test_replay_window_is_mostly_selfplay_policy_targets` (failed when written): share of the
  policy-loss weight that comes from greedy one-hot teacher targets in the smoke generations.
  az-fix: the campaign caps the teacher data per generation (`Campaign.train_config`,
  `shards.cap_teacher`), and the test reads the window through that path.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from zsa0.az.campaign import Campaign
from zsa0.az.config import CampaignConfig
from zsa0.az.shards import load_dirs

from ._smoke import load_ckpt, masked_softmax, need_smoke, shards

DIR_LEGAL = [29 + 8 * a for a in range(4)]  # features.rs: DIRF + a * N_DIRF + DIR_LEGAL
ME_HELD = [12, 13, 14]
ME_SCORE = 6


def test_selfplay_policy_targets_are_visit_distributions():
    smoke = need_smoke()
    checked = 0
    for gen in ("gen001", "gen002"):
        d = smoke / "data" / gen
        for t, info in shards(d):
            cfg = info["config"]
            pol, w, legal = t["policy"], t["policy_weight"], t["legal"].astype(np.int64)
            sc = t["scalars"].astype(np.float32)
            full = w > 0
            for mask, sims in ((full, cfg["sims"]), (~full, cfg["fast_sims"])):
                p = pol[mask]
                assert np.allclose(p.sum(1), 1.0, atol=1e-5)
                if mask is full:
                    # Pruned (az-fix): a distribution of T <= sims visits for some T.
                    t = np.arange(1, sims + 1)[None, :, None]
                    v = p[:, None, :] * t
                    ok = (np.abs(v - np.round(v)) < 1e-3).all(-1).any(-1)
                    assert ok.all(), f"{gen}: not distributions of <= {sims} visits"
                    continue
                v = p * sims
                assert np.abs(v - np.round(v)).max() < 1e-3, (
                    f"{gen}: not {sims}-visit distributions"
                )
            bits = (legal[:, None] >> np.arange(5)) & 1
            assert (pol * (1 - bits)).max() == 0.0, "target mass on an illegal action"
            # Legal moves of the true root == the 'legal' inputs of the tracker root.
            assert np.array_equal(
                bits[:, :4], (sc[:, DIR_LEGAL] == 1.0).astype(np.int64)
            )
            held = (sc[:, ME_HELD] == 1.0).any(1)
            assert np.array_equal(bits[:, 4].astype(bool), held), (
                "UseItem legality vs held-item inputs"
            )
            assert set(np.unique(w)) <= {0.0, 1.0}
            checked += len(w)
    assert checked > 30_000


def test_value_targets_are_the_recorded_animals_final_place():
    smoke = need_smoke()
    for d in [
        smoke / "data" / "gen001",
        smoke / "data" / "gen002",
        smoke / "data" / "teacher",
    ]:
        for t, info in shards(d):
            g = info["game"]
            places, scores = np.array(g["places"]), np.array(g["scores"])
            meta = t["meta"]
            assert np.all(meta[:, 0] == g["index"])
            assert np.array_equal(t["placement"], np.minimum(places[meta[:, 2]], 3))
            order = np.argsort(places)
            assert np.all(np.diff(scores[order]) <= 0), (
                f"places {places} do not follow scores {scores}"
            )
            keys = meta[:, 1].astype(np.int64) * 8 + meta[:, 2]
            assert len(np.unique(keys)) == len(keys), (
                "two samples for one (tick, animal)"
            )
            assert np.all(meta[:, 1] >= 1) and np.all(meta[:, 1] < g["ticks"])


def test_generator_config_round_trips():
    smoke = need_smoke()
    for sub in ("teacher", "gen001", "gen002", "gen003"):
        d = smoke / "data" / sub
        if not (d / "generator.json").exists():
            continue
        given = json.loads((d / "generator.json").read_text())
        _, info = shards(d)[0]
        used = info["config"]
        for k, v in given.items():
            assert k in used, f"{sub}: generator ignored '{k}'"
            if isinstance(v, float):
                assert used[k] == pytest.approx(v), k
            else:
                assert used[k] == v, k


def test_policy_entropy_across_generations():
    """Measurement (supports the noise finding): the smoke nets' policies on the same inputs
    (gen002 self-play positions with >= 2 legal actions), and the stored full-search targets."""
    smoke = need_smoke()
    data = shards(smoke / "data" / "gen002")[:6]
    cat = {k: np.concatenate([t[k] for t, _ in data]) for k in data[0][0]}
    many = np.array([bin(int(x) & 0x1F).count("1") >= 2 for x in cat["legal"]])
    planes = torch.from_numpy(cat["planes"][many].astype(np.float32))
    scal = torch.from_numpy(cat["scalars"][many].astype(np.float32))
    legal = cat["legal"][many]

    def entropy(p: np.ndarray) -> float:
        return float(-(p * np.log(np.clip(p, 1e-12, 1.0))).sum(1).mean())

    out = {}
    for g in ("gen000", "gen001", "gen002"):
        with torch.no_grad():
            logits, _, _ = load_ckpt(smoke / g / "ckpt.pt")(planes, scal)
        p = masked_softmax(logits, legal)
        out[g] = (entropy(p), float(p.max(1).mean()))
    full = cat["policy_weight"][many] > 0
    tgt = cat["policy"][many][full]
    out["targets"] = (entropy(tgt), float(tgt.max(1).mean()))
    for k, (h, m) in out.items():
        print(f"{k}: mean entropy {h:.3f} nats, mean max probability {m:.3f}")
    assert len(legal) > 5000


def test_selfplay_targets_are_mostly_search_not_noise():
    """gen001 data was searched with gen000 (32 sims, Dirichlet alpha 0.5, frac 0.25)."""
    smoke = need_smoke()
    model = load_ckpt(smoke / "gen000" / "ckpt.pt")
    tv, low, agree, n = 0.0, 0.0, 0, 0
    for t, _ in shards(smoke / "data" / "gen001"):
        full = t["policy_weight"] > 0
        legal = t["legal"][full]
        many = np.array([bin(int(x) & 0x1F).count("1") >= 2 for x in legal])
        if not many.any():
            continue
        planes = torch.from_numpy(t["planes"][full][many].astype(np.float32))
        scal = torch.from_numpy(t["scalars"][full][many].astype(np.float32))
        with torch.no_grad():
            logits, _, _ = model(planes, scal)
        prior = masked_softmax(logits, legal[many])
        target = t["policy"][full][many]
        tv += 0.5 * np.abs(prior - target).sum(1).sum()
        low += (target * (prior < 0.05)).sum()
        agree += int((prior.argmax(1) == target.argmax(1)).sum())
        n += len(target)
    print(
        f"gen001 full-search targets with >= 2 legal actions: {n}; mean TV(gen000 prior, target) {tv / n:.3f}; "
        f"argmax agreement {agree / n:.3f}; target mass on actions with prior < 0.05: {low / n:.4f}"
    )
    assert n > 5000
    assert low / n <= 0.02, (
        f"{low / n:.3f} of the policy-target mass sits on actions the generating net gives < 5% "
        "(root Dirichlet noise, no policy-target pruning)"
    )


def test_replay_window_is_mostly_selfplay_policy_targets():
    """Composition of the policy-loss weight in each smoke generation's training set, through
    the real data path: `Campaign.window_dirs` (teacher directory first, then the last `window`
    generations) and `load_dirs(..., max_samples)` (keeps the newest samples), weighted as
    `train.losses` weights them (`policy_weight`, times `teacher_policy_weight` for teacher
    samples). `window_dirs` is called on a stand-in: the `Campaign` constructor adds a log sink
    to the smoke campaign's log."""
    smoke = need_smoke()
    cfg = CampaignConfig.model_validate_json((smoke / "config.json").read_text())
    shares, counts = {}, {}
    for g in (1, 2):
        stub = SimpleNamespace(dir=smoke, cfg=cfg)
        dirs = Campaign.window_dirs(stub, g)
        # az-fix: the per-generation training config and its teacher cap, as `train` loads it.
        tcfg = Campaign.train_config(stub, g)
        ds = load_dirs(dirs, tcfg.max_samples, tcfg.teacher_max_share, tcfg.seed)
        teacher = ds.meta[:, 3] != 0
        w = ds.policy_weight * np.where(teacher, tcfg.teacher_policy_weight, 1.0)
        shares[g] = float(w[teacher].sum() / w.sum())
        counts[g] = (int(teacher.sum()), int((~teacher).sum()))
    for g, s in shares.items():
        print(
            f"gen{g:03d}: {counts[g][0]} teacher + {counts[g][1]} self-play samples; "
            f"{s:.1%} of the policy-loss weight is greedy one-hot imitation"
        )
    assert shares[1] < 0.5, (
        f"generation 1 policy head trained {shares[1]:.0%} on greedy imitation targets"
    )
