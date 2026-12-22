"""az-review-ml (learning-correctness lens): gating statistics and promotion.

* `test_gate_seats_are_matched_to_the_right_nets`: `campaign.compare` (seats found by model path
  substring) reproduces, from the raw arena results, exactly what the campaign logged and
  promoted; every seat is counted once.
* `test_t_quantiles`: the CI's Student-t table.
* `test_gate_rarely_promotes_a_net_that_is_not_better` (failed when written, see the report):
  the rule was `promote if mean(new - best) > threshold (0.0)`, i.e. on the point estimate of
  8 (smoke) or 24 (default) games. With the per-game spread the smoke gates measured, how often
  is an equally strong, or a slightly weaker, net promoted? az-fix: the campaign now promotes on
  a one-sided lower confidence bound (`campaign.gate_decision`), and this test applies that
  rule (it hard-coded `mean > 0` before).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from zsa0.az.campaign import compare, gate_decision, mean_ci, t975
from zsa0.az.config import CampaignConfig

from ._smoke import need_smoke


def _gate(smoke, g):
    res = [
        json.loads(line)
        for line in (smoke / "gates" / f"gen{g:03d}" / "results.jsonl").open()
    ]
    logged = [json.loads(line) for line in (smoke / "metrics.jsonl").open()]
    rec = next(r for r in logged if r["step"] == f"gate_gen{g:03d}")
    return res, rec


def test_gate_seats_are_matched_to_the_right_nets():
    smoke = need_smoke()
    for g in (1, 2):
        res, rec = _gate(smoke, g)
        new, best = (smoke / rec["new"]).resolve(), (smoke / rec["best"]).resolve()
        for game in res:
            na = sum(str(new) in s["spec"] for s in game["seats"])
            nb = sum(str(best) in s["spec"] for s in game["seats"])
            assert (na, nb) == (2, 2), game["seats"]
            assert sorted(s["placement"] for s in game["seats"]) == [1, 2, 3, 4]
        cmp = compare(res, lambda s: str(new) in s, lambda s: str(best) in s)
        assert abs(cmp["mean"] - rec["mean"]) < 1e-12 and cmp["n"] == rec["n"]
        gate = CampaignConfig.model_validate_json((smoke / "config.json").read_text()).gate
        assert gate_decision(cmp, gate)[0] == rec["promoted"]


def test_t_quantiles():
    stats = pytest.importorskip("scipy.stats")  # not a declared dependency
    for df in range(1, 31):
        assert abs(t975(df) - stats.t.ppf(0.975, df)) < 2e-3, df


def _promote_rate(
    diffs: np.ndarray, n: int, shift: float, rng, gate, reps=20_000
) -> float:
    """P(the campaign's gate promotes) after n games when the true mean per-game difference is
    `shift`: resamples the symmetrised per-game differences the gates measured (equal strength
    keeps the discrete values and their ties), shifted by `shift`, and applies
    `campaign.gate_decision` (az-fix; this was `P(mean > 0)`, the old rule)."""
    base = np.concatenate([diffs, -diffs]) + shift
    draws = rng.choice(base, size=(reps, n), replace=True)
    return float(
        np.mean([gate_decision(mean_ci(row.tolist()), gate)[0] for row in draws])
    )


def test_gate_rarely_promotes_a_net_that_is_not_better():
    smoke = need_smoke()
    diffs = []
    for g in (1, 2):
        res, rec = _gate(smoke, g)
        new, best = (
            str((smoke / rec["new"]).resolve()),
            str((smoke / rec["best"]).resolve()),
        )
        for game in res:
            u = {1: 1.0, 2: 1 / 3, 3: -1 / 3, 4: -1.0}
            a = [u[s["placement"]] for s in game["seats"] if new in s["spec"]]
            b = [u[s["placement"]] for s in game["seats"] if best in s["spec"]]
            diffs.append(np.mean(a) - np.mean(b))
    diffs = np.array(diffs)
    rng = np.random.default_rng(0)
    smoke_gate = CampaignConfig.model_validate_json(
        (smoke / "config.json").read_text()
    ).gate
    default_gate = CampaignConfig().gate
    smoke_n, default_n = smoke_gate.games, default_gate.games
    rates = {
        (n, shift): _promote_rate(diffs, n, shift, rng, gate)
        for n, gate in ((smoke_n, smoke_gate), (default_n, default_gate))
        for shift in (0.0, -0.1, -0.2)
    }
    print(
        f"per-game difference sd {diffs.std(ddof=1):.3f} over {len(diffs)} gate games"
    )
    for (n, shift), p in rates.items():
        print(
            f"  {n} games, true difference {shift:+.1f}: promoted with probability {p:.2f}"
        )
    assert rates[(default_n, 0.0)] <= 0.1, (
        f"an equally strong net is promoted {rates[(default_n, 0.0)]:.0%} of the time "
        f"({default_n} games; {rates[(smoke_n, 0.0)]:.0%} with the smoke gate's {smoke_n})"
    )
