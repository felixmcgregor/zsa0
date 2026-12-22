import math
from types import SimpleNamespace

from zsa0.az.campaign import (
    Campaign,
    compare,
    gate_decision,
    mean_ci,
    t975,
    t_quantile,
    utility,
)
from zsa0.az.config import CampaignConfig, GateConfig


def test_mean_ci():
    r = mean_ci([1.0, 2.0, 3.0, 4.0])
    assert r["mean"] == 2.5
    h = t975(3) * math.sqrt(sum((x - 2.5) ** 2 for x in [1, 2, 3, 4]) / 3) / 2
    assert math.isclose(r["hi"] - r["mean"], h)
    assert mean_ci([])["n"] == 0
    assert t975(100) == 1.96


def test_compare_per_game_utility_difference():
    def game(places):
        specs = ["A", "B", "A", "B"]
        return {"seats": [{"spec": s, "placement": p} for s, p in zip(specs, places)]}

    res = compare(
        [game([1, 2, 3, 4]), game([2, 1, 4, 3])], lambda s: s == "A", lambda s: s == "B"
    )
    u = [utility(p) for p in (1, 2, 3, 4)]
    d1 = (u[0] + u[2]) / 2 - (u[1] + u[3]) / 2
    d2 = (u[1] + u[3]) / 2 - (u[0] + u[2]) / 2
    assert math.isclose(res["mean"], (d1 + d2) / 2)
    assert res["games"] == 2 and res["placement_a"] == 2.5


def test_t_quantile_matches_tables():
    # Two-sided 95% (t975 table) and one-sided 95% values.
    for df in (1, 2, 3, 5, 7, 15, 23, 30):
        assert abs(t_quantile(0.975, df) - t975(df)) < (2e-3 if df >= 4 else 0.02), df
    for df, want in ((1, 6.3138), (2, 2.9200), (3, 2.3534), (7, 1.8946), (23, 1.7139)):
        assert abs(t_quantile(0.95, df) - want) < 1.5e-3, df
    assert math.isclose(t_quantile(0.5, 9), 0.0, abs_tol=1e-12)


def test_gate_promotes_on_the_lower_confidence_bound():
    gate = GateConfig(games=8, confidence=0.95)
    clear = mean_ci([0.5, 0.6, 0.4, 0.7, 0.5, 0.6, 0.3, 0.5])
    noisy = mean_ci([1.0, -0.5, 0.8, -0.7, 0.9, -0.2, 0.6, -0.4])  # mean 0.19, sd 0.72
    assert gate_decision(clear, gate)[0]
    promoted, lcb = gate_decision(noisy, gate)
    assert noisy["mean"] > 0 and not promoted and lcb < 0
    # confidence 0.5 is the old "mean > threshold" rule.
    assert gate_decision(noisy, GateConfig(confidence=0.5))[0]
    assert not gate_decision(mean_ci([1.0]), gate)[0]  # one game: no variance estimate


def test_teacher_share_decays_per_generation():
    cfg = CampaignConfig(teacher_share=0.3, teacher_share_decay=0.5)
    stub = SimpleNamespace(cfg=cfg)
    shares = [Campaign.train_config(stub, g).teacher_max_share for g in (1, 2, 3)]
    assert shares == [0.3, 0.15, 0.075]
    assert Campaign.train_config(stub, 1).steps == cfg.train.steps
    assert cfg.train.teacher_max_share is None  # the stored config is not changed
