"""az-review-ml (learning-correctness lens): `train.losses` masking and target semantics.

* `test_policy_loss_ignores_unweighted_samples_and_illegal_actions`: samples with
  `policy_weight = 0` (fast searches, unknown teacher actions) give no policy gradient; illegal
  logits get no gradient; target mass on an illegal action is dropped, not learned.
* `test_policy_loss_is_cross_entropy_to_the_visit_distribution`: the loss value equals the
  textbook masked cross-entropy, and teacher samples are scaled by `teacher_policy_weight`.
* `test_value_class_zero_is_first_place`: the value head's class k is place k (0 = first), as
  the self-play targets and the Rust search (`PLACEMENT_UTILITY`) assume.
"""

from __future__ import annotations

import math

import torch

from zsa0.az.config import N_SCALARS, PLACEMENT_UTILITY, NetConfig, TrainConfig
from zsa0.az.model import AzNet, expected_utility
from zsa0.az.train import losses, with_return_r2


class Stub(torch.nn.Module):
    """Returns fixed (learnable) outputs per sample, so gradients are easy to read."""

    def __init__(self, policy, value, aux):
        super().__init__()
        self.p = torch.nn.Parameter(policy.clone())
        self.v = torch.nn.Parameter(value.clone())
        self.a = torch.nn.Parameter(aux.clone())

    def forward(self, planes, scalars):
        return self.p, self.v, self.a


def _batch(policy, legal, weight, source, placement):
    n = len(legal)
    return {
        "planes": torch.zeros(n, 15, 3, 3),
        "scalars": torch.zeros(n, N_SCALARS),
        "policy": torch.tensor(policy, dtype=torch.float32),
        "legal": torch.tensor(legal, dtype=torch.int64),
        "policy_weight": torch.tensor(weight, dtype=torch.float32),
        "placement": torch.tensor(placement, dtype=torch.int64),
        "aux": torch.zeros(n, 4),
        "source": torch.tensor(source, dtype=torch.int64),
    }


def test_policy_loss_ignores_unweighted_samples_and_illegal_actions():
    torch.manual_seed(0)
    logits = torch.randn(3, 5)
    stub = Stub(logits, torch.randn(3, 4), torch.zeros(3, 4))
    b = _batch(
        policy=[[0.5, 0.5, 0, 0, 0], [0.2, 0, 0.8, 0, 0], [0, 0, 0, 1.0, 0]],
        legal=[0b00011, 0b00101, 0b01111],
        weight=[1.0, 1.0, 0.0],
        source=[0, 0, 0],
        placement=[0, 1, 2],
    )
    cfg = TrainConfig()
    cfg.loss.value = cfg.loss.aux_gain20 = cfg.loss.aux_gain100 = cfg.loss.aux_return = (
        cfg.loss.aux_capture
    ) = 0.0
    total, _ = losses(stub, b, cfg)
    total.backward()
    g = stub.p.grad
    assert torch.all(g[2] == 0), "weight-0 sample produced a policy gradient"
    assert torch.all(g[0, 2:] == 0) and torch.all(g[1, [1, 3, 4]] == 0), (
        "illegal logits got a gradient"
    )
    # Target mass on an illegal action is renormalised away, not learned.
    b2 = dict(b)
    b2["policy"] = torch.tensor(
        [[0.5, 0.0, 0.5, 0, 0], [0.2, 0, 0.8, 0, 0], [0, 0, 0, 1.0, 0]]
    )
    stub.p.grad = None
    total2, _ = losses(stub, b2, cfg)
    total2.backward()
    assert stub.p.grad[0, 2] == 0


def test_policy_loss_is_cross_entropy_to_the_visit_distribution():
    torch.manual_seed(1)
    logits = torch.randn(4, 5)
    stub = Stub(logits, torch.randn(4, 4), torch.zeros(4, 4))
    pol = [
        [0.25, 0.75, 0, 0, 0],
        [0, 0, 1.0, 0, 0],
        [0.1, 0.2, 0.3, 0.4, 0],
        [0, 0.5, 0, 0, 0.5],
    ]
    legal = [0b00011, 0b00111, 0b01111, 0b10010]
    weight = [1.0, 1.0, 1.0, 1.0]
    source = [0, 1, 0, 1]
    cfg = TrainConfig(teacher_policy_weight=0.5)
    _, stats = losses(stub, _batch(pol, legal, weight, source, [0, 1, 2, 3]), cfg)
    want, wsum = 0.0, 0.0
    for k in range(4):
        idx = [a for a in range(5) if legal[k] >> a & 1]
        lse = math.log(sum(math.exp(logits[k, a].item()) for a in idx))
        ce = -sum(pol[k][a] * (logits[k, a].item() - lse) for a in idx)
        wk = 0.5 if source[k] else 1.0
        want += wk * ce
        wsum += wk
    assert abs(stats["policy"].item() - want / wsum) < 1e-5


def test_value_class_zero_is_first_place():
    logits = torch.full((4, 4), -30.0)
    logits[torch.arange(4), torch.arange(4)] = 30.0
    u = expected_utility(logits)
    assert torch.allclose(u, torch.tensor(PLACEMENT_UTILITY), atol=1e-6)
    # And the loss pulls the head towards the stored class.
    model = AzNet(NetConfig(radius=1, channels=16, blocks=0, embed=8, hidden=8))
    b = _batch([[0.2] * 5] * 4, [0b11111] * 4, [0.0] * 4, [0] * 4, [0, 0, 0, 0])
    b["planes"] = torch.rand(4, 15, 3, 3)
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    for _ in range(50):
        total, _ = losses(model, b, TrainConfig())
        opt.zero_grad()
        total.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        _, v, _ = model(b["planes"], b["scalars"])
    assert expected_utility(v).min() > 0.8, (
        "training on placement 0 must push the utility to +1"
    )


def test_return_r2_is_over_all_samples_not_a_mean_of_batches():
    """Held-out batches are stretches of one game; one quiet stretch must not swamp the figure, and
    a batch of a single sample must not make it NaN (which stopped the training step)."""
    rng = torch.Generator().manual_seed(3)
    parts = [(torch.randn(500, generator=rng) * 2.0, 0.5), (torch.randn(500, generator=rng) * 0.01 + 3.0, 0.3), (torch.tensor([1.0]), 0.1)]
    sums, n, ys, ps = {}, 0, [], []
    for y, noise in parts:
        pred = y + noise * torch.randn(len(y), generator=rng)
        k = len(y)
        b = _batch([[1, 0, 0, 0, 0]] * k, [1] * k, [1.0] * k, [0] * k, [0] * k)
        b["aux"] = torch.zeros(k, 4)
        b["aux"][:, 3] = y
        aux = torch.zeros(k, 4)
        aux[:, 3] = pred
        _, stats = losses(Stub(torch.zeros(k, 5), torch.zeros(k, 4), aux), b, TrainConfig())
        for key, v in stats.items():
            sums[key] = sums.get(key, 0.0) + float(v) * k
        n, ys, ps = n + k, ys + [y], ps + [pred]
    y, p = torch.cat(ys).double(), torch.cat(ps).double()
    want = 1 - float(((p - y) ** 2).mean() / ((y - y.mean()) ** 2).mean())
    got = with_return_r2({key: v / n for key, v in sums.items()})
    assert math.isfinite(got["return_r2"]) and abs(got["return_r2"] - want) < 1e-4
    assert not {"return_mse", "return_mean", "return_sq"} & got.keys()
