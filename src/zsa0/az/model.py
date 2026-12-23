"""The policy/value network (PyTorch side; `zsbot_az::net` evaluates the exported weights).

Input: an egocentric crop `planes` [B, P, S, S] (S = 2 * radius + 1) and `scalars` [B, F], both
made by `zsbot_az::features` (see its module docs). Output: policy logits over
Up/Down/Left/Right/UseItem, placement logits (1st..4th) and four auxiliary predictions
(score gain over the next 20 and 100 ticks as `symlog(gain / 500) / 5`, capture within 20
ticks as a logit, discounted points to come).

Batch norm is used for training and folded into the convolutions on export
(`export.export_model`), so the Rust side only sees conv + bias.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from zsa0.az.config import N_ACTIONS, N_AUX, N_VALUE, PLACEMENT_UTILITY, NetConfig


class Block(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class AzNet(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        c, e, h = cfg.channels, cfg.embed, cfg.hidden
        self.stem = nn.Conv2d(cfg.planes, c, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(c)
        self.inject = nn.Linear(cfg.scalars, c)
        self.blocks = nn.ModuleList([Block(c) for _ in range(cfg.blocks)])
        self.embed = nn.Linear(cfg.scalars, e)
        self.fc = nn.Linear(7 * c + e, h)
        self.policy = nn.Linear(h, N_ACTIONS)
        self.value = nn.Linear(h, N_VALUE)
        self.aux = nn.Linear(h, N_AUX)

    def forward(
        self, planes: torch.Tensor, scalars: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem_bn(self.stem(planes)) + self.inject(scalars)[:, :, None, None]
        x = F.relu(x)
        for block in self.blocks:
            x = block(x)
        r = self.cfg.radius
        mean = x.mean(dim=(2, 3))
        mx = x.amax(dim=(2, 3))
        center = x[:, :, r, r]
        up = x[:, :, r - 1, r]
        down = x[:, :, r + 1, r]
        left = x[:, :, r, r - 1]
        right = x[:, :, r, r + 1]
        emb = F.relu(self.embed(scalars))
        hidden = F.relu(
            self.fc(torch.cat([mean, mx, center, up, down, left, right, emb], dim=1))
        )
        return self.policy(hidden), self.value(hidden), self.aux(hidden)


def expected_utility(value_logits: torch.Tensor) -> torch.Tensor:
    """Expected placement utility from placement logits."""
    u = torch.tensor(
        PLACEMENT_UTILITY, dtype=value_logits.dtype, device=value_logits.device
    )
    return (value_logits.softmax(dim=-1) * u).sum(dim=-1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
