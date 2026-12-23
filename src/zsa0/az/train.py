"""One training phase: shards -> trained network (checkpoint + Rust export).

Losses (weights in `LossWeights`):

* policy: cross-entropy between the legal-masked policy and the target distribution (search
  visits after policy-target pruning, or the teacher's one-hot), per-sample weight
  `policy_weight` (0 for fast searches); teacher samples are scaled by `teacher_policy_weight`
  and, with `teacher_max_share`, subsampled to that share of the data (`shards.cap_teacher`);
* value: cross-entropy of the 4-way placement head against the final place;
* aux: Huber on the two score-gain targets, binary cross-entropy on capture-within-20;
* return: Huber on the discounted points to come (a wide quadratic part, because the search needs
  its mean and Scavengers and captures are rare, large terms).

AdamW with linear warm-up and cosine decay; random x/y mirrors (`shards.Mirror`) when
`augment`; held-out games (`holdout_fraction`) give the reported metrics (policy top-1
agreement with the target's argmax, value cross-entropy / accuracy, aux errors).

On CUDA the network runs under autocast (`TrainConfig.amp`: by default bf16 where the GPU has it,
else fp32; fp16 uses a loss scaler; the losses are always fp32), batches are copied from pinned memory without
blocking, and the statistics are read back every `STATS_EVERY` steps instead of every step. The
CPU path computes the same numbers as without any of this. Files are the same either way: the
checkpoint holds CPU tensors, so a net trained on a GPU loads on a machine without one.

CLI: `python -m zsa0.az.train --data DIR [DIR ...] --out DIR [--net tiny] [--steps N]
[--init CKPT]`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import typer
from loguru import logger

from zsa0.az.config import NET_PRESETS, N_SCALARS, NetConfig, TrainConfig
from zsa0.az.export import export_model
from zsa0.az.gpu import amp_dtype, pick_device
from zsa0.az.model import AzNet, count_params, expected_utility
from zsa0.az.shards import Dataset, Mirror, legal_mask_tensor, load_dirs, split_by_game


STATS_EVERY = 50


def _to(x: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(x)
    # PyTorch keeps a pinned block alive until the copies from it are done.
    return t.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else t


def _batch(
    ds: Dataset, idx: np.ndarray, device: torch.device
) -> dict[str, torch.Tensor]:
    # The inputs are stored in half precision; they are widened on the device.
    return {
        "planes": _to(ds.planes[idx], device).float(),
        "scalars": _to(ds.scalars[idx], device).float(),
        "policy": _to(ds.policy[idx], device),
        "legal": _to(ds.legal[idx].astype(np.int64), device),
        "policy_weight": _to(ds.policy_weight[idx], device),
        "placement": _to(ds.placement[idx].astype(np.int64), device),
        "aux": _to(ds.aux[idx], device),
        "source": _to(ds.meta[idx, 3].astype(np.int64), device),
    }


def losses(
    model: AzNet, b: dict[str, torch.Tensor], cfg: TrainConfig
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    device = b["planes"].device
    amp = amp_dtype(device, cfg.amp)
    with torch.autocast(device.type, dtype=amp or torch.float32, enabled=amp is not None):
        outputs = model(b["planes"], b["scalars"])
    policy_logits, value_logits, aux = (o.float() for o in outputs)
    mask = legal_mask_tensor(b["legal"])
    masked = policy_logits.masked_fill(~mask, -1e9)
    logp = F.log_softmax(masked, dim=-1)
    target = b["policy"] * mask
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    w = b["policy_weight"] * torch.where(
        b["source"] != 0, cfg.teacher_policy_weight, 1.0
    )
    wsum = w.sum().clamp_min(1e-8)
    per = -(target * logp.clamp_min(-1e4)).sum(dim=-1)
    policy_loss = (per * w).sum() / wsum
    value_loss = F.cross_entropy(value_logits, b["placement"])
    gain20 = F.huber_loss(aux[:, 0], b["aux"][:, 0], delta=0.5)
    gain100 = F.huber_loss(aux[:, 1], b["aux"][:, 1], delta=0.5)
    capture = F.binary_cross_entropy_with_logits(aux[:, 2], b["aux"][:, 2])
    ret = F.huber_loss(aux[:, 3], b["aux"][:, 3], delta=3.0)
    lw = cfg.loss
    total = (
        lw.policy * policy_loss
        + lw.value * value_loss
        + lw.aux_gain20 * gain20
        + lw.aux_gain100 * gain100
        + lw.aux_capture * capture
        + lw.aux_return * ret
    )
    with torch.no_grad():
        has = w > 0
        agree = (masked.argmax(-1) == target.argmax(-1)).float()
        top1 = (agree * has).sum() / has.sum().clamp_min(1)
        # Policy entropy of the targets, for reading the policy loss (KL = loss - entropy).
        ent = -(target * target.clamp_min(1e-12).log()).sum(-1)
        target_entropy = (ent * w).sum() / wsum
        value_acc = (value_logits.argmax(-1) == b["placement"]).float().mean()
        u_pred = expected_utility(value_logits)
        u_true = torch.tensor([1.0, 1 / 3, -1 / 3, -1.0], device=u_pred.device)[
            b["placement"]
        ]
        value_mse = F.mse_loss(u_pred, u_true)
    stats = {
        "loss": total.detach(),
        "policy": policy_loss.detach(),
        "policy_target_entropy": target_entropy,
        "policy_top1": top1,
        "policy_samples": has.sum().float(),
        "value_ce": value_loss.detach(),
        "value_acc": value_acc,
        "value_mse": value_mse,
        "aux_gain20": gain20.detach(),
        "aux_gain100": gain100.detach(),
        "aux_capture": capture.detach(),
        "aux_return": ret.detach(),
        # Moments of the return target: `with_return_r2` turns their averages into an R2.
        "return_mse": F.mse_loss(aux[:, 3], b["aux"][:, 3]).detach(),
        "return_mean": b["aux"][:, 3].mean(),
        "return_sq": b["aux"][:, 3].square().mean(),
    }
    return total, stats


def with_return_r2(stats: dict[str, float]) -> dict[str, float]:
    """Replaces the averaged moments of the return target by `return_r2`, the share of its variance
    that the network explains, over all the samples averaged. (The mean of each batch's own R2 read
    0.31 where the held-out games' was 0.58: evaluation batches are stretches of one game, and in a
    quiet stretch the variance is close to zero.)"""
    s = dict(stats)
    mse, mean, sq = s.pop("return_mse"), s.pop("return_mean"), s.pop("return_sq")
    s["return_r2"] = 1.0 - mse / max(sq - mean * mean, 1e-6)
    return s


@torch.no_grad()
def evaluate(
    model: AzNet, ds: Dataset, idx: np.ndarray, cfg: TrainConfig, device: torch.device
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    weights: dict[str, float] = {}
    for start in range(0, len(idx), 2048):
        part = idx[start : start + 2048]
        b = _batch(ds, part, device)
        _, s = losses(model, b, cfg)
        n = float(len(part))
        npol = float(s["policy_samples"])
        for k, v in s.items():
            if k == "policy_samples":
                sums[k] = sums.get(k, 0.0) + npol
                weights[k] = 1.0
                continue
            wk = npol if k.startswith("policy") else n
            sums[k] = sums.get(k, 0.0) + float(v) * wk
            weights[k] = weights.get(k, 0.0) + wk
    model.train()
    return with_return_r2({k: sums[k] / max(weights[k], 1e-9) for k in sums})


def per_source(
    model: AzNet, ds: Dataset, idx: np.ndarray, cfg: TrainConfig, device: torch.device
) -> dict[str, dict[str, float]]:
    """Held-out metrics per data source when both self-play and teacher data are present."""
    src = ds.meta[idx, 3]
    if len(np.unique(src)) < 2:
        return {}
    names = {0: "holdout_selfplay", 1: "holdout_teacher"}
    return {
        names.get(int(s), f"holdout_source{int(s)}"): evaluate(
            model, ds, idx[src == s], cfg, device
        )
        for s in np.unique(src)
    }


def data_composition(ds: Dataset, cfg: TrainConfig) -> dict:
    """Teacher vs self-play samples, and the teacher share of the policy-loss weight (as
    `losses` weights the samples)."""
    teacher = ds.meta[:, 3] != 0
    w = ds.policy_weight * np.where(teacher, cfg.teacher_policy_weight, 1.0)
    return {
        "teacher_samples": int(teacher.sum()),
        "selfplay_samples": int((~teacher).sum()),
        "teacher_policy_share": float(w[teacher].sum() / max(float(w.sum()), 1e-9)),
    }


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    t = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    return cfg.lr_min + 0.5 * (cfg.lr - cfg.lr_min) * (
        1 + math.cos(math.pi * min(1.0, t))
    )


def check_finite(model: AzNet, holdout: dict[str, float], device: torch.device, amp: Optional[torch.dtype]) -> None:
    """Raises when a weight, a batch-norm statistic or a held-out metric is not finite. The next
    generation starts from this checkpoint whether or not it passes the gate, so a broken one
    must not be written. (An fp16 overflow in a forward pass does this: the loss scaler skips
    the weight update, but the batch-norm statistics have already taken the values.)"""
    bad = [k for k, v in model.state_dict().items() if not torch.isfinite(v).all()]
    bad += [f"holdout {k}" for k, v in holdout.items() if not math.isfinite(v)]
    if bad:
        hint = f"; it ran in {amp}: set train.amp to \"off\" in the campaign's config.json and run it again" if amp else ""
        raise FloatingPointError(f"training on {device} gave non-finite values in {', '.join(bad[:5])}{hint}")


def train(
    data_dirs: list[Path],
    out_dir: Path,
    net: NetConfig,
    cfg: TrainConfig,
    init: Optional[Path] = None,
    log_extra: Optional[dict] = None,
) -> dict:
    """Trains, writes `out_dir/{ckpt.pt, net.safetensors, train.jsonl}`, returns the final
    held-out metrics (and a few facts about the run)."""
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ds = load_dirs(data_dirs, cfg.max_samples, cfg.teacher_max_share, cfg.seed)
    if ds.planes.shape[2] != net.side:
        raise ValueError(f"data crop side {ds.planes.shape[2]} != net side {net.side}")
    tr, ho = split_by_game(ds, cfg.holdout_fraction, cfg.seed)
    load_s = time.time() - t0
    composition = data_composition(ds, cfg)
    logger.info(
        "data: {} samples ({} train, {} held out) from {} dirs in {:.1f}s; {}",
        len(ds),
        len(tr),
        len(ho),
        len(data_dirs),
        load_s,
        composition,
    )
    model = AzNet(net).to(device)
    if init is not None and Path(init).exists():
        state = torch.load(init, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        logger.info("initialised from {}", init)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    amp = amp_dtype(device, cfg.amp)
    scaler = torch.amp.GradScaler(device.type, enabled=amp == torch.float16)  # type: ignore[attr-defined]
    mirror = Mirror(ds.layout, N_SCALARS) if cfg.augment else None
    rng = np.random.default_rng(cfg.seed)
    log_path = out_dir / "train.jsonl"
    log = log_path.open("a")
    model.train()
    running: dict[str, float] = {}
    rec: dict = {}
    pending: list[torch.Tensor] = []  # statistics not read back from the device yet
    t_train = time.time()
    for step in range(cfg.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        idx = rng.choice(
            tr, size=min(cfg.batch_size, len(tr)), replace=len(tr) < cfg.batch_size
        )
        b = _batch(ds, idx, device)
        if mirror is not None:
            fx = _to(rng.random(len(idx)) < 0.5, device)
            fy = _to(rng.random(len(idx)) < 0.5, device)
            b["planes"], b["scalars"], b["policy"], b["legal"] = mirror.apply(
                b["planes"], b["scalars"], b["policy"], b["legal"], fx, fy
            )
        loss, stats = losses(model, b, cfg)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        pending.append(torch.stack([v.float() for v in stats.values()]))
        last = step + 1 == cfg.steps
        if len(pending) >= STATS_EVERY or (step + 1) % cfg.eval_every == 0 or last:
            for row in torch.stack(pending).tolist():
                for k, v in zip(stats, row):
                    running[k] = running[k] * 0.98 + v * 0.02 if k in running else v
            pending.clear()
        if (step + 1) % cfg.eval_every == 0 or last:
            rec = {
                "step": step + 1,
                "lr": lr_at(step, cfg),
                "train": with_return_r2(running),
                "time_s": time.time() - t_train,
            }
            if len(ho):
                rec["holdout"] = evaluate(model, ds, ho, cfg, device)
                rec.update(per_source(model, ds, ho, cfg, device))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            h = rec.get("holdout", {})
            logger.info(
                "step {} loss {:.3f} policy {:.3f} top1 {:.3f} | holdout policy {} top1 {} value_ce {}",
                step + 1,
                running["loss"],
                running["policy"],
                running["policy_top1"],
                f"{h['policy']:.3f}" if h else "-",
                f"{h['policy_top1']:.3f}" if h else "-",
                f"{h['value_ce']:.3f}" if h else "-",
            )
    train_s = time.time() - t_train
    model.cpu()
    check_finite(model, rec.get("holdout", {}), device, amp)
    torch.save(
        {
            "model": model.state_dict(),
            "net": net.model_dump(),
            "train": cfg.model_dump(),
        },
        out_dir / "ckpt.pt",
    )
    model.eval()
    export_model(
        model.cpu(),
        out_dir / "net.safetensors",
        meta={"samples": len(ds), **(log_extra or {})},
    )
    result = {
        "samples": len(ds),
        **composition,
        "train_samples": int(len(tr)),
        "holdout_samples": int(len(ho)),
        "steps": cfg.steps,
        "load_s": load_s,
        "train_s": train_s,
        "steps_per_s": cfg.steps / max(train_s, 1e-9),
        "params": count_params(model),
        "device": str(device),
        "amp": str(amp).replace("torch.", "") if amp else "fp32",
        "holdout": evaluate(model.to(device), ds, ho, cfg, device) if len(ho) else {},
        **per_source(model.to(device), ds, ho, cfg, device),
        "train_running": with_return_r2(running),
    }
    (out_dir / "train_result.json").write_text(json.dumps(result, indent=2))
    return result


app = typer.Typer(add_completion=False)


@app.command()
def main(
    data: list[Path] = typer.Option(..., help="Shard directories (newest last)."),
    out: Path = typer.Option(..., help="Output directory."),
    net: str = typer.Option("tiny", help="Net preset: " + ", ".join(NET_PRESETS)),
    steps: int = typer.Option(2000),
    batch_size: int = typer.Option(512),
    lr: float = typer.Option(2e-3),
    init: Optional[Path] = typer.Option(None, help="Checkpoint to start from."),
    threads: int = typer.Option(4),
    holdout: float = typer.Option(0.05),
    eval_every: int = typer.Option(500),
) -> None:
    cfg = TrainConfig(
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        threads=threads,
        holdout_fraction=holdout,
        eval_every=eval_every,
    )
    result = train(data, out, NET_PRESETS[net], cfg, init)
    print(
        json.dumps({k: v for k, v in result.items() if k != "train_running"}, indent=2)
    )


if __name__ == "__main__":
    app()
