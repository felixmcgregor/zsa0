#!/usr/bin/env python3
"""Benchmarks for the AlphaZero campaign on whatever device is present (CUDA GPU or CPU).

(a) PyTorch training steps/s of the tiny/small/medium nets at realistic batch sizes: the step
    of `train.py` (batches from the f16 arrays, mirror augmentation, AdamW, gradient clipping),
    in fp32 and on CUDA also with AMP (bf16, or fp16 with a loss scaler where the GPU has no bf16);
    the campaign's `amp = "auto"` uses bf16 where the GPU has it and fp32 elsewhere;
(b) batched inference evals/s vs batch size (PyTorch on the device), next to the Rust CPU
    kernels the bot uses (one thread);
(c) end-to-end self-play throughput vs game threads (up to 4 x cores: a batched game thread
    mostly waits for its evaluations): searches exactly as in self-play (no recording), the
    network through the batched evaluator and, for comparison, the Rust CPU kernels on every game
    thread (up to 1 x cores); simulations/s and games/hour;

then a short recommendation (self-play backend, game threads, batch size) and the minutes per
generation of the `gpu` preset. Results also go to `runs/az-gpu/bench-<host>-<time>.json`.

```
.venv/bin/python scripts/gpu/bench.py            # full (~5-10 min on a GPU box)
.venv/bin/python scripts/gpu/bench.py --quick    # tiny net, short runs (~1 min)
```
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from zsa0.az.backend import MAX_GAME_THREADS, cpu_count  # noqa: E402
from zsa0.az.config import N_AUX, NET_PRESETS, TrainConfig, gpu_config  # noqa: E402
from zsa0.az.gpu import amp_dtype, native_bf16  # noqa: E402
from zsa0.az.export import export_model, randomize_bn  # noqa: E402
from zsa0.az.model import AzNet  # noqa: E402

TICKS_PER_GAME = 2000


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def device_info(device: torch.device) -> dict:
    info = {"device": str(device), "torch": torch.__version__, "cuda_build": torch.version.cuda,
            "cpus": os.cpu_count(), "host": socket.gethostname(), "platform": platform.platform()}  # fmt: skip
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        info.update(gpu=p.name, vram_gib=round(p.total_memory / 2**30, 1), capability=f"{p.major}.{p.minor}",
                    bf16=native_bf16(device))  # fmt: skip
    return info


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def synthetic_dataset(net, n: int, seed: int = 0):
    """Shard-like arrays (f16 inputs, sparse binary planes) in a `shards.Dataset`."""
    from zsa0.az.shards import Dataset

    rng = np.random.default_rng(seed)
    side = net.side
    planes = (rng.random((n, net.planes, side, side)) < 0.15).astype(np.float16)
    planes[:, 6:10] = rng.random((n, 4, side, side)).astype(np.float16)
    policy = rng.dirichlet(np.ones(5), size=n).astype(np.float32)
    return Dataset(
        planes=planes,
        scalars=(rng.random((n, net.scalars)) * 2 - 1).astype(np.float16),
        policy=policy,
        legal=rng.integers(1, 32, size=n).astype(np.uint8) | 1,
        policy_weight=(rng.random(n) < 0.8).astype(np.float32),
        placement=rng.integers(0, 4, size=n).astype(np.uint8),
        aux=rng.random((n, N_AUX)).astype(np.float32),
        meta=np.zeros((n, 4), dtype=np.int32),
        game_uid=np.zeros(n, dtype=np.int64),
        layout={},
    )


def bench_training(device: torch.device, nets: list[str], batches: list[int], seconds: float, layout, threads: int) -> list[dict]:
    from zsa0.az.shards import Mirror
    from zsa0.az.train import STATS_EVERY, _batch, losses

    torch.set_num_threads(threads)  # as train.py: TrainConfig.threads
    amps = ["off", "bf16" if native_bf16(device) else "fp16"] if device.type == "cuda" else ["off"]
    rows = []
    for name in nets:
        net = NET_PRESETS[name]
        ds = synthetic_dataset(net, 16384)
        mirror = Mirror(layout, net.scalars) if layout else None
        for bs in batches:
            for amp_option in amps:
                amp = amp_dtype(device, amp_option)
                amp_name = {None: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16"}[amp]
                torch.manual_seed(0)
                model = AzNet(net).to(device).train()
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
                scaler = torch.amp.GradScaler(device.type, enabled=amp == torch.float16)
                cfg = TrainConfig(batch_size=bs, amp=amp_option)
                pending: list = []
                rng = np.random.default_rng(1)

                def step() -> None:
                    idx = rng.integers(0, len(ds), size=bs)
                    b = _batch(ds, idx, device)
                    if mirror is not None:
                        fx = torch.from_numpy(rng.random(bs) < 0.5).to(device)
                        fy = torch.from_numpy(rng.random(bs) < 0.5).to(device)
                        b["planes"], b["scalars"], b["policy"], b["legal"] = mirror.apply(
                            b["planes"], b["scalars"], b["policy"], b["legal"], fx, fy)
                    loss, stats = losses(model, b, cfg)
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(opt)
                    scaler.update()
                    pending.append(torch.stack([v.float() for v in stats.values()]))
                    if len(pending) >= STATS_EVERY:
                        torch.stack(pending).tolist()
                        pending.clear()

                for _ in range(3):
                    step()
                sync(device)
                t0, n = time.perf_counter(), 0
                while time.perf_counter() - t0 < seconds or n < 3:
                    step()
                    n += 1
                sync(device)
                dt = time.perf_counter() - t0
                row = {"net": name, "batch": bs, "amp": amp_name, "steps_per_s": n / dt, "samples_per_s": n * bs / dt,
                       "s_per_4000_steps": 4000 * dt / n}  # fmt: skip
                if device.type == "cuda":
                    row["max_mem_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
                    torch.cuda.reset_peak_memory_stats(device)
                log(f"  train {name:6s} batch {bs:5d} {amp_name:4s}: {row['steps_per_s']:8.2f} steps/s")
                rows.append(row)
    return rows


def bench_inference(device: torch.device, models: dict[str, Path], batches: list[int], seconds: float, zsaz,
                    torch_threads: Optional[int]) -> list[dict]:  # fmt: skip
    from zsa0.az.gpu import Batcher

    rows = []
    for name, path in models.items():
        amps = ["off"] + (["bf16" if native_bf16(device) else "fp16"] if device.type == "cuda" else [])
        for amp in amps:
            b = Batcher(path, device=str(device), max_batch=max(batches), amp=amp, threads=torch_threads)
            cfg = b.cfg
            rng = np.random.default_rng(0)
            for bs in batches:
                planes = (rng.random((bs, cfg.planes, cfg.side, cfg.side)) < 0.15).astype(np.float32)
                scalars = rng.random((bs, cfg.scalars)).astype(np.float32)
                b.forward_numpy(planes, scalars)
                t0, n = time.perf_counter(), 0
                while time.perf_counter() - t0 < seconds or n < 2:
                    b.forward_numpy(planes, scalars)
                    n += 1
                dt = time.perf_counter() - t0
                row = {"net": name, "backend": "torch", "amp": b.report()["amp"], "batch": bs, "evals_per_s": n * bs / dt,
                       "ms_per_batch": 1000 * dt / n}  # fmt: skip
                log(f"  infer {name:6s} torch {row['amp']:4s} batch {bs:5d}: {row['evals_per_s']:10.0f} evals/s")
                rows.append(row)
        if zsaz is not None:
            # The Rust kernels of the bot (one thread), batch 4 as in a search simulation.
            planes = (np.random.default_rng(0).random((1024, cfg.planes, cfg.side, cfg.side)) < 0.15).astype(np.float32)
            scalars = np.random.default_rng(1).random((1024, cfg.scalars)).astype(np.float32)
            zsaz.rust_forward(str(path), planes, scalars, 4)
            t0, n = time.perf_counter(), 0
            while time.perf_counter() - t0 < seconds or n < 2:
                zsaz.rust_forward(str(path), planes, scalars, 4)
                n += 1
            dt = time.perf_counter() - t0
            row = {"net": name, "backend": "rust-cpu-1-thread", "amp": "fp32", "batch": 4, "evals_per_s": n * 1024 / dt}
            log(f"  infer {name:6s} rust  fp32 batch     4: {row['evals_per_s']:10.0f} evals/s (1 CPU thread)")
            rows.append(row)
    return rows


def thread_counts(cores: int, quick: bool) -> list[int]:
    """Game threads to try: up to 4 x cores, at most what the generator starts."""
    factors = (1.0, 2.0, 4.0) if quick else (0.5, 1.0, 2.0, 3.0, 4.0)
    return sorted({min(MAX_GAME_THREADS, max(1, round(cores * f))) for f in factors})


def bench_selfplay(device: torch.device, models: dict[str, Path], threads: list[int], seconds: float, sims: int, fast_sims: int,
                   max_batch: int, zsaz, cpu_threads: int, torch_threads: Optional[int]) -> list[dict]:  # fmt: skip
    """`cpu_threads`: the CPU backend is measured up to this many threads (0: not at all)."""
    from zsa0.az.gpu import Batcher, run_driver

    rows = []
    for name, path in models.items():
        for t in threads:
            backends = ["batched"] + (["cpu"] if t <= cpu_threads else [])
            for backend in backends:
                batcher = (Batcher(path, device=str(device), max_batch=max(max_batch, 4 * t), threads=torch_threads)
                           if backend == "batched" else None)  # fmt: skip
                drv = zsaz.search_bench(str(path), threads=t, seconds=seconds, sims=sims, fast_sims=fast_sims, backend=backend)
                res, rep = run_driver(drv, batcher)
                row = {"net": name, "threads": t, "backend": backend, "sims_per_s": res["sims_per_s"], "ticks_per_s": res["ticks_per_s"],
                       "games_per_hour": res["ticks_per_s"] * 3600 / TICKS_PER_GAME, "mean_depth": res["mean_depth"],
                       "sims": sims, "fast_sims": fast_sims}  # fmt: skip
                if rep:
                    row.update(amp=rep["amp"], mean_batch_rows=rep["mean_batch_rows"], busy_share=rep["busy_share"], evals_per_s=rep["evals_per_s"],
                               producer_wait_share=rep["producer_wait_s"] / max(res["elapsed_s"] * t, 1e-9),
                               gpu_util_mean=rep.get("gpu_util_mean"), hint=rep["hint"])  # fmt: skip
                log(f"  selfplay {name:6s} {t:3d} threads {backend:7s}: {row['sims_per_s']:9.0f} sims/s "
                    f"{row['games_per_hour']:7.1f} games/h" + (f"  batch {row['mean_batch_rows']:.0f} rows" if rep else ""))
                rows.append(row)
    return rows


def generation_minutes(train: list[dict], sp: list[dict]) -> Optional[dict]:
    """Minutes per generation of the `gpu` preset, from the measured rates: self-play with the
    faster backend, training at the preset's batch size, and the arena from the simulations it
    needs at the CPU backend's best rate (every arena seat searches on the CPU)."""
    cfg = gpu_config()
    tiny = [r for r in sp if r["net"] == "tiny"]
    cpu = [r["sims_per_s"] for r in tiny if r["backend"] == "cpu"]
    # At the precision the campaign trains in (`amp = "auto"`): fp32, or bf16 where the GPU has it.
    steps = [r["steps_per_s"] for r in train if r["net"] == "tiny" and r["batch"] == cfg.train.batch_size
             and r["amp"] in ("fp32", "bf16")]  # fmt: skip
    if not tiny or not cpu or not steps:
        return None
    gate_sims = cfg.gate.games * TICKS_PER_GAME * 4 * cfg.gate.sims
    eval_sims = cfg.eval.games * TICKS_PER_GAME * cfg.eval.sims
    out = {
        "selfplay": 60 * cfg.selfplay.games / max(r["games_per_hour"] for r in tiny),
        "train": cfg.train.steps / steps[-1] / 60,
        "gate": gate_sims / max(cpu) / 60,
        "eval": eval_sims / max(cpu) / 60,
    }
    return {**out, "total": sum(out.values())}


def recommend(train: list[dict], infer: list[dict], sp: list[dict], device: torch.device) -> dict:
    rec: dict = {}
    lines = []
    bat = [r for r in sp if r["backend"] == "batched"]
    cpu = [r for r in sp if r["backend"] == "cpu"]
    for net in dict.fromkeys(r["net"] for r in sp):
        b = [r for r in bat if r["net"] == net]
        c = [r for r in cpu if r["net"] == net]
        if not b:
            continue
        best_b = max(b, key=lambda r: r["sims_per_s"])
        # The knee: the fewest threads within 5% of the best.
        knee = min((r for r in b if r["sims_per_s"] >= 0.95 * best_b["sims_per_s"]), key=lambda r: r["threads"])
        best_c = max(c, key=lambda r: r["sims_per_s"]) if c else None
        speedup = best_b["sims_per_s"] / best_c["sims_per_s"] if best_c else None
        rec[net] = {"threads": knee["threads"], "batched_games_per_hour": knee["games_per_hour"],
                    "cpu_games_per_hour": best_c["games_per_hour"] if best_c else None, "batched_vs_cpu": speedup,
                    "max_batch": max(256, 1 << math.ceil(math.log2(4 * knee["threads"])))}  # fmt: skip
        lines.append(f"{net}: {knee['threads']} game threads -> {knee['games_per_hour']:.0f} games/h batched"
                     + (f" vs {best_c['games_per_hour']:.0f} games/h on the CPU backend ({speedup:.1f}x)" if best_c else ""))  # fmt: skip
    tr = {(r["net"], r["amp"]): r for r in train if r["batch"] == 512}
    for (net, amp), r in sorted(tr.items()):
        lines.append(f"train {net} {amp}: {r['steps_per_s']:.1f} steps/s at batch 512 ({r['s_per_4000_steps'] / 60:.1f} min per 4000 steps)")
    if device.type != "cuda":
        lines.append("No CUDA device: the batched backend ran PyTorch on the CPU (a correctness/plumbing check); on this "
                     "machine use the CPU self-play backend (zs-az-selfplay) and expect GPU numbers to differ.")  # fmt: skip
    if rec:
        # Per net, where both backends were measured.
        rec["selfplay_backend"] = {n: ("torch" if r["batched_vs_cpu"] > 1.0 else "rust") if r["batched_vs_cpu"] else None
                                   for n, r in rec.items()}  # fmt: skip
        tiny = rec.get("tiny")
        backend = "torch" if device.type == "cuda" and tiny and (tiny["batched_vs_cpu"] or 2) > 1.0 else "rust"
        if tiny:
            rec["campaign_flags"] = (f"--selfplay-backend torch --game-threads {tiny['threads']} --max-batch {tiny['max_batch']}"
                                     if backend == "torch" else "--selfplay-backend rust")  # fmt: skip
        small = rec.get("small")
        if tiny and small:
            ratio = small["batched_games_per_hour"] / max(tiny["batched_games_per_hour"], 1e-9)
            lines.append(f"small vs tiny self-play cost: {ratio:.2f}x the games/h. The bot evaluates the net on one CPU "
                         "thread in 150 ms per move (tiny ~180 simulations, small ~30 on the laptop), so keep tiny for the "
                         "first campaign; small is worth a second campaign only if its self-play stays affordable here.")  # fmt: skip
    minutes = generation_minutes(train, sp)
    if minutes:
        rec["gpu_preset_minutes_per_generation"] = minutes
        parts = ", ".join(f"{k} {v:.0f}" for k, v in minutes.items() if k != "total")
        lines.append(f"preset gpu: about {minutes['total']:.0f} min per generation ({parts}), "
                     f"{minutes['total'] * gpu_config().generations / 60:.0f} h for all {gpu_config().generations}")  # fmt: skip
    rec["summary"] = lines
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tiny net only, short runs")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--nets", default=None, help="comma list (default tiny,small,medium; --quick: tiny)")
    ap.add_argument("--train-batches", default="512,1024,2048")
    ap.add_argument("--infer-batches", default=None, help="comma list (default 4,16,64,256,1024,4096)")
    ap.add_argument("--threads", default=None, help="game threads to try (default: 1/2, 1, 2, 3, 4 x cores; --quick: 1, 2, 4 x cores)")
    ap.add_argument("--seconds", type=float, default=None, help="per measurement (default 5, --quick 2)")
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--fast-sims", type=int, default=16)
    ap.add_argument("--skip", default="", help="comma list of parts to skip: train,infer,selfplay")
    ap.add_argument("--no-cpu-backend", action="store_true", help="skip the Rust CPU self-play comparison")
    ap.add_argument("--torch-threads", type=int, default=None,
                    help="PyTorch CPU threads of the batcher (default 1) and of training (default: TrainConfig.threads, as train.py)")  # fmt: skip
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from zsa0.az.gpu import load_zsaz, pick_device

    device = pick_device(args.device)
    cores = cpu_count()
    nets = (args.nets or ("tiny" if args.quick else "tiny,small,medium")).split(",")
    seconds = args.seconds or (2.0 if args.quick else 5.0)
    skip = set(filter(None, args.skip.split(",")))
    infer_batches = [int(x) for x in (args.infer_batches or ("4,64,1024" if args.quick else "4,16,64,256,1024,4096")).split(",")]
    if args.threads:
        threads = sorted({min(MAX_GAME_THREADS, int(x)) for x in args.threads.split(",")})
    else:
        threads = thread_counts(cores, args.quick)
    try:
        zsaz = load_zsaz()
    except ImportError as e:
        log(f"zsaz not available ({e}): skipping the Rust parts")
        zsaz = None

    info = device_info(device)
    log(f"device: {json.dumps(info)}")
    out: dict = {"info": info, "args": vars(args) | {"out": str(args.out) if args.out else None}}
    with tempfile.TemporaryDirectory() as tmp:
        models = {}
        for name in nets:
            torch.manual_seed(1)
            m = AzNet(NET_PRESETS[name])
            randomize_bn(m, 2)
            models[name] = export_model(m.eval(), Path(tmp) / f"{name}.safetensors")
        layout = zsaz.feature_layout() if zsaz is not None else None
        train_threads = args.torch_threads or TrainConfig().threads  # what train.py sets
        train_batches = [int(x) for x in args.train_batches.split(",")]
        out["train"] = [] if "train" in skip else bench_training(device, nets, train_batches, seconds, layout, train_threads)
        out["infer"] = [] if "infer" in skip else bench_inference(device, models, infer_batches, min(seconds, 2.0), zsaz, args.torch_threads)
        if "selfplay" in skip or zsaz is None:
            out["selfplay"] = []
        else:
            out["selfplay"] = bench_selfplay(device, models, threads, seconds * 2, args.sims, args.fast_sims, 1024, zsaz,
                                             cpu_threads=0 if args.no_cpu_backend else max(cores, min(threads)), torch_threads=args.torch_threads)  # fmt: skip
    out["recommendation"] = recommend(out["train"], out["infer"], out["selfplay"], device)
    path = args.out or ROOT / "runs" / "az-gpu" / f"bench-{socket.gethostname()}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print("\nRecommendation:")
    for line in out["recommendation"]["summary"]:
        print(f"  - {line}")
    if "campaign_flags" in out["recommendation"]:
        print(f"  campaign flags: {out['recommendation']['campaign_flags']}")
    print(f"(full results: {path})")


if __name__ == "__main__":
    main()
