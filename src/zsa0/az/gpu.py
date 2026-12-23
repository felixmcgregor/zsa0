"""Batched network evaluation for self-play, on a GPU when there is one.

The CPU generator (`zs-az-selfplay`) evaluates one state (4 animals) per search simulation on
each game thread with the Rust kernels; a GPU is useless at batch 4. Here the game threads stay
in Rust (the `zsaz` extension, `rust/crates/zsbot_az_py`): each encodes its state exactly as
`NetEvaluator` does, queues it and blocks; this module's `Batcher` takes everything queued (up
to `max_batch` rows), runs the PyTorch model once and hands the raw outputs back, and the game
thread turns them into priors and values exactly as `NetEvaluator` does. Only where the network runs
changes. The competition bot keeps its CPU inference.

```
python -m zsa0.az.gpu info                                     # device, GPU, zsaz build
python -m zsa0.az.gpu selfplay --config GEN.json --out DIR     # batched zs-az-selfplay
python -m zsa0.az.gpu parity --model NET.safetensors           # batched vs Rust CPU outputs
python -m zsa0.az.gpu bench-search --model NET --threads 8     # self-play throughput
```

Model files: an exported net (`net.safetensors`, `best.safetensors`; batch norm folded) or a
training checkpoint (`ckpt.pt`). Batch norm is fused into the convolutions (`fuse_conv_bn_eval`)
and the model runs under `torch.inference_mode`, with autocast on CUDA (bf16 where supported,
else fp16; `--amp off` for fp32) from pinned host buffers with non-blocking copies; on the CPU
it runs in fp32 and matches the Rust net to within 5e-6 (`parity`).

The `zsaz` module is loaded from `$ZSAZ_LIB` if set, else imported if installed
(`maturin develop`), else loaded from `rust/target-gpu/release/libzsaz.so`; docs/GPU.md has the
build commands.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import typer
from torch import nn

from zsa0.az.config import N_ACTIONS, N_AUX, N_VALUE, RUST_DIR, NetConfig
from zsa0.az.model import AzNet

OUT_WIDTH = N_ACTIONS + N_VALUE + N_AUX
ZSAZ_DIRS = (RUST_DIR / "target-gpu" / "release",)
BUILD_HINT = (
    "build it: cd rust && PYO3_PYTHON=$PWD/../.venv/bin/python "
    "CARGO_TARGET_DIR=target-gpu cargo build --release -p zsbot_az_py --features extension-module"
)


class QueueShutdown(RuntimeError):
    """The evaluation queue was shut down while the batcher was serving it."""


def _submit(queue, ids: np.ndarray, out: np.ndarray) -> None:
    try:
        queue.submit(ids, out)
    except ValueError:
        if queue.is_shutdown:  # shut down since this batch was taken: its requests already failed
            raise QueueShutdown(str(queue.stats().get("shutdown"))) from None
        raise


def load_zsaz():
    """The `zsaz` extension: `$ZSAZ_LIB` (a `libzsaz.so` or its directory) if set, else the
    installed module (`maturin develop`), else `rust/target-gpu/release/libzsaz.so`."""
    if "zsaz" in sys.modules:
        return sys.modules["zsaz"]
    env = os.environ.get("ZSAZ_LIB")
    if env:
        p = Path(env)
        candidates = [p / "libzsaz.so" if p.is_dir() else p]
    else:
        try:
            import zsaz  # type: ignore[import-not-found]

            return zsaz
        except ImportError:
            pass
        candidates = [d / "libzsaz.so" for d in ZSAZ_DIRS]
    for path in candidates:
        if path.is_file():
            loader = importlib.machinery.ExtensionFileLoader("zsaz", str(path))
            spec = importlib.util.spec_from_file_location("zsaz", path, loader=loader)
            assert spec is not None
            try:
                module = importlib.util.module_from_spec(spec)
            except ImportError as e:
                raise ImportError(
                    f"{path} is not the zsaz Python module ({e}); {BUILD_HINT}"
                ) from e
            loader.exec_module(module)
            sys.modules["zsaz"] = module
            return module
    raise ImportError(f"zsaz extension not found (looked in {candidates}); {BUILD_HINT}")


def zsaz_available() -> bool:
    try:
        load_zsaz()
        return True
    except ImportError:
        return False


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def native_bf16(device: torch.device) -> bool:
    """bf16 in hardware (compute capability 8.0+, Ampere and newer). `torch.cuda.is_bf16_supported()`
    also says yes on older GPUs, where bf16 is emulated and slow."""
    return device.type == "cuda" and torch.cuda.get_device_properties(device).major >= 8


def amp_dtype(device: torch.device, amp: str = "auto") -> Optional[torch.dtype]:
    """Autocast dtype; None is full precision. `auto`: bf16 on GPUs with native bf16, else full
    precision. Before Ampere fp16 is only taken when asked for: on a GTX 1660 Ti (Turing, no tensor
    cores) it was slower than fp32 for every net and batch size measured, by 1.7-3.2x in training
    and 1.4-4.3x in inference (`runs/az-gpu/bench-gpu-train-infer.json`)."""
    if device.type != "cuda" or amp == "off":
        return None
    if amp == "bf16":
        return torch.bfloat16
    if amp == "fp16":
        return torch.float16
    if amp != "auto":
        raise ValueError(f"amp {amp!r}: use auto, bf16, fp16 or off")
    return torch.bfloat16 if native_bf16(device) else None


def fuse_bn(model: AzNet) -> AzNet:
    """Folds every eval-mode batch norm into its convolution (in place; the forward code of
    `model.py` is kept, the batch norms become identities)."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    model.eval()
    model.stem = fuse_conv_bn_eval(model.stem, model.stem_bn)
    model.stem_bn = nn.Identity()  # type: ignore[assignment]
    for b in model.blocks:
        b.conv1 = fuse_conv_bn_eval(b.conv1, b.bn1)  # type: ignore[union-attr]
        b.bn1 = nn.Identity()  # type: ignore[union-attr]
        b.conv2 = fuse_conv_bn_eval(b.conv2, b.bn2)  # type: ignore[union-attr]
        b.bn2 = nn.Identity()  # type: ignore[union-attr]
    return model


def load_model(path: Path | str, device: torch.device) -> tuple[AzNet, NetConfig]:
    """An exported net (`.safetensors`) or a training checkpoint (`.pt`), batch norm fused,
    in eval mode on `device`."""
    path = Path(path)
    if path.suffix == ".pt":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = AzNet(NetConfig.model_validate(ckpt["net"]))
        model.load_state_dict(ckpt["model"])
    else:
        from zsa0.az.export import load_exported

        model = load_exported(path)
    model = fuse_bn(model.eval()).to(device)
    return model, model.cfg


@dataclass
class _Slot:
    """Host (pinned on CUDA) and device buffers for one batch."""

    h_planes: torch.Tensor
    h_scalars: torch.Tensor
    h_out: torch.Tensor
    np_planes: np.ndarray
    np_scalars: np.ndarray
    np_out: np.ndarray
    d_planes: torch.Tensor
    d_scalars: torch.Tensor
    event: Any = None


def nvidia_smi_id(index: int) -> Optional[str]:
    """What `nvidia-smi -i` calls CUDA device `index`, or None when that is unclear. nvidia-smi
    numbers all GPUs by bus id; CUDA numbers the visible ones (`$CUDA_VISIBLE_DEVICES`), fastest
    first unless `CUDA_DEVICE_ORDER=PCI_BUS_ID`. Newer PyTorch knows the GPU's UUID."""
    uuid = getattr(torch.cuda.get_device_properties(index), "uuid", None)
    if uuid is not None:
        return f"GPU-{str(uuid).removeprefix('GPU-')}"
    visible = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
    name = visible[index] if index < len(visible) else str(index)
    if not name.isdigit() or os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
        return name
    try:
        gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return name if sum(line.startswith("GPU ") for line in gpus.splitlines()) == 1 else None


def _gpu_sampler(gpu: str, stop: threading.Event, samples: list) -> None:
    """Polls nvidia-smi for `gpu` every 2 s (utilisation %, memory MiB) until `stop`."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return
    query = [exe, "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-i", gpu]
    while not stop.wait(2.0):
        try:
            out = subprocess.run(query, capture_output=True, text=True, timeout=5).stdout.strip()
            util, mem = (float(x) for x in out.split(",")[:2])
            samples.append((util, mem))
        except (OSError, ValueError, subprocess.SubprocessError):
            return


class Batcher:
    """Serves a `zsaz` evaluation queue with the PyTorch model; see the module docs.

    `max_batch` rows per forward pass (a request is 4 rows). `pipeline`: overlap the next
    batch's collection with the current batch's GPU work (two buffer sets; off by default,
    measure it with `scripts/gpu/bench.py`)."""

    def __init__(
        self,
        model_path: Path | str,
        device: str = "auto",
        max_batch: int = 1024,
        amp: str = "auto",
        pipeline: bool = False,
        threads: Optional[int] = None,
        strict_fp32: bool = False,
    ):
        self.device = pick_device(device)
        # PyTorch's CPU thread pool: 1 by default. On CUDA it only spins next to the game threads;
        # on the CPU, batches of a few requests are latency-bound and a pool stalls on a busy
        # machine (tiny net, 2 game threads, load ~20 on 14 cores: 1 thread 1360 evals/s,
        # 4 threads 160 evals/s).
        torch.set_num_threads(threads or 1)
        if self.device.type == "cuda" and strict_fp32:
            # cuDNN convolutions use TF32 by default on Ampere and newer.
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        self.model_path = model_path
        self.model, self.cfg = load_model(model_path, self.device)
        self.amp = amp_dtype(self.device, amp)
        self.max_batch = max(4, int(max_batch))
        self.pipeline = pipeline
        self.slots = [self._slot() for _ in range(2 if pipeline else 1)]
        self.reset_stats()

    @property
    def plane_len(self) -> int:
        return self.cfg.planes * self.cfg.side * self.cfg.side

    def _slot(self) -> _Slot:
        cfg, b = self.cfg, self.max_batch
        cuda = self.device.type == "cuda"
        hp = torch.zeros((b, cfg.planes, cfg.side, cfg.side), dtype=torch.float32, pin_memory=cuda)
        hs = torch.zeros((b, cfg.scalars), dtype=torch.float32, pin_memory=cuda)
        ho = torch.zeros((b, OUT_WIDTH), dtype=torch.float32, pin_memory=cuda)
        dp = torch.empty_like(hp, device=self.device) if cuda else hp
        ds = torch.empty_like(hs, device=self.device) if cuda else hs
        ev = torch.cuda.Event() if cuda else None
        return _Slot(hp, hs, ho, hp.numpy(), hs.numpy(), ho.numpy(), dp, ds, ev)

    def reset_stats(self) -> None:
        self.batches = 0
        self.rows = 0
        self.hist: dict[int, int] = {}
        self.compute_s = 0.0
        self.wait_s = 0.0
        self.nonfinite = 0
        self.started = time.perf_counter()

    @torch.inference_mode()
    def _launch(self, slot: _Slot, n: int, amp: Optional[torch.dtype]) -> None:
        if self.device.type == "cuda":
            dp, ds = slot.d_planes[:n], slot.d_scalars[:n]
            dp.copy_(slot.h_planes[:n], non_blocking=True)
            ds.copy_(slot.h_scalars[:n], non_blocking=True)
        else:
            dp, ds = slot.h_planes[:n], slot.h_scalars[:n]
        with torch.autocast(device_type=self.device.type, dtype=amp or torch.float32, enabled=amp is not None):
            p, v, a = self.model(dp, ds)
        out = torch.cat([p, v, a], dim=1).float()
        slot.h_out[:n].copy_(out, non_blocking=self.device.type == "cuda")
        if slot.event is not None:
            slot.event.record()

    def _finish(self, slot: _Slot, n: int) -> np.ndarray:
        if slot.event is not None:
            slot.event.synchronize()
        out = slot.np_out[:n]
        if self.amp is not None and not np.isfinite(out).all():
            # Half-precision overflow: redo this batch in fp32.
            self.nonfinite += 1
            self._launch(slot, n, None)
            if slot.event is not None:
                slot.event.synchronize()
        if not np.isfinite(out).all():
            # The search would go on and play a whole generation of garbage.
            raise FloatingPointError(f"non-finite network outputs in fp32 from {self.model_path}")
        return out

    def forward_numpy(self, planes: np.ndarray, scalars: np.ndarray) -> np.ndarray:
        """Raw outputs `[n, 13]` for inputs `[n, P, S, S]`, `[n, F]` (in chunks of `max_batch`)."""
        n = scalars.shape[0]
        out = np.empty((n, OUT_WIDTH), dtype=np.float32)
        slot = self.slots[0]
        for i in range(0, n, self.max_batch):
            k = min(self.max_batch, n - i)
            slot.np_planes[:k] = planes[i : i + k]
            slot.np_scalars[:k] = scalars[i : i + k]
            self._launch(slot, k, self.amp)
            out[i : i + k] = self._finish(slot, k)
        return out

    def serve(
        self,
        queue,
        timeout_us: int = 2000,
        min_rows: int = 1,
        progress: Optional[Callable[[dict], None]] = None,
        every_s: float = 10.0,
    ) -> dict:
        """Serves `queue` until it is finished. Any exception (Ctrl-C included) shuts the queue
        down, so every game thread aborts, and propagates."""
        if queue.plane_len != self.plane_len:
            raise ValueError(f"queue expects {queue.plane_len} plane floats per row, the model {self.plane_len}")
        slots = self.slots
        pending: Optional[tuple[_Slot, np.ndarray, int]] = None
        k = 0
        next_report = time.perf_counter() + every_s
        gpu_samples: list = []
        stop_sampler = threading.Event()
        if self.device.type == "cuda":
            idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
            gpu = nvidia_smi_id(idx)
            if gpu is not None:
                threading.Thread(target=_gpu_sampler, args=(gpu, stop_sampler, gpu_samples), daemon=True).start()
        try:
            while True:
                slot = slots[k % len(slots)]
                t0 = time.perf_counter()
                # With a batch in flight, only take what is already queued.
                wait = 0 if pending is not None else timeout_us
                ids, rows, n, status = queue.next_batch_into(slot.np_planes, slot.np_scalars, wait, min_rows)
                t1 = time.perf_counter()
                self.wait_s += t1 - t0
                if pending is not None:
                    pslot, pids, pn = pending
                    _submit(queue, pids, self._finish(pslot, pn))
                    pending = None
                if n:
                    self._launch(slot, n, self.amp)
                    if len(slots) > 1:
                        pending = (slot, ids, n)
                        k += 1
                    else:
                        _submit(queue, ids, self._finish(slot, n))
                    self.batches += 1
                    self.rows += n
                    bucket = 1 << (n.bit_length() - 1)
                    self.hist[bucket] = self.hist.get(bucket, 0) + 1
                    self.compute_s += time.perf_counter() - t1
                elif status == "finished":
                    break
                elif status == "shutdown":
                    raise QueueShutdown(str(queue.stats().get("shutdown")))
                if progress is not None and time.perf_counter() >= next_report:
                    next_report += every_s
                    progress(self.report(queue, gpu_samples))
        except BaseException as e:
            queue.shutdown(f"batcher stopped: {type(e).__name__}: {e}")
            raise
        finally:
            stop_sampler.set()
        return self.report(queue, gpu_samples)

    def report(self, queue=None, gpu_samples: Optional[list] = None) -> dict:
        wall = time.perf_counter() - self.started
        rep: dict[str, Any] = {
            "device": str(self.device),
            "amp": str(self.amp).replace("torch.", "") if self.amp else "fp32",
            "batches": self.batches,
            "rows": self.rows,
            "evals_per_s": self.rows / max(wall, 1e-9),
            "mean_batch_rows": self.rows / max(self.batches, 1),
            "batch_hist": {str(k): v for k, v in sorted(self.hist.items())},
            "busy_share": self.compute_s / max(wall, 1e-9),
            "wait_share": self.wait_s / max(wall, 1e-9),
            "nonfinite_batches": self.nonfinite,
            "wall_s": wall,
        }
        if queue is not None:
            st = queue.stats()
            rep["producer_wait_s"] = st["producer_wait_s"]
            rep["producers"] = st["producers"]
        if gpu_samples:
            util = [u for u, _ in gpu_samples]
            rep["gpu_util_mean"] = sum(util) / len(util)
            rep["gpu_util_max"] = max(util)
            rep["gpu_mem_mib_max"] = max(m for _, m in gpu_samples)
        if self.device.type == "cuda":
            rep["torch_max_mem_mib"] = torch.cuda.max_memory_allocated(self.device) / 2**20
        rep["hint"] = hint(rep)
        return rep


def hint(rep: dict) -> str:
    """One line on where the bottleneck is, from a `Batcher.report`."""
    busy, mean = rep.get("busy_share", 0.0), rep.get("mean_batch_rows", 0.0)
    if rep.get("batches", 0) == 0:
        return "no batches served"
    if busy > 0.85:
        return "batcher saturated (evaluation-bound): larger --max-batch, AMP, or a smaller net"
    if mean < 32:
        return "small batches, batcher mostly idle (CPU-bound game threads): more --threads if cores are free"
    return "balanced: game threads keep the batcher fed"


def run_driver(driver, batcher: Optional[Batcher], log=None, every_s: float = 10.0, **serve_kw) -> tuple[Any, Optional[dict]]:
    """Serves `driver.queue` with `batcher` (or just waits for a CPU-backend driver) and
    returns `(driver result, batcher report)`. On any exception the driver is shut down."""

    def show(rep: dict) -> None:
        if log is not None:
            p = driver.progress()
            keys = ("elapsed_s", "games", "ticks", "sims_per_s", "ticks_per_s")  # self-play has the first two
            states = p["queue"]["requests"] / max(p["elapsed_s"], 1e-9)  # one request per simulated state
            log(json.dumps({"progress": {**{k: p[k] for k in keys if k in p}, "states_per_s": states},
                            "batcher": {k: rep.get(k) for k in ("evals_per_s", "mean_batch_rows", "busy_share", "gpu_util_mean")}}))  # fmt: skip

    report = None
    try:
        if driver.queue is not None:
            if batcher is None:
                raise ValueError("this driver needs a batcher")
            report = batcher.serve(driver.queue, progress=show, every_s=every_s, **serve_kw)
        result = driver.join()
    except BaseException:
        driver.shutdown("interrupted")
        try:
            driver.join()
        except BaseException:  # noqa: BLE001 - the original exception matters
            pass
        raise
    return result, report


def selfplay_summary(games: list[dict], seconds: float) -> dict:
    """The summary line `zs-az-selfplay` prints (same keys), from the game summaries."""
    ticks = sum(g["ticks"] for g in games)
    searches = sum(g["searches"] for g in games)
    return {
        "games": len(games),
        "samples": sum(g["samples"] for g in games),
        "policy_samples": sum(g["policy_samples"] for g in games),
        "ticks": ticks,
        "seconds": seconds,
        "ticks_per_s": ticks / max(seconds, 1e-9),
        "games_per_hour": len(games) * 3600.0 / max(seconds, 1e-9),
        "sims_per_search": sum(g["sims"] for g in games) / max(searches, 1),
        "mean_depth": sum(g["mean_depth"] for g in games) / max(len(games), 1),
    }


def batched_selfplay(gen_cfg: dict, out: Path, device: str = "auto", max_batch: int = 1024, amp: str = "auto",
                     pipeline: bool = False, timeout_us: int = 2000, min_rows: int = 1, torch_threads: Optional[int] = None,
                     log=None) -> dict:  # fmt: skip
    """Runs the self-play generator with batched evaluation; returns the `zs-az-selfplay`
    summary plus `backend`, `batcher`. Shards and `games.jsonl` are the CPU generator's."""
    zsaz = load_zsaz()
    if not zsaz.HAS_SELFPLAY:
        raise RuntimeError("this zsaz build has no batched self-play (zsbot_az lacks the run_with hook; docs/GPU.md)")
    if not gen_cfg.get("model"):
        raise ValueError("batched self-play needs gen_cfg['model']")
    out.mkdir(parents=True, exist_ok=True)
    batcher = Batcher(gen_cfg["model"], device=device, max_batch=max_batch, amp=amp, pipeline=pipeline, threads=torch_threads)
    t0 = time.time()
    driver = zsaz.selfplay(json.dumps(gen_cfg), str(out))
    games, report = run_driver(driver, batcher, log=log, timeout_us=timeout_us, min_rows=min_rows)
    summary = selfplay_summary(games, time.time() - t0)
    summary["backend"] = "torch"
    summary["batcher"] = report
    return summary


app = typer.Typer(add_completion=False, help=__doc__.split("\n\n")[0] if __doc__ else None)


def _log(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


@app.command()
def info() -> None:
    """Device, GPU, torch/CUDA versions and the zsaz build."""
    rep: dict[str, Any] = {"torch": torch.__version__, "cuda_build": torch.version.cuda,
                           "cuda_available": torch.cuda.is_available(), "python": sys.version.split()[0]}  # fmt: skip
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        rep.update(gpu=p.name, vram_gib=round(p.total_memory / 2**30, 1), capability=f"{p.major}.{p.minor}",
                   bf16=native_bf16(torch.device("cuda", 0)), gpus=torch.cuda.device_count())  # fmt: skip
    try:
        z = load_zsaz()
        rep["zsaz"] = {"file": getattr(z, "__file__", None), "has_selfplay": z.HAS_SELFPLAY}
    except ImportError as e:
        rep["zsaz"] = {"error": str(e)}
    print(json.dumps(rep, indent=2))


@app.command()
def selfplay(
    config: Path = typer.Option(..., help="GenConfig JSON (as for zs-az-selfplay --config)."),
    out: Path = typer.Option(..., help="Shard directory."),
    threads: Optional[int] = typer.Option(None, help="Game threads (overrides the config)."),
    device: str = typer.Option("auto"),
    max_batch: int = typer.Option(1024, help="Rows per forward pass (4 per request)."),
    amp: str = typer.Option("auto", help="auto | bf16 | fp16 | off (CUDA only)."),
    pipeline: bool = typer.Option(False, help="Overlap batch collection with GPU work."),
    timeout_us: int = typer.Option(2000),
    min_rows: int = typer.Option(1),
    torch_threads: Optional[int] = typer.Option(None, help="PyTorch CPU threads (default 1)."),
) -> None:
    """Batched `zs-az-selfplay`: same shard format, same summary line on stdout."""
    from zsa0.az.backend import stop_on_signals

    stop_on_signals()
    gen = json.loads(config.read_text())
    if threads is not None:
        gen["threads"] = threads
    summary = batched_selfplay(gen, out, device=device, max_batch=max_batch, amp=amp, pipeline=pipeline,
                               timeout_us=timeout_us, min_rows=min_rows, torch_threads=torch_threads, log=_log)  # fmt: skip
    _log(json.dumps({"batcher": summary["batcher"]}))
    print(json.dumps(summary), flush=True)


@app.command()
def parity(
    model: Path = typer.Option(..., help="Exported net (.safetensors)."),
    device: str = typer.Option("cpu"),
    amp: str = typer.Option("off"),
    games: int = typer.Option(2),
    every: int = typer.Option(20),
    max_ticks: int = typer.Option(400),
    threads: int = typer.Option(2),
    search_sims: int = typer.Option(32),
    torch_threads: Optional[int] = typer.Option(None),
    tol: Optional[float] = typer.Option(None, help="fp32: max raw-output difference (default 1e-4); AMP: max prior/value difference (5e-2)."),
) -> None:
    """BatchedEvaluator + this batcher vs the Rust CPU NetEvaluator on the same states."""
    zsaz = load_zsaz()
    batcher = Batcher(model, device=device, amp=amp, max_batch=256, strict_fp32=True, threads=torch_threads)
    driver = zsaz.parity_run(str(model), games=games, every=every, max_ticks=max_ticks, threads=threads, search_sims=search_sims)
    result, report = run_driver(driver, batcher)
    result["device"], result["amp"] = str(batcher.device), report["amp"] if report else "?"
    if batcher.amp is None:  # fp32: the raw outputs agree to float rounding
        result["tol"] = tol if tol is not None else 1e-4
        result["ok"] = result["max_abs_logit_diff"] <= result["tol"]
    else:  # half precision: what the search uses (priors, values) agrees to ~1e-2
        result["tol"] = tol if tol is not None else 5e-2
        result["ok"] = max(result["max_abs_prior_diff"], result["max_abs_value_diff"]) <= result["tol"]
    print(json.dumps(result, indent=2))
    raise typer.Exit(0 if result["ok"] else 1)


@app.command("bench-search")
def bench_search(
    model: Path = typer.Option(...),
    threads: int = typer.Option(4),
    seconds: float = typer.Option(10.0),
    sims: int = typer.Option(64),
    fast_sims: int = typer.Option(16),
    backend: str = typer.Option("batched", help="batched | cpu (Rust kernels on each game thread)."),
    device: str = typer.Option("auto"),
    max_batch: int = typer.Option(1024),
    amp: str = typer.Option("auto"),
    pipeline: bool = typer.Option(False),
    torch_threads: Optional[int] = typer.Option(None),
) -> None:
    """Self-play throughput (searches as in self-play, no recording)."""
    zsaz = load_zsaz()
    batcher = (Batcher(model, device=device, max_batch=max_batch, amp=amp, pipeline=pipeline, threads=torch_threads)
               if backend == "batched" else None)  # fmt: skip
    driver = zsaz.search_bench(str(model), threads=threads, seconds=seconds, sims=sims, fast_sims=fast_sims, backend=backend)
    result, report = run_driver(driver, batcher, log=_log)
    result["batcher"] = report
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    app()
