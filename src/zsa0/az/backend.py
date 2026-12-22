"""Self-play backends and machine resources of the AlphaZero campaign (`zsa0.az.campaign`).

**Self-play backend** (`SelfPlayConfig.backend`; run-time override
`campaign run --selfplay-backend`):

* `rust`: the CPU generator `zs-az-selfplay`, the bot's Rust kernels on each of
  `SelfPlayConfig.threads` game threads.
* `torch`: batched self-play (`python -m zsa0.az.gpu selfplay`, a child process). The
  `SelfPlayConfig.game_threads` game threads run the same Rust self-play code inside the `zsaz`
  extension, which the campaign builds from the current source first (`zsaz_library`). Their
  network evaluations are pooled across games and run by the PyTorch batcher on
  `SelfPlayConfig.device`: CUDA when available, else the CPU (a plumbing check, several times
  slower than `rust` there).
* `auto` (the default): `torch` when CUDA is available and the `zsaz` build has batched
  self-play, else `rust`.

Teacher data has no network and always uses the CPU generator. Both backends run the same games
from the same seeds with the same code and shard format, so a campaign can switch backend, or
machine, between steps. PyTorch rounds differently from the Rust kernels, which now and then
tips a near-tie in a search; that game then continues differently (docs/GPU.md).

**Machine resources**: a thread or job count of 0 in the campaign config means "from this
machine's cores": generator threads = cores (`threads_or_cores`), torch game threads = 4 x cores
(`game_threads`), both at most `MAX_GAME_THREADS`, arena jobs = cores / 2 for gates and cores - 1 for evaluations
(`arena_jobs`).
The `gpu` preset uses 0 throughout; `smoke` and `default` keep their fixed counts. The replay
window is limited by the free memory (`samples_that_fit`).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Iterable, Optional

from loguru import logger

from zsa0.az.config import REPO_ROOT, RUST_DIR, CampaignConfig, NetConfig, SelfPlayConfig

BACKENDS = ("auto", "rust", "torch")
# `SelfPlayConfig` fields of the campaign and the batcher, not of `zsbot_az::selfplay::GenConfig`:
# kept out of `generator.json`.
BATCHER_FIELDS = frozenset({"backend", "device", "amp", "max_batch", "game_threads"})
# `zsbot_az::selfplay::MAX_THREADS`: the generator starts no more threads than this.
MAX_GAME_THREADS = 256
ZSAZ_TARGET_DIR = RUST_DIR / "target-gpu"
SISTER_LIB = RUST_DIR / "crates" / "zsbot_sister" / "src" / "lib.rs"


# -- machine resources
def cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        return os.cpu_count() or 4


def threads_or_cores(n: int) -> int:
    """`n`, or all cores for 0, at most `MAX_GAME_THREADS`."""
    return min(MAX_GAME_THREADS, n if n > 0 else cpu_count())


def game_threads(n: int) -> int:
    """Game threads of the torch backend: `n`, or 4 x the cores for 0, at most
    `MAX_GAME_THREADS`. A game thread computes for about 0.2 ms per simulation (tiny net) and
    then sleeps until its evaluation returns, so it takes several threads per core to keep the
    cores busy. The factor is an estimate, never measured on a GPU: `scripts/gpu/bench.py`
    finds the best count for a machine."""
    return min(MAX_GAME_THREADS, n if n > 0 else 4 * cpu_count())


def arena_jobs(n: int, games: int, searching: int) -> int:
    """Parallel arena games: `n`, or for 0 what keeps the cores busy, at most `games`. The arena
    runs the seats of a game in parallel, `searching` of which are searching bots: one in an
    evaluation (cores - 1 games), all four in a gate (half as many games as cores)."""
    cores = cpu_count()
    return n if n > 0 else max(1, min(games, cores - 1 if searching == 1 else cores // 2))


def available_memory() -> Optional[int]:
    """`MemAvailable` in bytes (None where /proc/meminfo does not exist)."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def samples_that_fit(net: NetConfig, available: Optional[int]) -> Optional[int]:
    """How many training samples can be loaded into `available` bytes. A sample is two bytes per
    input value plus 62 bytes of targets, and `shards.load_dirs` holds every array twice while
    it joins the shards; a fifth of the memory stays free. None: unknown, no limit."""
    if available is None:
        return None
    sample = 2 * (net.planes * net.side * net.side + net.scalars) + 62
    return int(0.8 * available / (2 * sample))


# -- the Rust port of sisterbottina
def has_sister_port(lib: Path = SISTER_LIB) -> bool:
    """Whether `rust/crates/zsbot_sister` is the port of sisterbottina. The repository only has
    a placeholder without `register`, which `zsbot_az` cannot be built against with its
    `sister` feature."""
    try:
        return "pub fn register" in lib.read_text()
    except OSError:
        return False


def build_features(cfg: CampaignConfig, sister: Optional[bool] = None) -> list[str]:
    """`cfg.cargo_features` without `sister` when the port is missing and the campaign does not
    play it; an error naming the ways out when it does."""
    if "sister" not in cfg.cargo_features or (has_sister_port() if sister is None else sister):
        return list(cfg.cargo_features)
    specs = [cfg.teacher.spec if cfg.teacher else "", cfg.eval.opponent if cfg.eval.games else "", *cfg.selfplay.opponents]
    if any("sister-rs" in s for s in specs):
        raise RuntimeError(
            "this campaign plays builtin:sister-rs, but rust/crates/zsbot_sister is only the placeholder of the "
            "public repository. Copy that directory from the machine that has the port, or start a new campaign "
            "with --no-sister (greedy teacher and evaluation opponent); see docs/GPU.md, 'The checkout'"
        )
    logger.info("no sisterbottina port in this checkout: building without the `sister` feature")
    return [f for f in cfg.cargo_features if f != "sister"]


# -- the self-play backend
def zsaz_library(features: Iterable[str] = (), jobs: int = 4) -> Path:
    """The `zsaz` library batched self-play loads: `$ZSAZ_LIB` when set, else built now from
    the current source into `rust/target-gpu` (about a second when up to date), with the
    campaign's `zsbot_az` features so that the same opponents are available. Building every
    time, as `campaign.ensure_built` does for the binaries, keeps batched self-play on the same
    code as the arena; a `maturin develop` copy in the venv may be older. If the build fails
    while a library exists, that one is used and a warning says so."""
    env_lib = os.environ.get("ZSAZ_LIB")
    if env_lib:
        p = Path(env_lib)
        return p / "libzsaz.so" if p.is_dir() else p
    lib = ZSAZ_TARGET_DIR / "release" / "libzsaz.so"
    env = dict(os.environ, CARGO_TARGET_DIR=str(ZSAZ_TARGET_DIR), PYO3_PYTHON=sys.executable)
    feats = ",".join(["extension-module", *(f"zsbot_az/{f}" for f in features)])
    cmd = ["cargo", "build", "--release", "-p", "zsbot_az_py", "--features", feats, "-j", str(jobs)]
    logger.info("building the zsaz extension into {} ({})", ZSAZ_TARGET_DIR, " ".join(cmd[2:]))
    try:
        subprocess.run(cmd, cwd=RUST_DIR, env=env, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        if not lib.exists():
            raise RuntimeError(f"cannot build the zsaz extension: {e}") from e
        logger.warning("zsaz build failed ({}); using the existing {}", e, lib)
    return lib


def resolve_backend(sp: SelfPlayConfig, features: Iterable[str] = ()) -> tuple[str, str]:
    """`(backend, reason)`: which self-play backend `sp.backend` means on this machine. `auto`
    falls back to `rust`; `torch` raises when batched self-play is unavailable. For `torch`
    this builds the extension and points `$ZSAZ_LIB` at it, for the self-play child."""
    if sp.backend not in BACKENDS:
        raise ValueError(f"self-play backend {sp.backend!r}: use one of {', '.join(BACKENDS)}")
    if sp.backend == "rust":
        return "rust", "configured"
    if sp.backend == "auto":
        if sp.device == "cpu":
            return "rust", "auto: selfplay.device is cpu"
        import torch

        if not torch.cuda.is_available():
            return "rust", "auto: no CUDA device"
    try:
        lib = zsaz_library(features)
        os.environ["ZSAZ_LIB"] = str(lib)
        from zsa0.az.gpu import load_zsaz

        has = bool(load_zsaz().HAS_SELFPLAY)
        why = f"device {sp.device}, {lib}" if has else f"{lib} has no batched self-play (zsbot_az lacks selfplay::run_with)"
    except (ImportError, OSError, RuntimeError) as e:
        has, why = False, f"zsaz unavailable: {e}"
    if has:
        return "torch", why
    if sp.backend == "torch":
        raise RuntimeError(f"self-play backend torch: {why}")
    logger.warning("a CUDA device is available but batched self-play is not ({}); using the CPU generator", why)
    return "rust", f"auto: {why}"


def run_child(cmd: list[str], env: dict, cwd: Path, log) -> str:
    """Runs `cmd` with stdout captured and stderr to `log`, and returns stdout. If this process is
    interrupted (Ctrl-C, or `kill PID` under `stop_on_signals`), the child gets SIGINT as well,
    unless the terminal's Ctrl-C already stopped it, and up to 120 s to stop cleanly before it
    is killed."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True, env=env, cwd=cwd)
    try:
        out, _ = proc.communicate()
    except BaseException:
        for sig, wait in ((None, 2.0), (signal.SIGINT, 120.0), (signal.SIGKILL, None)):
            if proc.poll() is not None:
                break
            if sig is not None:
                proc.send_signal(sig)
            try:
                proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                pass
        raise
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, out)
    return out


def stop_on_signals() -> None:
    """Makes SIGINT and SIGTERM raise KeyboardInterrupt. SIGTERM (`kill PID`) would otherwise end
    this process and leave the self-play child running. SIGINT is ignored in a job that a
    script or `ssh host 'cmd &'` started in the background, and so by its children, unless a
    handler is set. Main thread only."""

    def stop(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, stop)


def generate_torch(out: Path, gen_cfg: dict, sp: SelfPlayConfig) -> dict:
    """Self-play with the torch backend into `out`. `gen_cfg` is the generator config, as for the
    CPU generator; its `threads` become `game_threads(sp.game_threads)`. Returns the summary
    line of `zs-az-selfplay` plus `backend` and the batcher report. Progress goes to
    `out/batched.log`."""
    gen_cfg = dict(gen_cfg, threads=game_threads(sp.game_threads))
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "generator.json"
    cfg_path.write_text(json.dumps(gen_cfg, indent=2))
    cmd = [sys.executable, "-m", "zsa0.az.gpu", "selfplay", "--config", str(cfg_path), "--out", str(out),
           "--device", sp.device, "--max-batch", str(sp.max_batch), "--amp", sp.amp]  # fmt: skip
    env = dict(os.environ)
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()  # training ran in this process: leave the GPU memory to the child
    log_path = out / "batched.log"
    logger.info("torch self-play: {} game threads, device {}; progress in {}", gen_cfg["threads"], sp.device, log_path)
    with log_path.open("a") as log:
        try:
            stdout = run_child(cmd, env, REPO_ROOT, log)
        except subprocess.CalledProcessError as e:
            tail = "\n".join(log_path.read_text().splitlines()[-15:])
            raise RuntimeError(f"batched self-play failed (exit {e.returncode}); the end of {log_path}:\n{tail}") from e
    lines = [line for line in stdout.splitlines() if line.startswith("{")]
    return json.loads(lines[-1]) if lines else {}
