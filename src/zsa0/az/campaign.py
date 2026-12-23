"""The AlphaZero generation loop, one command, resumable.

```
python -m zsa0.az.campaign run --name NAME [--preset smoke|default|gpu] [--config FILE.json]
python -m zsa0.az.campaign status --name NAME
```

Everything goes to `runs/az/<name>/`:

* `config.json` (the `CampaignConfig`, written once; `--config` / `--preset` only apply to a new
  campaign), `state.json` (completed steps, current best), `metrics.jsonl` (one line per step
  with its numbers), `campaign.log`;
* `data/teacher/`, `data/gen001/`, ...: shards (`zs-az-selfplay`, one file per game);
* `gen000/` (behaviour cloning), `gen001/`, ...: `ckpt.pt`, `net.safetensors`, `train.jsonl`;
* `gates/genNNN/`, `evals/genNNN/`: arena results; `best.safetensors`: the current best net;
* `lock`: held by the `run` that works on the campaign (`lock_campaign`).

Steps: teacher data -> train generation 0 on it (behaviour cloning) -> for each generation:
self-play with the best net -> train (initialised from the previous generation, on the replay
window: the last `window` self-play generations plus the teacher data capped at a decaying share,
`Campaign.train_config`) -> gate the new net against the best in the arena (two seats each,
rotated, fresh seeds per generation, `--timing fixed`, fixed simulations per move) -> promote if
the one-sided lower confidence bound of the per-game placement-utility difference beats
`gate.threshold` (`gate_decision`). Every step records its completion in `state.json` and is
skipped when the campaign is run again; the generator skips games whose shard exists, so an
interrupted step resumes where it stopped.

Self-play runs on the CPU generator or, on a machine with a CUDA GPU, with its network
evaluations batched in PyTorch (`SelfPlayConfig.backend`, `zsa0.az.backend`; docs/GPU.md).
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from statistics import NormalDist
from typing import IO, Optional

import typer
from loguru import logger

from zsa0.az import backend
from zsa0.az.config import (
    DEFAULT_TARGET_DIR,
    PLACEMENT_UTILITY,
    PRESETS,
    REPO_ROOT,
    RUNS_DIR,
    RUST_DIR,
    CampaignConfig,
    GateConfig,
    SelfPlayConfig,
    TrainConfig,
)

BINARIES = ("zs-az-selfplay", "zs-az-arena")

# Two-sided 95% Student-t quantiles for df = 1..30 (above: normal approximation).
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
         2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]  # fmt: skip


def t975(df: int) -> float:
    if df <= 0:
        return float("inf")
    return _T975[df - 1] if df <= len(_T975) else 1.96


def t_quantile(p: float, df: int) -> float:
    """Student-t quantile: exact for df 1 and 2, else the Cornish-Fisher expansion around the
    normal quantile (Abramowitz & Stegun 26.7.5; within 1e-3 of the exact value for df >= 3 at
    p = 0.95 and df >= 4 at p = 0.975)."""
    if df <= 0:
        return float("inf")
    if df == 1:
        return math.tan(math.pi * (p - 0.5))
    if df == 2:
        a = 2.0 * p - 1.0
        return a * math.sqrt(2.0 / (1.0 - a * a))
    z = NormalDist().inv_cdf(p)
    g1 = (z**3 + z) / 4
    g2 = (5 * z**5 + 16 * z**3 + 3 * z) / 96
    g3 = (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    g4 = (79 * z**9 + 776 * z**7 + 1482 * z**5 - 1920 * z**3 - 945 * z) / 92160
    return z + g1 / df + g2 / df**2 + g3 / df**3 + g4 / df**4


def gate_decision(cmp: dict, gate: GateConfig) -> tuple[bool, float]:
    """`(promote, lower bound)`: promote when the one-sided `gate.confidence` lower bound of the
    mean per-game difference (`compare` output: n, mean, sd) exceeds `gate.threshold`.

    Promoting on the point estimate (the earlier rule) let an equally strong net through about
    45% of the time with 8-24 games, and a net 0.1 utility worse ~20% of the time (review
    finding, `tests/zsa0_tests/az/review_ml/gate_test.py`)."""
    n = int(cmp.get("n", 0))
    if n < 2:
        return False, float("-inf")
    lcb = cmp["mean"] - t_quantile(gate.confidence, n - 1) * cmp.get("sd", 0.0) / math.sqrt(n)
    return bool(lcb > gate.threshold), lcb


def mean_ci(xs: list[float]) -> dict:
    n = len(xs)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    m = sum(xs) / n
    if n == 1:
        return {"n": 1, "mean": m, "lo": float("-inf"), "hi": float("inf")}
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = t975(n - 1) * sd / math.sqrt(n)
    return {"n": n, "mean": m, "lo": m - h, "hi": m + h, "sd": sd}


def env_threads() -> dict[str, str]:
    env = dict(os.environ)
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        env[k] = "4"
    return env


def ensure_built(target_dir: Path, features: tuple[str, ...] | list[str] = ()) -> None:
    """`cargo build` of the campaign's binaries (a no-op of about a second when they are up to
    date). Builds every time: an earlier version only built when the binaries were missing, so
    a campaign silently kept running old binaries after a source change. If the build fails
    while binaries exist, the campaign continues with them and says so."""
    have = all((target_dir / "release" / b).exists() for b in BINARIES)
    env = env_threads()
    env["CARGO_TARGET_DIR"] = str(target_dir)
    cmd = ["cargo", "build", "--release", "-p", "zsbot_az", "-j", "4"]
    if features:
        cmd += ["--features", ",".join(features)]
    logger.info("building zsbot_az into {} ({})", target_dir, " ".join(cmd[2:]))
    try:
        subprocess.run(cmd, cwd=RUST_DIR, env=env, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        if not have:
            raise
        logger.warning("cargo build failed ({}); using the existing binaries", e)


def search_args(sp: SelfPlayConfig) -> str:
    """The `builtin:az` options that make gates and evaluations search like self-play."""
    return f"points={sp.points_w:g},place={sp.place_w:g},ptemp={sp.prior_temp:g},cpuct={sp.c_puct:g},fpu={sp.fpu:g},fpuv={sp.fpu_visits:g}"


def az_spec(model: Path, sims: int, extra: str = "") -> str:
    spec = f"builtin:az:model={model.resolve()},sims={sims}"
    return spec + ("," + extra if extra else "")


def run_arena(
    target_dir: Path,
    players: list[str],
    games: int,
    seed: int,
    out: Path,
    jobs: int,
    max_ticks: Optional[int],
) -> list[dict]:
    """Plays (or resumes nothing: reruns are skipped by the caller) and returns results.jsonl."""
    results = out / "results.jsonl"
    if results.exists() and sum(1 for _ in results.open()) >= games:
        return [json.loads(line) for line in results.open()]
    if out.exists():
        shutil.rmtree(out)
    cmd = [
        str(target_dir / "release" / "zs-az-arena"),
        "run",
        "--players",
        *players,
        "--games",
        str(games),
    ]
    cmd += [
        "--seed",
        str(seed),
        "--rotate-seats",
        "--timing",
        "fixed",
        "--jobs",
        str(jobs),
        "--out",
        str(out),
        "--quiet",
    ]
    if max_ticks:
        cmd += ["--max-ticks", str(max_ticks)]
    out.parent.mkdir(parents=True, exist_ok=True)
    with (out.parent / f"{out.name}.log").open("w") as log:
        subprocess.run(
            cmd,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env_threads(),
            cwd=RUST_DIR.parent,
        )
    return [json.loads(line) for line in results.open()]


def utility(placement: int) -> float:
    """Arena placements are 1-based."""
    return PLACEMENT_UTILITY[min(max(placement, 1), 4) - 1]


def compare(results: list[dict], is_a, is_b) -> dict:
    """Per-game mean placement utility of seats matching `is_a` minus those matching `is_b`,
    with a 95% t-interval over games; plus mean placements."""
    diffs, pa, pb = [], [], []
    for g in results:
        ua = [utility(s["placement"]) for s in g["seats"] if is_a(s["spec"])]
        ub = [utility(s["placement"]) for s in g["seats"] if is_b(s["spec"])]
        if ua and ub:
            diffs.append(sum(ua) / len(ua) - sum(ub) / len(ub))
        pa += [s["placement"] for s in g["seats"] if is_a(s["spec"])]
        pb += [s["placement"] for s in g["seats"] if is_b(s["spec"])]
    out = mean_ci(diffs)
    out["placement_a"] = sum(pa) / max(len(pa), 1)
    out["placement_b"] = sum(pb) / max(len(pb), 1)
    out["games"] = len(results)
    return out


def shard_totals(out: Path) -> dict:
    """Games and samples in a shard directory, those of interrupted runs included."""
    log = out / "games.jsonl"
    games = [json.loads(line) for line in log.open()] if log.exists() else []
    return {"total_games": len(games), "total_samples": sum(g["samples"] for g in games)}


def lock_campaign(name: str) -> IO[str]:
    """Takes the campaign's lock, or exits when another process holds it: two runs of the same
    campaign would write the same shards, checkpoints and `state.json`. The lock is released
    when the returned file is closed or the process ends, however it ends."""
    path = RUNS_DIR / name / "lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.seek(0)
        pid = f.read().strip() or "unknown"
        f.close()
        raise SystemExit(f"campaign {name} is already running (pid {pid})") from None
    f.truncate(0)
    f.write(f"{os.getpid()}\n")
    f.flush()
    return f


def resolve_target_dir(stored: str) -> Path:
    """`CampaignConfig.target_dir` in this checkout. An absolute path outside it comes from the
    checkout of another machine (configs used to store absolute paths): the default is used."""
    path = (REPO_ROOT / stored).resolve()
    if Path(stored).is_absolute() and not path.is_relative_to(REPO_ROOT):
        logger.warning("target_dir {} is outside this checkout: using {}", stored, DEFAULT_TARGET_DIR)
        return DEFAULT_TARGET_DIR
    return path


def games_in_progress(d: Path, done: list[str]) -> list[str]:
    """One line per started, unfinished game-generation step of the campaign in `d`."""
    lines = []
    for cfg_path in sorted((d / "data").glob("*/generator.json")):
        data = cfg_path.parent
        step = "teacher_data" if data.name == "teacher" else f"selfplay_{data.name}"
        if step not in done:
            games = shard_totals(data)["total_games"]
            lines.append(f"{step}: {games} of {json.loads(cfg_path.read_text())['games']} games")
    return lines


class Campaign:
    def __init__(self, name: str, cfg: Optional[CampaignConfig] = None):
        self.dir = RUNS_DIR / name
        self.dir.mkdir(parents=True, exist_ok=True)
        cfg_path = self.dir / "config.json"
        if cfg_path.exists():
            self.cfg = CampaignConfig.model_validate_json(cfg_path.read_text())
        else:
            self.cfg = cfg or CampaignConfig(name=name)
            self.cfg.name = name
            cfg_path.write_text(self.cfg.model_dump_json(indent=2))
        self.state_path = self.dir / "state.json"
        self.state = (
            json.loads(self.state_path.read_text())
            if self.state_path.exists()
            else {"done": [], "best": None}
        )
        self.target = resolve_target_dir(self.cfg.target_dir)
        self.features = list(self.cfg.cargo_features)  # what `run` builds with
        self._backend: Optional[str] = None
        logger.add(self.dir / "campaign.log", level="INFO")

    # -- bookkeeping
    def save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.replace(self.state_path)

    def done(self, step: str) -> bool:
        return step in self.state["done"]

    def finish(self, step: str, **metrics) -> None:
        rec = {"step": step, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **metrics}
        with (self.dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        self.state["done"].append(step)
        self.save()
        logger.info("{}: {}", step, json.dumps(metrics)[:2000])

    def gen_dir(self, g: int) -> Path:
        return self.dir / f"gen{g:03d}"

    def best(self) -> Path:
        return self.dir / self.state["best"]

    def promote(self, g: int) -> None:
        self.state["best"] = f"gen{g:03d}/net.safetensors"
        shutil.copyfile(self.best(), self.dir / "best.safetensors")

    # -- steps
    def selfplay_backend(self) -> str:
        """The self-play backend of this run (resolved once): `rust` or `torch`."""
        if self._backend is None:
            self._backend, why = backend.resolve_backend(self.cfg.selfplay, self.features)
            logger.info("self-play backend: {} ({})", self._backend, why)
        return self._backend

    def selfplay(self, out: Path, gen_cfg: dict) -> dict:
        """Self-play games into `out` with the chosen backend."""
        if self.selfplay_backend() == "rust":
            logger.info("rust self-play: {} generator threads", gen_cfg["threads"])
            return {**self.generate(out, gen_cfg), "backend": "rust"}
        summary = backend.generate_torch(out, gen_cfg, self.cfg.selfplay)
        return {**summary, **shard_totals(out)}

    def generate(self, out: Path, gen_cfg: dict) -> dict:
        out.mkdir(parents=True, exist_ok=True)
        cfg_path = out / "generator.json"
        cfg_path.write_text(json.dumps(gen_cfg, indent=2))
        cmd = [
            str(self.target / "release" / "zs-az-selfplay"),
            "--config",
            str(cfg_path),
            "--out",
            str(out),
        ]
        res = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            env=env_threads(),
            cwd=RUST_DIR.parent,
        )
        lines = [line for line in res.stdout.splitlines() if line.startswith("{")]
        summary = json.loads(lines[-1]) if lines else {}
        summary.update(shard_totals(out))
        return summary

    def window_dirs(self, g: int, max_samples: Optional[int] = None, fit: Optional[int] = None) -> list[Path]:
        """The replay window of generation `g`, oldest first. `max_samples` keeps the newest
        samples, so directories it would cut completely are left out: the same training set,
        without loading the rest of the window. `fit`: the samples that fit in memory
        (`backend.samples_that_fit`); older directories beyond it are dropped with a warning,
        the newest one never."""
        data = self.dir / "data"
        newest = [data / f"gen{k:03d}" for k in range(g, max(0, g - self.cfg.window), -1)]
        if self.cfg.teacher is not None and self.cfg.keep_teacher_data:
            newest.append(data / "teacher")
        dirs, samples = [], 0
        for d in (d for d in newest if d.exists()):
            if max_samples is not None and samples >= max_samples:
                if d.name == "teacher":
                    logger.info("self-play fills max_samples ({}): no teacher data in this generation", max_samples)
                break
            n = shard_totals(d)["total_samples"]
            if dirs and fit is not None and samples + n > fit:
                logger.warning("replay window cut before {}: only {} samples fit in memory", d.name, fit)
                break
            dirs.append(d)
            samples += n
        return dirs[::-1]

    def train_config(self, g: int) -> TrainConfig:
        """The training config of AlphaZero generation `g >= 1`: `cfg.train` with the teacher
        data capped at `teacher_share * teacher_share_decay ** (g - 1)` of the training set."""
        share = self.cfg.teacher_share * self.cfg.teacher_share_decay ** max(0, g - 1)
        return self.cfg.train.model_copy(update={"teacher_max_share": share})

    def train_gen(
        self, g: int, dirs: list[Path], init: Optional[Path], bootstrap: bool
    ) -> dict:
        from zsa0.az.train import train

        tcfg = self.cfg.bootstrap_train if bootstrap else self.train_config(g)
        out = self.gen_dir(g)
        if (out / "train.jsonl").exists():
            (
                out / "train.jsonl"
            ).unlink()  # a rerun of an interrupted phase starts it again
        return train(
            dirs,
            out,
            self.cfg.net,
            tcfg,
            init,
            log_extra={"generation": g, "campaign": self.cfg.name},
        )

    def gate(self, g: int) -> dict:
        gc = self.cfg.gate
        new, best = self.gen_dir(g) / "net.safetensors", self.best()
        names = {"new": str(new.relative_to(self.dir)), "best": str(best.relative_to(self.dir))}
        if gc.games <= 0:
            return {"promoted": True, "rule": "always", "games": 0, **names}
        # `sims > 0` is fixed work in the bot (no wall-clock limit), so with `--timing fixed`
        # the outcome does not depend on machine load. Fresh seeds every generation.
        extra = search_args(self.cfg.selfplay)
        a, b = az_spec(new, gc.sims, extra), az_spec(best, gc.sims, extra)
        seed = gc.seed + 1000 * g
        res = run_arena(
            self.target,
            [a, b, a, b],
            gc.games,
            seed,
            self.dir / "gates" / f"gen{g:03d}",
            backend.arena_jobs(gc.jobs, gc.games, searching=4),
            gc.max_ticks,
        )
        cmp = compare(
            res, lambda s: str(new.resolve()) in s, lambda s: str(best.resolve()) in s
        )
        promoted, lcb = gate_decision(cmp, gc)
        cmp.update(promoted=promoted, lcb=lcb, confidence=gc.confidence, seed=seed, **names)
        return cmp

    def evaluate(self, g: int) -> dict:
        ec = self.cfg.eval
        best = self.best()
        a = az_spec(best, ec.sims, search_args(self.cfg.selfplay))
        res = run_arena(self.target, [a, ec.opponent, ec.opponent, ec.opponent], ec.games, ec.seed,
                        self.dir / "evals" / f"gen{g:03d}", backend.arena_jobs(ec.jobs, ec.games, searching=1),
                        None)  # fmt: skip
        cmp = compare(
            res,
            lambda s: s.startswith("builtin:az"),
            lambda s: not s.startswith("builtin:az"),
        )
        cmp["model"] = str(best.relative_to(self.dir))
        return cmp

    def run(self) -> None:
        cfg = self.cfg
        self.features = backend.build_features(cfg)
        ensure_built(self.target, self.features)
        # Generation 0.
        if cfg.teacher is not None:
            if not self.done("teacher_data"):
                tc = cfg.teacher
                gen = {"games": tc.games, "threads": backend.threads_or_cores(tc.threads), "seed_base": tc.seed_base, "teacher": tc.spec,
                       "record_prob": tc.record_prob, "radius": cfg.net.radius}  # fmt: skip
                self.finish(
                    "teacher_data", **self.generate(self.dir / "data" / "teacher", gen)
                )
            if not self.done("train_gen000"):
                r = self.train_gen(
                    0, [self.dir / "data" / "teacher"], None, bootstrap=True
                )
                self.promote(0)
                self.finish(
                    "train_gen000",
                    **{k: v for k, v in r.items() if k != "train_running"},
                )
        elif not self.done("train_gen000"):
            # No teacher: generation 0 is a randomly initialised net.
            from zsa0.az.export import export_model
            from zsa0.az.model import AzNet

            self.gen_dir(0).mkdir(parents=True, exist_ok=True)
            export_model(AzNet(cfg.net).eval(), self.gen_dir(0) / "net.safetensors")
            self.promote(0)
            self.finish("train_gen000", random_init=True)
        if cfg.eval.games and not self.done("eval_gen000"):
            self.finish("eval_gen000", **self.evaluate(0))
        for g in range(1, cfg.generations + 1):
            sp = f"selfplay_gen{g:03d}"
            if not self.done(sp):
                gen = cfg.selfplay.model_dump(exclude=set(backend.BATCHER_FIELDS))
                gen.update(
                    {
                        "threads": backend.threads_or_cores(cfg.selfplay.threads),
                        "model": str(self.best().resolve()),
                        "seed_base": cfg.selfplay.seed_base + 10_000 * g,
                    }
                )
                summary = self.selfplay(self.dir / "data" / f"gen{g:03d}", gen)
                summary["model"] = self.state["best"]
                self.finish(sp, **summary)
            tr = f"train_gen{g:03d}"
            if not self.done(tr):
                init = self.gen_dir(g - 1) / "ckpt.pt"
                fit = backend.samples_that_fit(cfg.net, backend.available_memory())
                r = self.train_gen(
                    g,
                    self.window_dirs(g, cfg.train.max_samples, fit),
                    init if init.exists() else None,
                    bootstrap=False,
                )
                self.finish(tr, **{k: v for k, v in r.items() if k != "train_running"})
            gt = f"gate_gen{g:03d}"
            if not self.done(gt):
                r = self.gate(g)
                if r["promoted"]:
                    self.promote(g)
                self.finish(gt, **r)
            ev = f"eval_gen{g:03d}"
            if cfg.eval.games and not self.done(ev):
                self.finish(ev, **self.evaluate(g))
        logger.info("campaign {} complete; best = {}", cfg.name, self.state["best"])


app = typer.Typer(add_completion=False)


@app.command()
def run(
    name: str = typer.Option(..., help="Campaign name (directory under runs/az/)."),
    preset: str = typer.Option(
        "default", help="Config preset for a new campaign: " + ", ".join(PRESETS)
    ),
    config: Optional[Path] = typer.Option(
        None, help="CampaignConfig JSON for a new campaign."
    ),
    generations: Optional[int] = typer.Option(
        None, help="Raise the number of generations (resume and extend)."
    ),
    sister: bool = typer.Option(
        True, help="--no-sister: a new campaign uses builtin:greedy instead of builtin:sister-rs."
    ),
    selfplay_backend: Optional[str] = typer.Option(
        None, help="This run's self-play backend: " + " | ".join(backend.BACKENDS)
    ),
    game_threads: Optional[int] = typer.Option(
        None, help="This run's game threads of the torch backend."
    ),
    max_batch: Optional[int] = typer.Option(
        None, help="This run's rows per forward pass of the torch backend."
    ),
) -> None:
    """Runs (or resumes) a campaign. The self-play options change this run only, not
    `config.json`: they depend on the machine."""
    backend.stop_on_signals()
    if config is not None:
        cfg = CampaignConfig.model_validate_json(config.read_text())
    else:
        cfg = PRESETS[preset]()
    if not sister:
        if cfg.teacher is not None and "sister-rs" in cfg.teacher.spec:
            cfg.teacher.spec = "builtin:greedy"
        if "sister-rs" in cfg.eval.opponent:
            cfg.eval.opponent = "builtin:greedy"
    with lock_campaign(name):
        if not (RUNS_DIR / name / "config.json").exists():
            backend.build_features(cfg)  # raises before a config that cannot run here is stored
        c = Campaign(name, cfg)
        if generations is not None and generations != c.cfg.generations:
            c.cfg.generations = generations
            (c.dir / "config.json").write_text(c.cfg.model_dump_json(indent=2))
        options = {"backend": selfplay_backend, "game_threads": game_threads, "max_batch": max_batch}
        c.cfg.selfplay = c.cfg.selfplay.model_copy(update={k: v for k, v in options.items() if v is not None})
        c.run()


@app.command()
def status(name: str = typer.Option(...)) -> None:
    """Prints the completed steps and their metrics, the games of an unfinished step, and the end
    of the log."""
    d = RUNS_DIR / name
    if not (d / "config.json").exists():
        raise SystemExit(f"no campaign {name} in {RUNS_DIR}")
    state = {"done": [], "best": None}
    if (d / "state.json").exists():  # written when the first step finishes
        state = json.loads((d / "state.json").read_text())
        print(json.dumps(state, indent=2))
    else:
        print("no step finished yet")
    if (d / "metrics.jsonl").exists():
        for line in (d / "metrics.jsonl").open():
            rec = json.loads(line)
            keep = {
                k: rec[k]
                for k in (
                    "step",
                    "mean",
                    "lo",
                    "hi",
                    "lcb",
                    "promoted",
                    "games",
                    "total_samples",
                    "teacher_samples",
                    "backend",
                    "games_per_hour",
                    "device",
                    "steps_per_s",
                )
                if k in rec
            }
            if "holdout" in rec:
                keep["holdout"] = {
                    k: round(v, 4)
                    for k, v in rec["holdout"].items()
                    if isinstance(v, float)
                }
            print(json.dumps(keep))
    for line in games_in_progress(d, state["done"]):
        print(line)
    if (d / "campaign.log").exists():
        print("campaign.log:")
        for line in (d / "campaign.log").read_text().splitlines()[-3:]:
            print("  " + line[:300])


if __name__ == "__main__":
    app()
