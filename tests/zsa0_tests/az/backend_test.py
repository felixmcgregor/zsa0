"""`zsa0.az.backend` and how the campaign uses it: which generator each step runs, with which
thread counts, what the `gpu` preset leaves to the machine, and that run-time choices never
reach `config.json` (no generator or cargo build runs here)."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from zsa0.az import backend, campaign
from zsa0.az.config import DEFAULT_TARGET_DIR, NET_PRESETS, PRESETS, REPO_ROOT, RUST_DIR, SelfPlayConfig, smoke_config


@pytest.fixture
def runs(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setattr(campaign, "RUNS_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def fake_zsaz(monkeypatch):
    """No cargo build, and a `zsaz` module that has batched self-play or not."""

    class Zsaz:
        HAS_SELFPLAY = True

    monkeypatch.setattr(backend, "zsaz_library", lambda features=(), jobs=4: Path("/x/libzsaz.so"))
    monkeypatch.setitem(sys.modules, "zsaz", Zsaz)
    monkeypatch.setenv("ZSAZ_LIB", "")
    return Zsaz


def test_auto_is_rust_without_cuda_and_torch_with_it(fake_zsaz, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert backend.resolve_backend(SelfPlayConfig())[0] == "rust"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert backend.resolve_backend(SelfPlayConfig())[0] == "torch"
    assert os.environ["ZSAZ_LIB"] == "/x/libzsaz.so"  # the self-play child loads the same build
    assert backend.resolve_backend(SelfPlayConfig(backend="rust"))[0] == "rust"
    assert backend.resolve_backend(SelfPlayConfig(device="cpu"))[0] == "rust"


def test_torch_can_be_asked_for_without_cuda(fake_zsaz, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert backend.resolve_backend(SelfPlayConfig(backend="torch", device="cpu"))[0] == "torch"
    fake_zsaz.HAS_SELFPLAY = False
    with pytest.raises(RuntimeError, match="run_with"):
        backend.resolve_backend(SelfPlayConfig(backend="torch"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert backend.resolve_backend(SelfPlayConfig())[0] == "rust"  # auto falls back
    with pytest.raises(ValueError, match="tpu"):
        backend.resolve_backend(SelfPlayConfig(backend="tpu"))


def test_counts_of_zero_follow_the_machine(monkeypatch):
    monkeypatch.setattr(backend, "cpu_count", lambda: 12)
    assert [backend.threads_or_cores(n) for n in (0, 4, 30)] == [12, 4, 30]
    assert [backend.game_threads(n) for n in (0, 7)] == [48, 7]
    assert [backend.arena_jobs(n, 48, searching=1) for n in (0, 4)] == [11, 4]
    assert [backend.arena_jobs(n, 48, searching=4) for n in (0, 4)] == [6, 4]
    assert backend.arena_jobs(0, 5, searching=4) == 5
    monkeypatch.setattr(backend, "cpu_count", lambda: 1)
    assert backend.arena_jobs(0, 48, searching=1) == backend.arena_jobs(0, 48, searching=4) == 1
    monkeypatch.setattr(backend, "cpu_count", lambda: 64)
    assert backend.game_threads(0) == backend.game_threads(1000) == backend.threads_or_cores(1000) == 256


def test_the_thread_limit_is_the_generators():
    src = (RUST_DIR / "crates" / "zsbot_az" / "src" / "selfplay.rs").read_text()
    assert f"pub const MAX_THREADS: usize = {backend.MAX_GAME_THREADS};" in src


def test_the_window_that_fits_in_memory():
    # A tiny-net sample is 4,034 bytes: 15 planes of 11 x 11 and 171 scalars at 2 bytes, plus 62.
    assert backend.samples_that_fit(NET_PRESETS["tiny"], 10 * 4034 * 1000) == 4000
    assert backend.samples_that_fit(NET_PRESETS["tiny"], None) is None
    if sys.platform == "linux":
        assert backend.available_memory() > 2**20


def test_replay_window_skips_what_would_not_be_used(runs):
    c = campaign.Campaign("w", smoke_config())
    c.cfg.window = 3
    for name, n in (("teacher", 500), ("gen001", 100), ("gen002", 100), ("gen003", 100), ("gen004", 100)):
        d = c.dir / "data" / name
        d.mkdir(parents=True)
        (d / "games.jsonl").write_text(json.dumps({"index": 0, "samples": n}) + "\n")

    def names(*args) -> list[str]:
        return [d.name for d in c.window_dirs(*args)]

    assert names(1) == ["teacher", "gen001"]
    assert names(4) == ["teacher", "gen002", "gen003", "gen004"]
    assert names(4, 301) == ["teacher", "gen002", "gen003", "gen004"]
    assert names(4, 300) == ["gen002", "gen003", "gen004"]  # the newest 300 are all self-play
    assert names(4, 150) == ["gen003", "gen004"]
    assert names(4, None, 250) == ["gen003", "gen004"]
    assert names(4, None, 10) == ["gen004"]  # never empty


def _fake_steps(monkeypatch) -> list:
    """Replaces every expensive step of the campaign; returns the generator calls."""
    calls: list = []

    def generate(self, out, gen_cfg):
        calls.append(("rust", out.name, gen_cfg))
        return {"games": gen_cfg["games"]}

    def generate_torch(out, gen_cfg, sp):
        calls.append(("torch", out.name, gen_cfg))
        return {"games": gen_cfg["games"], "backend": "torch"}

    def train_gen(self, g, dirs, init, bootstrap):
        self.gen_dir(g).mkdir(parents=True, exist_ok=True)
        (self.gen_dir(g) / "net.safetensors").write_bytes(b"x")
        return {"samples": 0}

    monkeypatch.setattr(campaign, "ensure_built", lambda *a, **k: None)
    monkeypatch.setattr(backend, "has_sister_port", lambda: True)
    monkeypatch.setattr(campaign.Campaign, "generate", generate)
    monkeypatch.setattr(backend, "generate_torch", generate_torch)
    monkeypatch.setattr(campaign.Campaign, "train_gen", train_gen)
    monkeypatch.setattr(campaign.Campaign, "gate", lambda self, g: {"promoted": False})
    monkeypatch.setattr(campaign.Campaign, "evaluate", lambda self, g: {})
    return calls


def test_campaign_uses_the_backend_for_selfplay_only(runs, monkeypatch):
    calls = _fake_steps(monkeypatch)
    monkeypatch.setattr(backend, "resolve_backend", lambda sp, features=(): ("torch", "test"))
    cfg = smoke_config()
    cfg.generations = 1
    c = campaign.Campaign("b", cfg)
    c.run()
    assert [(b, out) for b, out, _ in calls] == [("rust", "teacher"), ("torch", "gen001")]
    # Only generator fields reach the generator (it would ignore the others silently).
    assert not backend.BATCHER_FIELDS & set(calls[1][2])
    records = [json.loads(line) for line in (c.dir / "metrics.jsonl").open()]
    assert [r.get("backend") for r in records if r["step"] == "selfplay_gen001"] == ["torch"]


def test_smoke_and_default_keep_their_counts_and_gpu_uses_the_machine(runs, monkeypatch):
    monkeypatch.setattr(backend, "cpu_count", lambda: 12)
    monkeypatch.setattr(backend, "resolve_backend", lambda sp, features=(): ("rust", "test"))
    threads = {}
    for name in ("smoke", "default", "gpu"):
        calls = _fake_steps(monkeypatch)
        cfg = PRESETS[name]()
        cfg.generations = 1
        campaign.Campaign(name, cfg).run()
        threads[name] = [gen["threads"] for _, _, gen in calls]
    assert threads == {"smoke": [4, 4], "default": [4, 4], "gpu": [12, 12]}
    jobs = {name: (PRESETS[name]().gate.jobs, PRESETS[name]().eval.jobs) for name in PRESETS}
    assert jobs == {"smoke": (1, 1), "default": (4, 4), "gpu": (0, 0)}


def test_a_campaign_runs_once_at_a_time(runs, monkeypatch):
    ran = []
    monkeypatch.setattr(campaign.Campaign, "run", lambda self: ran.append(self.cfg.name))
    monkeypatch.setattr(backend, "stop_on_signals", lambda: None)
    args = ["run", "--name", "once", "--preset", "smoke"]
    # Another process holds the lock, as a campaign started with nohup would.
    code = "import sys, time, fcntl; f = open(sys.argv[1], 'a+'); fcntl.flock(f, fcntl.LOCK_EX); " \
           "f.write('4711'); f.flush(); print('held', flush=True); time.sleep(60)"  # fmt: skip
    (runs / "once").mkdir()
    holder = subprocess.Popen([sys.executable, "-c", code, str(runs / "once" / "lock")], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout is not None and holder.stdout.readline() == "held\n"
        res = CliRunner().invoke(campaign.app, args)
        assert res.exit_code == 1 and "already running (pid 4711)" in res.output
        assert ran == [] and not (runs / "once" / "config.json").exists()
    finally:
        holder.kill()
        holder.wait()
    for _ in range(2):  # a killed run leaves no lock behind, and neither does a finished one
        assert CliRunner().invoke(campaign.app, args).exit_code == 0
    assert ran == ["once", "once"]
    assert (runs / "once" / "lock").read_text() == f"{os.getpid()}\n"


def test_a_campaign_copied_from_another_checkout_builds_here(runs):
    assert smoke_config().target_dir == "rust/target-az"
    c = campaign.Campaign("moved", smoke_config())
    assert c.target == DEFAULT_TARGET_DIR
    path = c.dir / "config.json"
    for stored, want in (
        ("/home/someone-else/zsa0/rust/target-az", DEFAULT_TARGET_DIR),
        (str(DEFAULT_TARGET_DIR), DEFAULT_TARGET_DIR),  # what older configs of this checkout have
        ("rust/target-other", RUST_DIR / "target-other"),
    ):
        path.write_text(json.dumps({**json.loads(path.read_text()), "target_dir": stored}))
        assert campaign.Campaign("moved").target == want


def test_status_before_the_first_step_finishes(runs):
    res = CliRunner().invoke(campaign.app, ["status", "--name", "s"])
    assert res.exit_code == 1 and "no campaign s" in res.output
    c = campaign.Campaign("s", smoke_config())
    teacher = c.dir / "data" / "teacher"
    teacher.mkdir(parents=True)
    (teacher / "generator.json").write_text('{"games": 64}')
    (teacher / "games.jsonl").write_text('{"samples": 10}\n' * 5)
    res = CliRunner().invoke(campaign.app, ["status", "--name", "s"])
    assert res.exit_code == 0, res.output
    assert "no step finished yet" in res.output and "teacher_data: 5 of 64 games" in res.output
    c.finish("teacher_data", games=64)
    res = CliRunner().invoke(campaign.app, ["status", "--name", "s"])
    assert '"done": [' in res.output and "5 of 64" not in res.output
    assert "teacher_data: {" in res.output  # the end of campaign.log


def test_run_options_stay_out_of_config_json(runs, monkeypatch):
    seen = {}
    monkeypatch.setattr(campaign.Campaign, "run", lambda self: seen.update(self.cfg.selfplay.model_dump()))
    monkeypatch.setattr(backend, "stop_on_signals", lambda: None)
    args = ["run", "--name", "m", "--preset", "smoke", "--generations", "4"]
    res = CliRunner().invoke(campaign.app, [*args, "--selfplay-backend", "torch", "--game-threads", "9", "--max-batch", "256"])
    assert res.exit_code == 0, res.output
    assert (seen["backend"], seen["game_threads"], seen["max_batch"]) == ("torch", 9, 256)
    saved = json.loads((runs / "m" / "config.json").read_text())
    assert saved["generations"] == 4
    assert (saved["selfplay"]["backend"], saved["selfplay"]["game_threads"]) == ("auto", 4)


def test_a_checkout_without_the_sisterbottina_port(tmp_path: Path):
    placeholder = tmp_path / "lib.rs"
    placeholder.write_text("//! Rust port of sisterbottina\n")
    assert not backend.has_sister_port(placeholder) and not backend.has_sister_port(tmp_path / "missing.rs")
    # smoke never plays sister-rs: it builds without the feature. default and gpu do play it.
    assert backend.build_features(PRESETS["smoke"](), sister=False) == []
    assert backend.build_features(PRESETS["smoke"](), sister=True) == ["sister"]
    for name in ("default", "gpu"):
        with pytest.raises(RuntimeError, match="--no-sister"):
            backend.build_features(PRESETS[name](), sister=False)


def test_no_sister_after_a_refused_start(runs, monkeypatch):
    monkeypatch.setattr(campaign.Campaign, "run", lambda self: None)
    monkeypatch.setattr(backend, "stop_on_signals", lambda: None)
    monkeypatch.setattr(backend, "has_sister_port", lambda: False)
    args = ["run", "--name", "n", "--preset", "gpu"]
    assert "--no-sister" in str(CliRunner().invoke(campaign.app, args).exception)
    res = CliRunner().invoke(campaign.app, [*args, "--no-sister"])  # the same name works
    assert res.exit_code == 0, res.output
    cfg = campaign.Campaign("n").cfg
    assert cfg.teacher.spec == cfg.eval.opponent == "builtin:greedy"
    assert backend.build_features(cfg) == []


def test_torch_generation_runs_the_batcher_module(tmp_path: Path, monkeypatch):
    seen = {}

    def fake_run(cmd, env, cwd, log):
        seen.update(cmd=cmd, env=env, cwd=cwd)
        return 'progress\n{"games": 3, "backend": "torch"}\n'

    monkeypatch.setattr(backend, "run_child", fake_run)
    sp = SelfPlayConfig(device="cpu", game_threads=7, max_batch=512, amp="off")
    out = tmp_path / "gen001"
    assert backend.generate_torch(out, {"model": "m", "threads": 4}, sp) == {"games": 3, "backend": "torch"}
    assert json.loads((out / "generator.json").read_text()) == {"model": "m", "threads": 7}
    cmd = seen["cmd"]
    assert cmd[:4] == [sys.executable, "-m", "zsa0.az.gpu", "selfplay"]
    assert cmd[-6:] == ["--device", "cpu", "--max-batch", "512", "--amp", "off"]
    assert seen["env"]["PYTHONPATH"].split(os.pathsep)[0] == str(REPO_ROOT / "src") and seen["cwd"] == REPO_ROOT


def test_a_failing_batcher_shows_the_end_of_its_log(tmp_path: Path, monkeypatch):
    def fail(cmd, env, cwd, log):
        log.write("CUDA out of memory\n")
        log.flush()
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(backend, "run_child", fail)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        backend.generate_torch(tmp_path / "g", {"model": "m"}, SelfPlayConfig())


def test_run_child_passes_an_interrupt_on_to_the_child(tmp_path: Path):
    # Only this process gets the SIGINT (as with `kill -INT PID`); run_child passes it on.
    child = (
        "import sys, time\n"
        "try:\n"
        "    time.sleep(60)\n"
        "except KeyboardInterrupt:\n"
        "    print('child stopped cleanly', file=sys.stderr, flush=True)\n"
    )
    log_path = tmp_path / "child.log"
    threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
    t = time.time()
    with log_path.open("w") as log, pytest.raises(KeyboardInterrupt):
        backend.run_child([sys.executable, "-c", child], dict(os.environ), tmp_path, log)
    assert time.time() - t < 30
    assert "child stopped cleanly" in log_path.read_text()
    env = dict(os.environ)
    assert backend.run_child([sys.executable, "-c", "print('{}')"], env, tmp_path, subprocess.DEVNULL).strip() == "{}"
    with pytest.raises(subprocess.CalledProcessError):
        backend.run_child([sys.executable, "-c", "raise SystemExit(3)"], env, tmp_path, subprocess.DEVNULL)


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_a_background_job_stops_on_signals(sig):
    # A script's `cmd &` starts with SIGINT ignored, and Python then installs no handler for it.
    code = (
        "import time; from zsa0.az.backend import stop_on_signals; stop_on_signals()\n"
        "try:\n"
        "    print('ready', flush=True); time.sleep(60)\n"
        "except KeyboardInterrupt:\n"
        "    print('stopped', flush=True)\n"
    )
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src"))
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, env=env,
                            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN))  # fmt: skip
    assert proc.stdout is not None and proc.stdout.readline() == "ready\n"
    proc.send_signal(sig)
    assert proc.communicate(timeout=30)[0] == "stopped\n"
