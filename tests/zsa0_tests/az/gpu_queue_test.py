"""The zsaz evaluation queue through its Python bindings: no mix-ups with concurrent Python
consumers, submit validation, and every way a run can end (finished, Python exception,
Ctrl-C in the batcher or in `join`, a dropped driver) without a hung thread.

Needs the zsaz extension (skipped otherwise); docs/GPU.md has the build command."""

import os
import signal
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from zsa0.az.config import NET_PRESETS
from zsa0.az.export import export_model
from zsa0.az.gpu import Batcher, QueueShutdown, load_zsaz, run_driver
from zsa0.az.model import AzNet


@pytest.fixture(scope="module")
def zsaz():
    try:
        return load_zsaz()
    except ImportError as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory) -> Path:
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("gpuq") / "tiny.safetensors"
    return export_model(AzNet(NET_PRESETS["tiny"]).eval(), path)


def _echo_outputs(planes: np.ndarray, scalars: np.ndarray, n: int) -> np.ndarray:
    flat = planes.reshape(planes.shape[0], -1)
    cols = [flat[:n, 0] + (c + 1) * scalars[:n, 0] + scalars[:n, 1] for c in range(13)]
    return np.stack(cols, axis=1).astype(np.float32)


def _consume(q, cap: int, seed: int, served: list) -> None:
    rng = np.random.default_rng(seed)
    planes = np.zeros((cap, q.planes, q.side, q.side), np.float32)
    scalars = np.zeros((cap, q.n_scalars), np.float32)
    while True:
        ids, rows, n, status = q.next_batch_into(planes, scalars, 500, int(rng.integers(1, 48)))
        if n:
            assert rows.sum() == n and n <= cap
            q.submit(ids, _echo_outputs(planes, scalars, n))
            served.append(n)
        elif status in ("finished", "shutdown"):
            return


def test_two_python_consumers_no_mixups(zsaz):
    q = zsaz.EvalQueue(2)
    drv = zsaz.echo_producers(q, threads=6, requests=300, seed=5)
    served: list = []
    consumers = [threading.Thread(target=_consume, args=(q, cap, s, served)) for s, cap in ((1, 64), (2, 24))]
    for c in consumers:
        c.start()
    res = drv.join()
    for c in consumers:
        c.join(timeout=30)
        assert not c.is_alive()
    assert res["errors"] == [] and res["mismatches"] == 0
    assert res["requests"] == 1800 and sum(served) == res["rows"]
    st = q.stats()
    assert st["failed"] == 0 and st["requests"] == 1800 and st["producers"] == 0
    assert sum(h["batches"] for h in st["hist"]) == st["batches"]


def test_allocating_next_batch(zsaz):
    q = zsaz.EvalQueue(3)
    drv = zsaz.echo_producers(q, threads=3, requests=50, seed=9)
    rows_served = 0
    while True:
        planes, scalars, ids, rows, status = q.next_batch(max_batch=10, timeout_us=1000)
        n = planes.shape[0]
        assert planes.shape[1:] == (q.planes, q.side, q.side) and scalars.shape == (n, q.n_scalars) and rows.sum() == n <= 10
        if n:
            q.submit(ids, _echo_outputs(planes, scalars, n))
            rows_served += n
        elif status == "finished":
            break
    res = drv.join()
    assert res["mismatches"] == 0 and res["errors"] == [] and rows_served == res["rows"]


def test_submit_is_validated(zsaz):
    q = zsaz.EvalQueue(2)
    drv = zsaz.echo_producers(q, threads=1, requests=1, seed=1)
    planes = np.zeros((8, q.planes, q.side, q.side), np.float32)
    scalars = np.zeros((8, q.n_scalars), np.float32)
    n = 0
    while not n:
        ids, rows, n, status = q.next_batch_into(planes, scalars, 100_000, 1)
    out = _echo_outputs(planes, scalars, n)
    with pytest.raises(ValueError):
        q.submit(ids, out[: n - 1])  # too few rows
    with pytest.raises(ValueError):
        q.submit(np.array([12345678], dtype=np.uint64), out)  # unknown id
    with pytest.raises(ValueError):
        q.submit(ids, np.asfortranarray(np.zeros((n, 13), np.float32)) if n > 1 else out[:, ::2])  # not C-contiguous
    with pytest.raises(ValueError):
        q.next_batch_into(planes[:2], scalars[:2], 0, 1)  # below one request (4 rows)
    q.submit(ids, out)
    assert drv.join()["mismatches"] == 0
    ids, rows, n, status = q.next_batch_into(planes, scalars, 100_000, 1)
    assert (n, status) == (0, "finished")


def test_python_exception_in_the_batcher_aborts_every_game_thread(zsaz, tiny_model, monkeypatch):
    drv = zsaz.search_bench(str(tiny_model), threads=3, sims=8, fast_sims=4, seconds=60.0)
    b = Batcher(tiny_model, device="cpu", max_batch=64, threads=1)
    calls = {"n": 0}
    real = b._launch

    def failing(slot, n, amp):
        calls["n"] += 1
        if calls["n"] > 20:
            raise RuntimeError("boom")
        real(slot, n, amp)

    monkeypatch.setattr(b, "_launch", failing)
    t = time.time()
    with pytest.raises(RuntimeError, match="boom"):
        run_driver(drv, b)
    assert drv.done() and drv.queue.is_shutdown
    assert time.time() - t < 30
    assert "boom" in drv.queue.stats()["shutdown"]


def test_keyboard_interrupt_in_the_batcher(zsaz, tiny_model):
    drv = zsaz.search_bench(str(tiny_model), threads=2, sims=8, fast_sims=4, seconds=60.0)
    b = Batcher(tiny_model, device="cpu", max_batch=64, threads=1)

    def interrupt(_report):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        b.serve(drv.queue, progress=interrupt, every_s=0.3)
    t = time.time()
    with pytest.raises(RuntimeError, match="shut down"):
        drv.join()
    assert drv.done() and time.time() - t < 30


def test_ctrl_c_during_join_stops_the_run(zsaz, tiny_model):
    drv = zsaz.search_bench(str(tiny_model), threads=2, sims=8, fast_sims=4, seconds=60.0, backend="cpu")
    assert drv.queue is None
    timer = threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGINT))
    timer.start()
    t = time.time()
    with pytest.raises(KeyboardInterrupt):
        drv.join()
    assert drv.done() and time.time() - t < 30
    assert drv.progress()["sims"] > 0


def test_queue_shutdown_while_serving_raises_and_dropped_driver_does_not_hang(zsaz, tiny_model):
    drv = zsaz.search_bench(str(tiny_model), threads=2, sims=8, fast_sims=4, seconds=60.0)
    b = Batcher(tiny_model, device="cpu", max_batch=64, threads=1)
    threading.Timer(0.5, lambda: drv.shutdown("stop from another thread")).start()
    with pytest.raises(QueueShutdown):
        b.serve(drv.queue)
    with pytest.raises(RuntimeError):
        drv.join()
    # Never served, never joined: dropping the driver shuts it down and joins its threads.
    drv2 = zsaz.search_bench(str(tiny_model), threads=3, sims=8, fast_sims=4, seconds=60.0)
    time.sleep(0.2)
    t = time.time()
    del drv2
    assert time.time() - t < 30


def test_cpu_and_batched_search_bench_agree(zsaz, tiny_model):
    kw = dict(threads=2, sims=12, fast_sims=4, max_ticks=30, games=2, seconds=0.0)
    cpu = zsaz.search_bench(str(tiny_model), backend="cpu", **kw).join()
    res, rep = run_driver(zsaz.search_bench(str(tiny_model), **kw), Batcher(tiny_model, device="cpu", threads=2))
    for k in ("ticks", "searches", "sims", "evals", "games"):
        assert cpu[k] == res[k], k
    assert res["games"] == 2 and rep is not None and rep["rows"] == 4 * res["evals"]
