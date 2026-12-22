"""Adversarial review (search and systems lens): failure handling on the Python side.

Uses shards from the smoke campaign (`runs/az/smoke/data/gen001`); skipped without them.
"""

from __future__ import annotations

import shutil

import pytest

from zsa0.az.config import RUNS_DIR
from zsa0.az.shards import load_dirs

SMOKE = RUNS_DIR / "smoke" / "data" / "gen001"


def _good_shard():
    files = sorted(SMOKE.glob("g*.safetensors.gz"))
    if not files:
        pytest.skip(f"no smoke shards in {SMOKE}")
    return files[0]


def test_truncated_shard_is_skipped_or_named(tmp_path):
    """Defect suspected: one corrupt shard (truncated gzip) makes `load_dirs`, hence the
    training step of the campaign, fail with an error that does not say which file it is."""
    good = _good_shard()
    d = tmp_path / "data"
    d.mkdir()
    shutil.copy(good, d / "g000000.safetensors.gz")
    raw = good.read_bytes()
    (d / "g000001.safetensors.gz").write_bytes(raw[: len(raw) // 2])
    try:
        ds = load_dirs([d])
    except Exception as e:  # noqa: BLE001 - any exception type is acceptable if it names the file
        msg = f"{type(e).__name__}: {e}"
        print("load_dirs with a truncated shard raised", msg)
        assert "g000001" in msg, f"the error does not name the corrupt shard: {msg}"
    else:
        print("load_dirs skipped the corrupt shard:", len(ds), "samples")


def test_empty_shard_file_is_skipped_or_named(tmp_path):
    """The same for a zero-byte shard (e.g. a copy interrupted by a full disk)."""
    good = _good_shard()
    d = tmp_path / "data"
    d.mkdir()
    shutil.copy(good, d / "g000000.safetensors.gz")
    (d / "g000001.safetensors.gz").write_bytes(b"")
    try:
        load_dirs([d])
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        print("load_dirs with an empty shard raised", msg)
        assert "g000001" in msg, f"the error does not name the corrupt shard: {msg}"
