"""Shared helpers: the Rust binaries are optional (tests that need them skip when they are not
built: `cd rust && CARGO_TARGET_DIR=target-az cargo build --release -p zsbot_az`)."""

from __future__ import annotations

import os
import signal
from pathlib import Path

import pytest
import torch

from zsa0.az.config import DEFAULT_TARGET_DIR

torch.set_num_threads(min(4, torch.get_num_threads()))


@pytest.fixture(autouse=True)
def ctrl_c_handler():
    """Python's Ctrl-C handler, for the tests that send SIGINT: in a job that a script or
    `ssh host 'cmd &'` started in the background, SIGINT is ignored and Python installs none."""
    old = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, old)


def rust_bin(name: str) -> Path:
    target = Path(os.environ.get("ZSAZ_TARGET_DIR", DEFAULT_TARGET_DIR))
    path = target / "release" / name
    if not path.exists():
        pytest.skip(f"{path} not built")
    return path


@pytest.fixture
def tool() -> Path:
    return rust_bin("zs-az-tool")


@pytest.fixture
def selfplay_bin() -> Path:
    return rust_bin("zs-az-selfplay")
