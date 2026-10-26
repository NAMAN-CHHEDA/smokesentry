"""Shared helpers: seeding, provenance, timing."""

from __future__ import annotations

import os
import random
import subprocess
import time
from datetime import UTC, datetime
from types import TracebackType

import numpy as np
import torch

from smokesentry.paths import REPO_ROOT


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch (CPU + CUDA) and make cuDNN deterministic."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_git_commit(short: bool = True) -> str:
    """Current git commit hash of the repo, or "unknown" outside a git checkout."""
    cmd = ["git", "rev-parse", "--short" if short else "--verify", "HEAD"]
    try:
        out = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"


def now_utc_iso() -> str:
    """Current UTC time as e.g. 2026-10-27T18:00:00Z."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def today_yyyymmdd() -> str:
    """Current UTC date as yyyymmdd, used in run ids."""
    return datetime.now(UTC).strftime("%Y%m%d")


class Timer:
    """Context manager measuring wall time in seconds: ``with Timer() as t: ...; t.elapsed``."""

    def __init__(self, name: str | None = None, verbose: bool = False) -> None:
        self.name, self.verbose = name, verbose
        self.start = 0.0
        self.elapsed = 0.0

    def __enter__(self) -> Timer:
        self.start = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.elapsed = time.perf_counter() - self.start
        if self.verbose:
            print(f"[{self.name or 'timer'}] {self.elapsed:.2f}s")
