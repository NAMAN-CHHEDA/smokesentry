"""Shared helpers: seeding, provenance, timing."""

from __future__ import annotations

import os
import random
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType

import numpy as np
import torch
from omegaconf import OmegaConf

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


def loss_keep_mask(labels: torch.Tensor, offsets: torch.Tensor,
                   min_pos_offset_s: float | None) -> torch.Tensor:
    """[B] bool: False for positives earlier than min_pos_offset_s (0 <= offset < min).

    Those frames are labeled smoke but the plume is often too small to see yet, so they are left
    out of the training loss (labels.min_pos_offset_s). Evaluation never uses this mask.
    """
    keep = torch.ones_like(labels, dtype=torch.bool)
    if min_pos_offset_s:
        keep &= ~((labels == 1) & (offsets < float(min_pos_offset_s)))
    return keep


def mark_done(run: Path, note: str = "") -> None:
    """Stamp runs/{id}/DONE so a later launch of the same training skips it."""
    Path(run, "DONE").write_text((note or now_utc_iso()) + "\n", encoding="utf-8")


def training_run(runs_root: Path, run_id: str, prefix: str, expect: dict[str, str],
                 force: bool = False) -> tuple[Path, str]:
    """Return (directory, mode) with mode 'skip', 'resume', or 'new'.

    skip: DONE and best.pt, and config.yaml matches expect (smoke tests are ignored).
    resume: last.pt and a matching config, so an interrupted epoch is continued.
    new: runs_root/run_id. force always starts that directory over.
    """
    runs_root = Path(runs_root)
    fresh = runs_root / run_id
    if force or not runs_root.is_dir():
        return fresh, "new"
    matches: list[Path] = []
    for path in runs_root.iterdir():
        cfg_path = path / "config.yaml"
        if not path.is_dir() or not path.name.startswith(prefix) or not cfg_path.is_file():
            continue
        cfg = OmegaConf.load(cfg_path)
        if bool(cfg.get("smoke_test")):
            continue
        if any(str(cfg.get(key)) != str(value) for key, value in expect.items()):
            continue
        matches.append(path)
    matches.sort(key=lambda item: item.name)
    for path in reversed(matches):
        if (path / "DONE").is_file() and (path / "best.pt").is_file():
            print(f"already finished: {path}")
            return path, "skip"
    for path in reversed(matches):
        if (path / "last.pt").is_file():
            print(f"resuming: {path}")
            return path, "resume"
    return fresh, "new"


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
