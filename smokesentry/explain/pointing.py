"""Pointing game (task MV-8): a frame is a hit if the heatmap maximum falls inside any
ground-truth box. Compared against a random baseline = share of the frame the boxes cover."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from smokesentry.data.tiling import IMG_H, IMG_W

POINTING_COLUMNS = ["fire_id", "offset_s", "method", "hit"]
BASELINE_COLUMNS = ["fire_id", "offset_s", "box_share"]


def heatmap_peak(heat: np.ndarray) -> tuple[int, int]:
    """(y, x) of the heatmap maximum (first one in row-major order on ties)."""
    y, x = np.unravel_index(int(np.argmax(heat)), heat.shape)
    return int(y), int(x)


def pointing_hit(heat: np.ndarray, boxes: Iterable[Sequence[float]]) -> bool:
    """True if the peak of heat [H, W] lies inside any [x1, y1, x2, y2] box (edges inclusive)."""
    y, x = heatmap_peak(heat)
    return any(x1 <= x <= x2 and y1 <= y <= y2 for x1, y1, x2, y2, *_ in boxes)


def random_baseline(boxes: Iterable[Sequence[float]], shape: tuple[int, int] = (IMG_H, IMG_W)
                    ) -> float:
    """Expected hit rate of a uniformly random point: area of the union of boxes / frame area."""
    m = np.zeros(shape, bool)
    for x1, y1, x2, y2, *_ in boxes:
        m[max(0, int(np.floor(y1))):int(np.ceil(y2)) + 1,
          max(0, int(np.floor(x1))):int(np.ceil(x2)) + 1] = True
    return float(m.mean())


def summarize_pointing(df: pd.DataFrame) -> pd.DataFrame:
    """Hit rate and frame count per method (df has POINTING_COLUMNS)."""
    return df.groupby("method")["hit"].agg(hit_rate="mean", n="size").reset_index()


def write_pointing_csv(rows: list[dict], run: str | Path) -> Path:
    """runs/{xai_run_id}/pointing.csv with fire_id, offset_s, method, hit."""
    out = Path(run) / "pointing.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=POINTING_COLUMNS).to_csv(out, index=False)
    return out


def write_baseline_csv(rows: list[dict], run: str | Path) -> Path:
    """runs/{xai_run_id}/pointing_baseline.csv: fire_id, offset_s, box_share (random hit chance)."""
    out = Path(run) / "pointing_baseline.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=BASELINE_COLUMNS).to_csv(out, index=False)
    return out
