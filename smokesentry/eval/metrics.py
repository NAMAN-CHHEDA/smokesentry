"""Frame-level metrics (design doc section 10.1)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def confusion(y: np.ndarray, p: np.ndarray, threshold: float) -> tuple[int, int, int, int]:
    """(tp, fp, tn, fn) for labels y [N] in {0, 1} and probabilities p [N] at p >= threshold."""
    y = np.asarray(y).astype(bool)
    pred = np.asarray(p) >= threshold
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    tn = int((~pred & ~y).sum())
    fn = int((~pred & y).sum())
    return tp, fp, tn, fn


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    """Accuracy, precision, recall and F1 at a threshold. Undefined ratios are 0.0."""
    tp, fp, tn, fn = confusion(y, p, threshold)
    n = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": (tp + tn) / n if n else 0.0, "precision": precision, "recall": recall,
            "f1": f1}


def f1_score(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    return binary_metrics(y, p, threshold)["f1"]


def threshold_grid(start: float, stop: float, step: float) -> np.ndarray:
    """Inclusive grid rounded to avoid float drift, e.g. 0.30, 0.35, ..., 0.90."""
    n = int(round((stop - start) / step)) + 1
    return np.round(start + step * np.arange(n), 6)


def best_threshold_on_val(y: np.ndarray, p: np.ndarray,
                          grid: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Threshold with the highest val F1 (ties -> the lowest threshold). Returns (thr, f1).

    Only ever call this on val predictions; test thresholds come from val.
    """
    best_thr, best_f1 = float(grid[0]), -1.0
    for thr in grid:
        f1 = f1_score(y, p, float(thr))
        if f1 > best_f1 + 1e-12:
            best_thr, best_f1 = float(thr), f1
    return best_thr, best_f1
