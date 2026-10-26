"""Stitch per-tile maps into one frame heatmap and write C7 (design doc section 8.4)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from smokesentry import paths
from smokesentry.contracts import validate_heatmap
from smokesentry.data.tiling import IMG_H, IMG_W, N_TILES, TILE, tile_origin


def stitch(maps: np.ndarray, tile_probs: np.ndarray) -> np.ndarray:
    """Average overlapping tile maps, weighted by each tile's smoke probability.

    maps [45, 224, 224] in [0, 1], tile_probs [45] -> uint8 [1040, 1856] (the C7 image).
    """
    canvas = np.zeros((IMG_H, IMG_W), np.float32)
    count = np.zeros_like(canvas)
    for i in range(N_TILES):
        y, x = tile_origin(i)
        canvas[y:y + TILE, x:x + TILE] += maps[i] * tile_probs[i]
        count[y:y + TILE, x:x + TILE] += 1
    heat = canvas / np.maximum(count, 1)
    return (255 * heat / max(float(heat.max()), 1e-6)).astype(np.uint8)   # C7 image


def write_heatmap(heat: np.ndarray, run: str | Path, fire_id: str, offset_s: int) -> Path:
    """Write runs/{xai_run_id}/heatmaps/{fire_id}/{offset_s}.png and validate it (C7)."""
    out = paths.heatmap_path(run, fire_id, offset_s)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), heat):
        raise OSError(f"could not write {out}")
    validate_heatmap(out)
    return out
