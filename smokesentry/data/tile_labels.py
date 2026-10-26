"""Rasterize FIgLib masks/boxes into per-tile labels and write C3 (design doc sections 4.3, 8.1).

python -m smokesentry.data.tile_labels [--data-root DIR] [--no-annotations]

Rasterize at the raw size, resize with INTER_NEAREST to 1392x1856, crop rows 352+, count smoke
pixels per tile with the C2 origins; a tile is positive if the count is > 250.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from smokesentry import paths
from smokesentry.contracts import validate_tile_labels
from smokesentry.data.build_index import load_frame_index
from smokesentry.data.tiling import (
    CROP_TOP,
    IMG_H,
    IMG_W,
    N_TILES,
    RESIZE_H,
    RESIZE_W,
    SMOKE_PIXEL_THRESHOLD,
    tiles_to_frame_coords,
)

SOURCE_NEGATIVE, SOURCE_MASK, SOURCE_BOX, SOURCE_NONE = 0, 1, 2, 3


def rasterize_polygons(polygons: Sequence[np.ndarray], orig_h: int, orig_w: int) -> np.ndarray:
    """Filled smoke contours on a raw-size mask. polygons: list of [K, 2] (x, y) -> [H, W] uint8."""
    mask = np.zeros((orig_h, orig_w), np.uint8)
    pts = [np.round(np.asarray(p, np.float64)).astype(np.int32).reshape(-1, 1, 2)
           for p in polygons]
    if pts:
        cv2.fillPoly(mask, pts, 1)
    return mask


def rasterize_boxes(boxes: Sequence[Sequence[float]], orig_h: int, orig_w: int) -> np.ndarray:
    """Filled rectangles on a raw-size mask. boxes: [x1, y1, x2, y2] raw pixels -> [H, W] uint8."""
    mask = np.zeros((orig_h, orig_w), np.uint8)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(mask, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))),
                      1, thickness=-1)
    return mask


def mask_to_processed(mask: np.ndarray) -> np.ndarray:
    """Raw-size mask [H, W] -> processed-frame mask [1040, 1856] (same resize + crop as images)."""
    out = cv2.resize(mask, (RESIZE_W, RESIZE_H), interpolation=cv2.INTER_NEAREST)[CROP_TOP:]
    assert out.shape == (IMG_H, IMG_W)
    return out


def tile_smoke_counts(mask: np.ndarray) -> np.ndarray:
    """Processed mask [1040, 1856] (nonzero = smoke) -> smoke pixels per tile [45] int64."""
    if mask.shape != (IMG_H, IMG_W):
        raise ValueError(f"mask must be {IMG_H}x{IMG_W}, got {mask.shape}")
    m = mask > 0
    return np.array([m[y0:y1, x0:x1].sum() for y0, x0, y1, x1 in
                     map(tiles_to_frame_coords, range(N_TILES))], dtype=np.int64)


def tile_labels_from_mask(mask: np.ndarray) -> np.ndarray:
    """Processed mask [1040, 1856] -> tile labels [45] int8 (1 if smoke pixels > 250)."""
    return (tile_smoke_counts(mask) > SMOKE_PIXEL_THRESHOLD).astype(np.int8)


def load_figlib_annotations(root: str | Path | None = None) -> dict[str, dict]:
    """frame_id -> {"polygons": [[K, 2] arrays]} and/or {"boxes": [[x1, y1, x2, y2]]}, raw px.

    TODO(D-0): the location and format of the FIgLib masks/boxes are unknown (design doc 4.8).
    Implement once Ayush resolves task D-0 (SmokeyNet repo, HPWREN archive, or WCUSTC/CCPE).
    """
    raise NotImplementedError("FIgLib annotation loading is blocked on task D-0 (format unknown)")


def build_tile_labels(frames: pd.DataFrame, annotations: Mapping[str, Mapping]) -> dict:
    """C1 rows + annotations -> C3 dict {frame_ids [N] str, labels [N, 45] int8, source [N] int8}.

    Negatives: all 0 (source 0). Positives: mask polygons (source 1), else boxes (source 2),
    else all -1 (source 3).
    """
    n = len(frames)
    labels = np.full((n, N_TILES), -1, np.int8)
    source = np.full(n, SOURCE_NONE, np.int8)
    for i, row in enumerate(frames.itertuples(index=False)):
        if row.label == 0:
            labels[i], source[i] = 0, SOURCE_NEGATIVE
            continue
        ann = annotations.get(row.frame_id, {})
        if ann.get("polygons"):
            raw = rasterize_polygons(ann["polygons"], row.orig_h, row.orig_w)
            src = SOURCE_MASK
        elif ann.get("boxes"):
            raw = rasterize_boxes(ann["boxes"], row.orig_h, row.orig_w)
            src = SOURCE_BOX
        else:
            continue
        labels[i], source[i] = tile_labels_from_mask(mask_to_processed(raw)), src
    return {"frame_ids": frames["frame_id"].to_numpy(dtype=str), "labels": labels,
            "source": source}


def write_tile_labels(c3: dict, frames: pd.DataFrame, root: str | Path | None = None) -> Path:
    """Validate and write C3 to index/tile_labels.npz."""
    validate_tile_labels(c3, frames)
    out = paths.tile_labels_path(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **c3)
    validate_tile_labels(out, frames)
    return out


def load_tile_labels(root: str | Path | None = None) -> dict[str, np.ndarray]:
    with np.load(paths.tile_labels_path(root), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--no-annotations", action="store_true",
                    help="D-0 fallback 3: write C3 with negatives 0 and every positive -1")
    ap.add_argument("--force", action="store_true", help="rewrite C3 even if it is newer than C1")
    args = ap.parse_args(argv)
    c3_path = paths.tile_labels_path(args.data_root)
    c1_path = paths.frame_index_path(args.data_root)
    if (c3_path.is_file() and c1_path.is_file() and not args.force
            and c3_path.stat().st_mtime >= c1_path.stat().st_mtime):
        print(f"tile labels already current: {c3_path}")
        return
    frames = load_frame_index(args.data_root)
    annotations = {} if args.no_annotations else load_figlib_annotations(args.data_root)
    c3 = build_tile_labels(frames, annotations)
    out = write_tile_labels(c3, frames, args.data_root)
    counts = {name: int((c3["source"] == k).sum()) for k, name in
              enumerate(["negative", "mask", "box", "none"])}
    print(f"wrote {out}: {counts}")


if __name__ == "__main__":
    main()
