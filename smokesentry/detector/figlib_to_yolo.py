"""FIgLib training-fire boxes -> YOLO format in processed-frame coordinates (task MV-4).

python -m smokesentry.detector.figlib_to_yolo [--data-root DIR]

Box conversion (design doc 8.4): raw box -> scale by (1856 / orig_w, 1392 / orig_h) -> subtract
352 from y -> clip to the 1040x1856 frame -> drop boxes with < 50% of their area left -> YOLO
normalized cx cy w h. Train = training fires, val = check fires, negatives subsampled ~1:1.
"""

from __future__ import annotations

import argparse
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from smokesentry import paths
from smokesentry.data.build_index import load_frame_index
from smokesentry.data.tile_labels import load_figlib_annotations
from smokesentry.data.tiling import CROP_TOP, IMG_H, IMG_W, RESIZE_H, RESIZE_W
from smokesentry.detector.prepare_dfire import render_data_yaml

SMOKE_CLASS = 0


def raw_box_to_processed(box: Sequence[float], orig_h: int, orig_w: int,
                         min_area_kept: float = 0.5) -> tuple[float, float, float, float] | None:
    """Raw-pixel [x1, y1, x2, y2] -> processed-frame [x1, y1, x2, y2], or None if less than
    ``min_area_kept`` of the (scaled) box survives the crop/clip."""
    x1, y1, x2, y2 = (float(v) for v in box)
    sx, sy = RESIZE_W / orig_w, RESIZE_H / orig_h
    x1, x2 = x1 * sx, x2 * sx
    y1, y2 = y1 * sy - CROP_TOP, y2 * sy - CROP_TOP
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    cx1, cx2 = min(max(x1, 0.0), IMG_W), min(max(x2, 0.0), IMG_W)
    cy1, cy2 = min(max(y1, 0.0), IMG_H), min(max(y2, 0.0), IMG_H)
    kept = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    if area <= 0 or kept < min_area_kept * area:
        return None
    return cx1, cy1, cx2, cy2


def raw_box_to_yolo(box: Sequence[float], orig_h: int, orig_w: int,
                    min_area_kept: float = 0.5) -> tuple[float, float, float, float] | None:
    """Raw-pixel [x1, y1, x2, y2] -> YOLO normalized (cx, cy, w, h) on the processed frame."""
    proc = raw_box_to_processed(box, orig_h, orig_w, min_area_kept)
    if proc is None:
        return None
    x1, y1, x2, y2 = proc
    return ((x1 + x2) / 2 / IMG_W, (y1 + y2) / 2 / IMG_H, (x2 - x1) / IMG_W, (y2 - y1) / IMG_H)


def yolo_label_lines(boxes: Sequence[Sequence[float]], orig_h: int, orig_w: int,
                     min_area_kept: float = 0.5) -> list[str]:
    """YOLO label file lines ("0 cx cy w h") for one frame's raw boxes."""
    lines = []
    for box in boxes:
        yb = raw_box_to_yolo(box, orig_h, orig_w, min_area_kept)
        if yb is not None:
            lines.append(f"{SMOKE_CLASS} " + " ".join(f"{v:.6f}" for v in yb))
    return lines


def select_frames(frames: pd.DataFrame, annotations: Mapping[str, Mapping], neg_ratio: float,
                  seed: int) -> pd.DataFrame:
    """Positives with boxes plus about neg_ratio x as many negatives, per split (train/check)."""
    has_box = frames["frame_id"].map(lambda f: bool(annotations.get(f, {}).get("boxes")))
    keep = []
    rng = np.random.default_rng(seed)
    for split in ("train", "check"):
        s = frames[frames["split"] == split]
        pos = s[has_box[s.index] & (s["label"] == 1)]
        neg = s[s["label"] == 0]
        n_neg = min(len(neg), int(round(neg_ratio * len(pos))))
        keep += [pos, neg.iloc[np.sort(rng.permutation(len(neg))[:n_neg])]]
    return pd.concat(keep).sort_values(["fire_id", "offset_s"])


def build_figlib_yolo(root: str | Path | None, annotations: Mapping[str, Mapping]) -> Path:
    """Copy selected processed frames + write labels under yolo/figlib. Returns the data yaml."""
    cfg = OmegaConf.load(paths.configs_dir() / "detector" / "figlib.yaml")
    frames = load_frame_index(root)
    sel = select_frames(frames, annotations, float(cfg.neg_ratio), int(cfg.neg_seed))
    out = paths.yolo_dir("figlib", root)
    for row in sel.itertuples(index=False):
        sub = "train" if row.split == "train" else "val"
        stem = f"{row.fire_id}__{row.offset_s}"
        img_dst = out / "images" / sub / f"{stem}.jpg"
        lbl_dst = out / "labels" / sub / f"{stem}.txt"
        img_dst.parent.mkdir(parents=True, exist_ok=True)
        lbl_dst.parent.mkdir(parents=True, exist_ok=True)
        if not img_dst.exists():
            shutil.copy2(paths.resolve(row.proc_path, root), img_dst)
        boxes = annotations.get(row.frame_id, {}).get("boxes", []) if row.label else []
        lines = yolo_label_lines(boxes, row.orig_h, row.orig_w, float(cfg.min_area_kept))
        lbl_dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return render_data_yaml(paths.configs_dir() / "detector" / "figlib_data.yaml",
                            out / "figlib_data.yaml", out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=None)
    args = ap.parse_args(argv)
    annotations = load_figlib_annotations(args.data_root)  # TODO(D-0): blocked on the format
    print(f"wrote {build_figlib_yolo(args.data_root, annotations)}")


if __name__ == "__main__":
    main()
