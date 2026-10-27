"""HPWREN-BB smoke boxes (CSV) and the raw-pixel -> processed-frame transform.

Boxes stay in raw pixels on disk. Pointing and has_box convert with the same resize and crop
as the frames (tiling.RESIZE_*, CROP_TOP).
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pandas as pd

from smokesentry import paths
from smokesentry.data.tiling import CROP_TOP, RESIZE_H, RESIZE_W

FNAME_RE = re.compile(r"^(?P<epoch>\d+)_(?P<offset>[+-]?\d+)\.jpg$")
BOX_COLUMNS = ["fire_id", "offset_s", "x1", "y1", "x2", "y2"]


def label_csv_dir(root: str | Path | None = None) -> Path:
    """<data-root>/raw/figlib_labels/csv/{fire_id}.csv."""
    return paths.data_root(root) / "raw" / "figlib_labels" / "csv"


def processed_box(box: tuple[float, float, float, float], orig_h: int, orig_w: int
                  ) -> tuple[float, float, float, float]:
    """Raw (x1, y1, x2, y2) -> processed-frame pixels (1040x1856, top crop already applied)."""
    x1, y1, x2, y2 = box
    sx, sy = RESIZE_W / orig_w, RESIZE_H / orig_h
    return x1 * sx, y1 * sy - CROP_TOP, x2 * sx, y2 * sy - CROP_TOP


def read_hpwren_csv(path: Path) -> list[dict]:
    """One HPWREN-BB CSV -> rows of raw boxes. Filename's offset is the frame key."""
    fire_id = path.stem
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for rec in csv.DictReader(handle):
            name = Path(rec["Filename"]).name
            match = FNAME_RE.match(name)
            if match is None:
                continue
            rows.append({
                "fire_id": fire_id,
                "offset_s": int(match["offset"]),
                "x1": float(rec["MinX"]), "y1": float(rec["MinY"]),
                "x2": float(rec["MaxX"]), "y2": float(rec["MaxY"]),
            })
    return rows


def load_boxes(root: str | Path | None = None) -> pd.DataFrame:
    """All raw boxes, or an empty frame with BOX_COLUMNS when no CSVs have been downloaded."""
    folder = label_csv_dir(root)
    if not folder.is_dir():
        return pd.DataFrame(columns=BOX_COLUMNS)
    rows: list[dict] = []
    for path in sorted(folder.glob("*.csv")):
        rows.extend(read_hpwren_csv(path))
    if not rows:
        return pd.DataFrame(columns=BOX_COLUMNS)
    return pd.DataFrame(rows, columns=BOX_COLUMNS)


def boxed_frames(root: str | Path | None = None) -> set[tuple[str, int]]:
    """(fire_id, offset_s) pairs that have at least one raw box."""
    df = load_boxes(root)
    if df.empty:
        return set()
    return set(zip(df["fire_id"], df["offset_s"].astype(int), strict=True))


def boxes_for_frame(df: pd.DataFrame, fire_id: str, offset_s: int, orig_h: int, orig_w: int
                    ) -> list[tuple[float, float, float, float]]:
    """Processed-frame boxes for one frame (empty if this frame has none)."""
    if df.empty:
        return []
    sub = df[(df["fire_id"] == fire_id) & (df["offset_s"] == int(offset_s))]
    return [processed_box((r.x1, r.y1, r.x2, r.y2), orig_h, orig_w) for r in sub.itertuples()]
