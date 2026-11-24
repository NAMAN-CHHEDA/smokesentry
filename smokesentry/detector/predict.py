"""Detector predictions: C6 boxes plus a C5 baseline with p_smoke = max box confidence (MV-6).

python -m smokesentry.detector.predict --weights runs/det-yolo11s-dfire-s0/weights/best.pt
    --run runs/det-yolo11s-dfire-s0 --split val|test|check [--data-root DIR]
python -m smokesentry.detector.predict --smoke-test      # CPU check on 20 fake frames

Frames are the processed 1040x1856 JPEGs, so boxes come out in processed-frame pixels.
C6 keeps every smoke box with conf >= predict_conf (0.05); the operating threshold on p_smoke
is chosen later on val only, by `run_eval --split val --tune-on-val` (task S-4).

--smoke-test builds yolo11n from its yaml (random weights, no download), predicts on the first
20 frames of the fake val split at imgsz 320 and writes both files to runs/det-smoke-test.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf

from smokesentry import paths
from smokesentry.contracts import validate_detections, validate_preds
from smokesentry.data.build_index import load_frame_index
from smokesentry.data.tiling import IMG_H, IMG_W, N_TILES, tiles_to_frame_coords

SMOKE_CLASS = 0
C6_SCHEMA = pa.schema([
    ("fire_id", pa.string()), ("offset_s", pa.int32()), ("label", pa.int8()),
    ("boxes", pa.list_(pa.list_(pa.float32()))), ("max_conf", pa.float32()),
])


def boxes_to_c6(xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray,
                min_conf: float) -> tuple[list[np.ndarray], float]:
    """Model output for one frame -> (C6 boxes [[x1, y1, x2, y2, conf], ...] float32, max_conf).

    Keeps smoke-class boxes with conf >= min_conf, clipped to the processed frame.
    """
    xyxy, conf, cls = (np.asarray(a, np.float64) for a in (xyxy, conf, cls))
    keep = (cls == SMOKE_CLASS) & (conf >= min_conf)
    boxes = []
    for (x1, y1, x2, y2), c in zip(xyxy[keep].reshape(-1, 4), conf[keep], strict=True):
        x1, x2 = np.clip([x1, x2], 0, IMG_W)
        y1, y2 = np.clip([y1, y2], 0, IMG_H)
        if x2 > x1 and y2 > y1:
            boxes.append(np.array([x1, y1, x2, y2, c], np.float32))
    boxes.sort(key=lambda b: -float(b[4]))
    return boxes, float(boxes[0][4]) if boxes else 0.0


def tile_probs_from_boxes(boxes: Iterable[np.ndarray]) -> np.ndarray:
    """[45] float32: for each tile, the highest confidence of any box overlapping it (else 0)."""
    p = np.zeros(N_TILES, np.float32)
    for x1, y1, x2, y2, c in boxes:
        for i in range(N_TILES):
            ty0, tx0, ty1, tx1 = tiles_to_frame_coords(i)
            if x1 < tx1 and x2 > tx0 and y1 < ty1 and y2 > ty0:
                p[i] = max(p[i], c)
    return p


def write_detections(df: pd.DataFrame, out: Path) -> Path:
    """Validate and write C6 with an explicit float32 schema."""
    validate_detections(df)
    table = pa.Table.from_pydict({
        "fire_id": df["fire_id"].tolist(), "offset_s": df["offset_s"].astype(np.int32).tolist(),
        "label": df["label"].astype(np.int8).tolist(),
        "boxes": [[b.tolist() for b in bs] for bs in df["boxes"]],
        "max_conf": df["max_conf"].astype(np.float32).tolist(),
    }, schema=C6_SCHEMA)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    validate_detections(pd.read_parquet(out))
    return out


def _box_array(boxes) -> np.ndarray:
    """C6 boxes cell (list, or object array of arrays after a parquet read) -> [K, 5] float32."""
    return np.array([np.asarray(b, np.float32) for b in boxes], np.float32).reshape(-1, 5)


def detections_to_preds(c6: pd.DataFrame, run_id: str, seed: int) -> pd.DataFrame:
    """C6 -> C5 detector baseline: p_smoke = max_conf, p_tiles from overlapping boxes."""
    return pd.DataFrame({
        "fire_id": c6["fire_id"], "offset_s": c6["offset_s"], "label": c6["label"],
        "p_smoke": c6["max_conf"].astype(np.float32),
        "p_tiles": [tile_probs_from_boxes(_box_array(b)) for b in c6["boxes"]],
        "run_id": run_id, "seed": int(seed),
    })


def predict_frames(weights: str | Path, frames: pd.DataFrame, root: str | Path | None = None,
                   conf: float = 0.05, imgsz: int = 1024, batch: int = 8) -> pd.DataFrame:
    """Run the detector over the given C1 rows; returns one C6 row per frame."""
    from ultralytics import YOLO  # heavy import, only when predicting

    model = YOLO(str(weights))
    rows = []
    for i in range(0, len(frames), batch):
        chunk = frames.iloc[i:i + batch]
        srcs = [str(paths.resolve(p, root)) for p in chunk["proc_path"]]
        for row, res in zip(chunk.itertuples(index=False),
                            model.predict(srcs, conf=conf, imgsz=imgsz, verbose=False),
                            strict=True):
            b = res.boxes
            boxes, max_conf = boxes_to_c6(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                                          b.cls.cpu().numpy(), conf)
            rows.append({"fire_id": row.fire_id, "offset_s": int(row.offset_s),
                         "label": int(row.label), "boxes": boxes,
                         "max_conf": np.float32(max_conf)})
    df = pd.DataFrame(rows)
    df["max_conf"] = df["max_conf"].astype(np.float32)
    return df


def predict_split(weights: str | Path, split: str, root: str | Path | None = None,
                  conf: float = 0.05, imgsz: int = 1024, batch: int = 8) -> pd.DataFrame:
    """Run the detector over every C1 frame of a split; returns C6 rows."""
    return predict_frames(weights, load_frame_index(root, split), root, conf, imgsz, batch)


def write_outputs(c6: pd.DataFrame, frames: pd.DataFrame, run: Path, split: str,
                  seed: int) -> tuple[Path, Path]:
    """Write and validate C6 and the detector C5 (one row per frame in `frames`)."""
    out6 = write_detections(c6, paths.detections_path(run, split))
    preds = detections_to_preds(c6, run.name, seed)
    validate_preds(preds, frames)
    out5 = paths.preds_path(run, split)
    out5.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out5, index=False)
    validate_preds(pd.read_parquet(out5), frames)
    return out6, out5


def main(argv: list[str] | None = None) -> None:
    cfg = OmegaConf.load(paths.configs_dir() / "detector" / "figlib.yaml")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--run", type=Path, default=None, help="runs/<det_run_id> output folder")
    ap.add_argument("--split", default=None, choices=["val", "test", "check", "test2"])
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--seed", type=int, default=int(cfg.seed))
    ap.add_argument("--smoke-test", action="store_true",
                    help="yolo11n from yaml on the first fake val frames (CPU, no download)")
    args = ap.parse_args(argv)
    if args.smoke_test:
        st = cfg.smoke_test
        root = args.data_root or paths.fake_root()
        weights = args.weights or Path(str(st.model))
        split = args.split or "val"
        run = args.run or paths.run_dir("det-smoke-test")
        imgsz = args.imgsz or int(st.imgsz)
        frames = load_frame_index(root, split).iloc[: int(st.n_images)]
    else:
        missing = [n for n in ("weights", "run", "split") if getattr(args, n) is None]
        if missing:
            ap.error("required without --smoke-test: " + ", ".join(f"--{m}" for m in missing))
        root, weights, split, run = args.data_root, args.weights, args.split, args.run
        imgsz = args.imgsz or int(cfg.imgsz)
        frames = load_frame_index(root, split)
    c6 = predict_frames(weights, frames, root, float(cfg.predict_conf), imgsz)
    out6, out5 = write_outputs(c6, frames, run, split, args.seed)
    n_boxes = int(c6["boxes"].map(len).sum())
    print(f"{len(c6)} frames, {n_boxes} smoke boxes >= {float(cfg.predict_conf)}")
    print(f"wrote {out6} and {out5}")


if __name__ == "__main__":
    main()
