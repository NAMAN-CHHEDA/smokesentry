"""Schemas and validators for the interface contracts C1..C8 (design doc section 7).

Every module that writes a contract file calls the matching validator. Each validator raises
AssertionError naming the contract and the problem. Changes here need all four approvals.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from smokesentry.data.tiling import IMG_H, IMG_W, N_TILES

SPLITS = {"train", "check", "val", "test", "omitted", "test2"}

C1_COLUMNS = {
    "frame_id": "string", "fire_id": "string", "camera": "string", "split": "string",
    "frame_idx": "int16", "offset_s": "int32", "epoch_s": "int64", "prev_gap_s": "float32",
    "label": "int8", "raw_path": "string", "proc_path": "string", "orig_h": "int16",
    "orig_w": "int16", "has_mask": "bool", "has_box": "bool",
}
C3_SOURCES = {0: "negative frame", 1: "mask", 2: "box fallback", 3: "no annotation"}
C4_META_KEYS = {
    "encoder_id", "arch", "D", "checkpoint", "input_size", "normalization",
    "preprocess_version", "git_commit", "created_utc",
}
C5_COLUMNS = {"fire_id", "offset_s", "label", "p_smoke", "p_tiles", "run_id", "seed"}
C6_COLUMNS = {"fire_id", "offset_s", "label", "boxes", "max_conf"}
C6_MIN_CONF = 0.05
C8_KEYS = {
    "run_id", "split", "n_fires", "n_frames", "threshold", "accuracy", "precision", "recall",
    "f1", "ttd_smokeynet_min", "n_fires_missed", "alarm", "cloud_fa_rate",
    "latency_ms_per_frame", "git_commit", "created_utc",
}
C8_ALARM_KEYS = {
    "theta", "k", "ttd_mean_min", "ttd_median_min", "pttd_min", "detect_rate_2min",
    "detect_rate_5min", "fa_events", "camera_hours", "fa_per_camera_hour",
}


def _check(cond: Any, contract: str, problem: str) -> None:
    if not bool(cond):
        raise AssertionError(f"[{contract}] {problem}")


def _is_string_col(s: pd.Series) -> bool:
    return pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s)


# --- C1 --------------------------------------------------------------------------------------
def validate_frame_index(df: pd.DataFrame) -> None:
    """C1 index/frames.parquet: columns, dtypes, uniqueness, sorting, label and gap rules."""
    missing = set(C1_COLUMNS) - set(df.columns)
    _check(not missing, "C1", f"missing columns: {sorted(missing)}")
    for col, dtype in C1_COLUMNS.items():
        if dtype == "string":
            _check(_is_string_col(df[col]), "C1",
                   f"column {col} must be string, is {df[col].dtype}")
        else:
            _check(str(df[col].dtype) == dtype, "C1", f"column {col} must be {dtype}, is "
                   f"{df[col].dtype}")
    _check(df["frame_id"].is_unique, "C1", "frame_id not unique")
    bad_splits = set(df["split"]) - SPLITS
    _check(not bad_splits, "C1", f"unknown split values: {sorted(bad_splits)}")
    _check(((df["offset_s"] >= 0).astype("int8") == df["label"]).all(), "C1",
           "label rule broken (label must be 1 iff offset_s >= 0)")
    _check((df["frame_id"] == df["fire_id"] + "/" + df["offset_s"].astype(str)).all(), "C1",
           "frame_id must be '{fire_id}/{offset_s}'")
    _check((df["camera"] == df["fire_id"].str.rsplit("_", n=1).str[-1]).all(), "C1",
           "camera must be the text after the last underscore of fire_id")
    order = df.sort_values(["fire_id", "offset_s"], kind="stable").index
    _check((order == df.index).all(), "C1", "rows must be sorted by fire_id then offset_s")
    _check(df.groupby("fire_id")["split"].nunique().le(1).all(), "C1",
           "a fire must belong to exactly one split")
    for fire_id, g in df.groupby("fire_id", sort=False):
        _check((g["frame_idx"].to_numpy() == np.arange(len(g))).all(), "C1",
               f"frame_idx must be 0..n-1 within fire {fire_id}")
        gaps = g["prev_gap_s"].to_numpy(dtype=np.float64)
        _check(np.isnan(gaps[0]), "C1", f"prev_gap_s must be NaN for the first frame of {fire_id}")
        expect = np.diff(g["offset_s"].to_numpy(dtype=np.float64))
        _check(np.allclose(gaps[1:], expect), "C1",
               f"prev_gap_s must equal offset_s differences within fire {fire_id}")


# --- C3 --------------------------------------------------------------------------------------
def validate_tile_labels(
    tile_labels: str | Path | Mapping[str, np.ndarray], frame_index: pd.DataFrame | None = None
) -> None:
    """C3 index/tile_labels.npz: frame_ids [N] str, labels [N, 45] int8, source [N] int8."""
    if isinstance(tile_labels, str | Path):
        with np.load(tile_labels, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    else:
        data = dict(tile_labels)
    missing = {"frame_ids", "labels", "source"} - set(data)
    _check(not missing, "C3", f"missing keys: {sorted(missing)}")
    fids, labels, source = data["frame_ids"], data["labels"], data["source"]
    n = fids.shape[0]
    _check(fids.ndim == 1 and fids.dtype.kind == "U", "C3", "frame_ids must be a [N] str array")
    _check(labels.shape == (n, N_TILES), "C3", f"labels shape {labels.shape} != ({n}, {N_TILES})")
    _check(labels.dtype == np.int8, "C3", f"labels dtype must be int8, is {labels.dtype}")
    _check(source.shape == (n,) and source.dtype == np.int8, "C3", "source must be [N] int8")
    _check(np.isin(labels, [-1, 0, 1]).all(), "C3", "labels must be in {-1, 0, 1}")
    _check(np.isin(source, list(C3_SOURCES)).all(), "C3", "source must be in {0, 1, 2, 3}")
    _check((labels[source == 0] == 0).all(), "C3", "negative frames (source 0) must be all 0")
    _check((labels[source == 3] == -1).all(), "C3", "source 3 (no annotation) must be all -1")
    known = (source == 1) | (source == 2)
    _check(np.isin(labels[known], [0, 1]).all(), "C3", "mask/box frames must have labels 0 or 1")
    if frame_index is not None:
        _check(n == len(frame_index), "C3", f"{n} rows but C1 has {len(frame_index)}")
        _check((fids == frame_index["frame_id"].to_numpy(dtype=str)).all(), "C3",
               "frame_ids must be in the same order as C1 rows")
        neg = frame_index["label"].to_numpy() == 0
        _check((source[neg] == 0).all(), "C3", "every C1 negative frame must have source 0")
        _check((source[~neg] != 0).all(), "C3", "a C1 positive frame cannot have source 0")


# --- C4 --------------------------------------------------------------------------------------
def validate_feature_file(path: str | Path, D: int) -> None:
    """C4 features/{encoder_id}/{fire_id}.npz: feats [N, 45, D] float16 and friends."""
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        need = {"feats", "tile_logits", "offset_s", "label", "tile_labels", "frame_ids"}
        _check(need <= keys, "C4", f"{Path(path).name} missing keys: {sorted(need - keys)}")
        feats, logits, off = z["feats"], z["tile_logits"], z["offset_s"]
        label, tl, fids = z["label"], z["tile_labels"], z["frame_ids"]
    n = off.shape[0]
    name = Path(path).name
    _check(feats.shape == (n, N_TILES, D), "C4", f"{name} feats shape {feats.shape} != "
           f"({n}, {N_TILES}, {D})")
    _check(feats.dtype == np.float16, "C4", f"{name} feats must be float16, is {feats.dtype}")
    _check(np.isfinite(feats).all(), "C4", f"{name} feats contain NaN/inf")
    _check(logits.shape == (n, N_TILES) and logits.dtype == np.float16, "C4",
           f"{name} tile_logits must be [N, 45] float16")
    _check(off.dtype == np.int32, "C4", f"{name} offset_s must be int32")
    _check(label.shape == (n,) and label.dtype == np.int8, "C4", f"{name} label must be [N] int8")
    _check((label == (off >= 0)).all(), "C4", f"{name} label must be 1 iff offset_s >= 0")
    _check(tl.shape == (n, N_TILES) and tl.dtype == np.int8, "C4",
           f"{name} tile_labels must be [N, 45] int8")
    _check(fids.shape == (n,) and fids.dtype.kind == "U", "C4", f"{name} frame_ids must be [N] str")
    _check(np.all(np.diff(off) > 0), "C4", f"{name} rows must be sorted by offset_s")
    fire_id = Path(path).stem
    _check(all(f == f"{fire_id}/{o}" for f, o in zip(fids, off, strict=True)), "C4",
           f"{name} frame_ids must be '{{fire_id}}/{{offset_s}}' for this fire")


def validate_feature_meta(path: str | Path, D: int | None = None) -> dict:
    """C4 features/{encoder_id}/meta.json. Returns the parsed dict."""
    meta = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = C4_META_KEYS - set(meta)
    _check(not missing, "C4", f"meta.json missing keys: {sorted(missing)}")
    _check(meta["encoder_id"] == Path(path).parent.name, "C4",
           "meta.json encoder_id must equal its folder name")
    _check(isinstance(meta["D"], int) and meta["D"] > 0, "C4", "meta.json D must be a positive int")
    if D is not None:
        _check(meta["D"] == D, "C4", f"meta.json D={meta['D']} but expected {D}")
    return meta


# --- C5 --------------------------------------------------------------------------------------
def validate_preds(df: pd.DataFrame, frame_index: pd.DataFrame | None = None) -> None:
    """C5 runs/{run_id}/preds_{split}.parquet. If C1 rows of the split are given, check coverage."""
    missing = C5_COLUMNS - set(df.columns)
    _check(not missing, "C5", f"missing columns: {sorted(missing)}")
    _check(len(df) > 0, "C5", "no rows")
    _check(df["p_smoke"].dtype == np.float32, "C5", f"p_smoke must be float32, is "
           f"{df['p_smoke'].dtype}")
    _check(df["p_smoke"].between(0, 1).all(), "C5", "p_smoke outside [0, 1]")
    _check(not df.duplicated(["fire_id", "offset_s"]).any(), "C5", "duplicate frames")
    _check(((df["offset_s"] >= 0).astype(int) == df["label"].astype(int)).all(), "C5",
           "label must be 1 iff offset_s >= 0")
    _check(df["run_id"].nunique() == 1, "C5", "exactly one run_id per file")
    tiles = df["p_tiles"].map(lambda v: np.asarray(v, dtype=np.float64))
    _check(tiles.map(lambda v: v.shape == (N_TILES,)).all(), "C5", "p_tiles must have 45 values")
    _check(tiles.map(lambda v: bool(np.all((v >= 0) & (v <= 1)))).all(), "C5",
           "p_tiles outside [0, 1]")
    if frame_index is not None:
        want = set(zip(frame_index["fire_id"], frame_index["offset_s"].astype(int), strict=True))
        have = set(zip(df["fire_id"], df["offset_s"].astype(int), strict=True))
        _check(want == have, "C5", f"must have one row per frame of the split: "
               f"{len(want - have)} missing, {len(have - want)} extra")


# --- C6 --------------------------------------------------------------------------------------
def validate_detections(df: pd.DataFrame) -> None:
    """C6 runs/{det_run_id}/detections_{split}.parquet; boxes in processed-frame pixels."""
    missing = C6_COLUMNS - set(df.columns)
    _check(not missing, "C6", f"missing columns: {sorted(missing)}")
    _check(not df.duplicated(["fire_id", "offset_s"]).any(), "C6", "duplicate frames")
    _check(df["max_conf"].dtype == np.float32, "C6", "max_conf must be float32")
    for boxes, max_conf in zip(df["boxes"], df["max_conf"], strict=True):
        b = np.asarray([np.asarray(x, dtype=np.float64) for x in boxes]).reshape(-1, 5)
        if len(b) == 0:
            _check(max_conf == 0.0, "C6", "max_conf must be 0.0 when there are no boxes")
            continue
        x1, y1, x2, y2, conf = b.T
        _check(((x1 >= 0) & (x2 <= IMG_W) & (y1 >= 0) & (y2 <= IMG_H)).all(), "C6",
               "boxes must lie inside the 1040x1856 processed frame")
        _check(((x2 > x1) & (y2 > y1)).all(), "C6", "boxes must have x2 > x1 and y2 > y1")
        _check(((conf >= C6_MIN_CONF) & (conf <= 1)).all(), "C6",
               f"box confidences must be in [{C6_MIN_CONF}, 1]")
        _check(math.isclose(float(max_conf), float(conf.max()), abs_tol=1e-6), "C6",
               "max_conf must equal the largest box confidence")


# --- C7 --------------------------------------------------------------------------------------
def validate_heatmap(path: str | Path) -> None:
    """C7 runs/{xai_run_id}/heatmaps/{fire_id}/{offset_s}.png: 8-bit gray, 1040x1856."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    _check(img is not None, "C7", f"cannot read {path}")
    _check(img.ndim == 2 and img.shape == (IMG_H, IMG_W), "C7",
           f"heatmap must be grayscale {IMG_H}x{IMG_W}, is {img.shape}")
    _check(img.dtype == np.uint8, "C7", "heatmap must be 8-bit")


# --- C8 --------------------------------------------------------------------------------------
def _num_or_none(v: Any) -> bool:
    return v is None or (isinstance(v, int | float) and not isinstance(v, bool))


def validate_metrics(metrics: Mapping[str, Any] | str | Path) -> None:
    """C8 runs/{run_id}/metrics_{split}.json. NaN is not allowed; use null for 'undefined'."""
    if isinstance(metrics, str | Path):
        metrics = json.loads(Path(metrics).read_text(encoding="utf-8"))
    missing = C8_KEYS - set(metrics)
    _check(not missing, "C8", f"missing keys: {sorted(missing)}")
    _check(metrics["split"] in SPLITS, "C8", f"unknown split {metrics['split']}")
    for key in ("accuracy", "precision", "recall", "f1", "threshold"):
        v = metrics[key]
        _check(_num_or_none(v) and (v is None or 0 <= v <= 1), "C8", f"{key} must be in [0, 1]")
    _check(isinstance(metrics["n_fires"], int) and isinstance(metrics["n_frames"], int), "C8",
           "n_fires and n_frames must be ints")
    _check(_num_or_none(metrics["ttd_smokeynet_min"]), "C8", "ttd_smokeynet_min must be a number")
    alarm = metrics["alarm"]
    missing = C8_ALARM_KEYS - set(alarm)
    _check(not missing, "C8", f"alarm missing keys: {sorted(missing)}")
    _check(isinstance(alarm["k"], int) and alarm["k"] >= 1, "C8", "alarm.k must be an int >= 1")
    _check(isinstance(alarm["fa_events"], int) and alarm["fa_events"] >= 0, "C8",
           "alarm.fa_events must be a non-negative int")
    for key in C8_ALARM_KEYS - {"k", "fa_events"}:
        _check(_num_or_none(alarm[key]), "C8", f"alarm.{key} must be a number or null")
    for key in ("detect_rate_2min", "detect_rate_5min"):
        v = alarm[key]
        _check(v is None or 0 <= v <= 1, "C8", f"alarm.{key} must be in [0, 1]")
    _check(_num_or_none(metrics["cloud_fa_rate"]), "C8", "cloud_fa_rate must be a number or null")
    diag = metrics.get("diagnostics")  # optional block, added 2026-10-27 (collapse diagnosis)
    if diag is not None:
        for key, v in diag.items():
            _check(_num_or_none(v) and (v is None or 0 <= v <= 1), "C8",
                   f"diagnostics.{key} must be a number in [0, 1] or null")
    _check(set(metrics["latency_ms_per_frame"]) == {"cpu", "gpu"}, "C8",
           "latency_ms_per_frame must have keys cpu and gpu")

    def _no_nan(v: Any) -> bool:
        if isinstance(v, Mapping):
            return all(_no_nan(x) for x in v.values())
        return not (isinstance(v, float) and math.isnan(v))

    _check(_no_nan(metrics), "C8", "NaN is not valid JSON; write null instead")
