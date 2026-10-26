"""Write a small contract-valid synthetic dataset to <data-root>/fake (design doc section 8.1).

python scripts/make_fake_data.py [--data-root DIR]

6 fires (2 train, 2 val, 2 test) x 20 frames at offsets -600..+540 s, 2 frames dropped per fire,
processed 1040x1856 JPEGs with a growing gray "smoke" blob over tiles 20 and 21, C1, C3, C4 for
two encoder ids with a learnable signal, and a single-frame C5 baseline. Everything is validated.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from smokesentry import contracts, paths
from smokesentry.data.build_index import finalize_index
from smokesentry.data.tiling import IMG_H, IMG_W, JPEG_QUALITY, N_TILES, tile_origin
from smokesentry.encoder.extract_features import write_baseline_preds
from smokesentry.utils import get_git_commit, now_utc_iso

FIRES = [
    ("20200101_FAKEA_aa-n-mobo-c", "train"),
    ("20200102_FAKEB_bb-e-mobo-c", "train"),
    ("20200103_FAKEC_cc-s-mobo-c", "val"),
    ("20200104_FAKED_dd-w-mobo-m", "val"),
    ("20200105_FAKEE_ee-n-mobo-c", "test"),
    ("20200106_FAKEF_ff-e-mobo-c", "test"),
]
FAKE_ORIG_H, FAKE_ORIG_W = 1536, 2048
FAKE_BASELINE_RUN_ID = "encoder-maxtile-fake-mnv3l-T1-s0-20200101"


def _offsets(cfg, rng: np.random.Generator) -> np.ndarray:
    """All offsets of one fire minus `drop_per_fire` random ones (never the first positive)."""
    offs = cfg.first_offset_s + cfg.step_s * np.arange(cfg.n_frames)
    first_pos = int(np.flatnonzero(offs >= 0)[0])
    candidates = np.setdiff1d(np.arange(cfg.n_frames), [first_pos])
    drop = rng.choice(candidates, size=cfg.drop_per_fire, replace=False)
    return np.delete(offs, drop)


def _signal_box() -> tuple[int, int, int, int]:
    """(y0, x0, y1, x1) region spanned by the signal tiles 20 and 21."""
    (y0, x0), (_, x1) = tile_origin(20), tile_origin(21)
    return y0, x0, y0 + 224, x1 + 224


def _frame_image(background: np.ndarray, noise: np.ndarray, offset_s: int, last_offset: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Smooth-noise background plus, for offset >= 0, a lighter blob that grows with offset."""
    img = background + np.roll(noise, int(rng.integers(0, IMG_W)), axis=1)
    if offset_s >= 0:
        y0, x0, y1, x1 = _signal_box()
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        frac = offset_s / max(last_offset, 1)
        axes = (int(110 + 90 * frac), int(45 + 55 * frac))  # (half-width, half-height)
        roi = img[y0:y1, x0:x1]  # the blob stays inside tiles 20 + 21
        mask = np.zeros(roi.shape[:2], np.float32)
        cv2.ellipse(mask, (cx - x0, cy - y0), axes, 0, 0, 360, 1.0, thickness=-1)
        mask = cv2.GaussianBlur(mask, (31, 31), 0)[..., None]
        img[y0:y1, x0:x1] = roi * (1 - 0.7 * mask) + 215.0 * 0.7 * mask
    return np.clip(img, 0, 255).astype(np.uint8)


def _background(rng: np.random.Generator) -> np.ndarray:
    small = rng.uniform(60, 160, (9, 16, 3)).astype(np.float32)
    return cv2.resize(small, (IMG_W, IMG_H), interpolation=cv2.INTER_CUBIC)


def make_fake_data(data_root: str | Path | None = None) -> Path:
    """Write the fake dataset to <data_root>/fake (replacing it) and return that folder."""
    cfg = OmegaConf.load(paths.configs_dir() / "data.yaml")
    fcfg = cfg.fake
    out = paths.fake_root(data_root)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rng = np.random.default_rng(fcfg.seed)
    signal_tiles = list(fcfg.signal_tiles)

    # Processed frames + C1 rows
    rows = []
    for k, (fire_id, split) in enumerate(FIRES):
        offs = _offsets(fcfg, rng)
        t0 = int(pd.Timestamp(fire_id[:8], tz="UTC").timestamp()) + 12 * 3600
        bg = _background(rng)
        noise = 3.0 * rng.standard_normal(bg.shape, dtype=np.float32)
        frame_dir = paths.processed_frames_dir(out) / fire_id
        frame_dir.mkdir(parents=True)
        for off in map(int, offs):
            img = _frame_image(bg, noise, off, int(offs[-1]), rng)
            cv2.imwrite(str(frame_dir / f"{off}.jpg"), img[..., ::-1],
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            epoch = t0 + k + off
            rows.append({
                "fire_id": fire_id, "camera": fire_id.rsplit("_", 1)[-1], "split": split,
                "offset_s": off, "epoch_s": epoch,
                "raw_path": paths.raw_frame_relpath(fire_id, f"{epoch}_{off:+06d}.jpg"),
                "orig_h": FAKE_ORIG_H, "orig_w": FAKE_ORIG_W,
                "has_mask": split == "train" and off >= 0, "has_box": False,
            })
    frames = finalize_index(pd.DataFrame(rows))
    contracts.validate_frame_index(frames)
    paths.index_dir(out).mkdir(parents=True)
    frames.to_parquet(paths.frame_index_path(out), index=False)
    frames = pd.read_parquet(paths.frame_index_path(out))
    contracts.validate_frame_index(frames)
    pd.DataFrame(FIRES, columns=["fire_id", "split"]).to_csv(paths.fake_split_file(out),
                                                              index=False)

    # C3 tile labels
    n = len(frames)
    labels = np.zeros((n, N_TILES), np.int8)
    source = np.zeros(n, np.int8)
    pos = frames["label"].to_numpy() == 1
    train_pos = pos & (frames["split"].to_numpy() == "train")
    labels[np.ix_(train_pos, signal_tiles)] = 1
    source[train_pos] = 1
    labels[pos & ~train_pos] = -1
    source[pos & ~train_pos] = 3
    c3 = {"frame_ids": frames["frame_id"].to_numpy(dtype=str), "labels": labels, "source": source}
    np.savez(paths.tile_labels_path(out), **c3)
    contracts.validate_tile_labels(paths.tile_labels_path(out), frames)

    # C4 feature caches
    commit = get_git_commit()
    for encoder_id, D in fcfg.encoders.items():
        frng = np.random.default_rng([fcfg.seed, int(D)])
        fdir = paths.features_dir(encoder_id, out)
        fdir.mkdir(parents=True)
        for fire_id, g in frames.groupby("fire_id", sort=True):
            m = len(g)
            feats = frng.normal(0, 1, (m, N_TILES, D)).astype(np.float32)
            is_pos = g["label"].to_numpy() == 1
            feats[np.ix_(is_pos, signal_tiles, np.arange(fcfg.signal_dims))] += (
                fcfg.signal_strength)
            tile_logits = 4.0 * feats[:, :, : fcfg.signal_dims].mean(-1) - 3.0
            path = paths.feature_file(encoder_id, fire_id, out)
            np.savez(
                path,
                feats=feats.astype(np.float16),
                tile_logits=tile_logits.astype(np.float16),
                offset_s=g["offset_s"].to_numpy(np.int32),
                label=g["label"].to_numpy(np.int8),
                tile_labels=labels[g.index.to_numpy()],
                frame_ids=g["frame_id"].to_numpy(dtype=str),
            )
            contracts.validate_feature_file(path, int(D))
        meta = {
            "encoder_id": encoder_id, "arch": f"synthetic ({encoder_id})", "D": int(D),
            "checkpoint": "none (synthetic features)", "input_size": 224,
            "normalization": "imagenet", "preprocess_version": cfg.preprocess_version,
            "git_commit": commit, "created_utc": now_utc_iso(),
        }
        meta_path = paths.feature_meta_path(encoder_id, out)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        contracts.validate_feature_meta(meta_path, int(D))

    # C5 single-frame baseline from the fake-mnv3l tile logits (p_smoke = max tile probability)
    run = paths.run_dir(FAKE_BASELINE_RUN_ID, out / "runs")
    for split in ("val", "test"):
        write_baseline_preds(run, "fake-mnv3l", split, FAKE_BASELINE_RUN_ID, 0, out)
    return out


def summary_table(fake: Path) -> pd.DataFrame:
    """One row per fire: split, frames, positives, max gap, C3 source counts."""
    frames = pd.read_parquet(paths.frame_index_path(fake))
    with np.load(paths.tile_labels_path(fake)) as z:
        frames["source"] = z["source"]
    return frames.groupby("fire_id").agg(
        split=("split", "first"), frames=("frame_id", "size"), positives=("label", "sum"),
        max_gap_s=("prev_gap_s", "max"), masked=("source", lambda s: int((s == 1).sum())),
        unknown=("source", lambda s: int((s == 3).sum())),
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=None,
                    help="data root (default $SMOKESENTRY_DATA); writes <data-root>/fake")
    args = ap.parse_args(argv)
    t = time.perf_counter()
    fake = make_fake_data(args.data_root)
    with pd.option_context("display.width", 120):
        print(summary_table(fake).to_string())
    print(f"\nencoders: {sorted(p.name for p in (fake / 'features').iterdir())}; "
          f"C5 baseline: runs/{FAKE_BASELINE_RUN_ID}")
    print(f"wrote {fake} in {time.perf_counter() - t:.1f}s (all files validated)")


if __name__ == "__main__":
    sys.exit(main())
