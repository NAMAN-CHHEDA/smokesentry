"""Extract the C4 feature cache (+ meta.json) with a trained encoder, and the single-frame C5
baseline p_smoke = max sigmoid(tile_logits) (design doc sections 7 and 8.2, tasks MP-4, MP-5).

python -m smokesentry.encoder.extract_features --run runs/<encoder-run> --encoder-id mnv3l-v1
    [--splits train val test ...] [--baseline-splits val test] [--data-root DIR]

Frozen DINOv2 (D=384): init with ``python -m smokesentry.encoder.init_backbone
--config dinov2s_frozen``, then extract with ``--encoder-id dinov2s-frozen-v1``.

Features are computed in eval mode without augmentation, one file per fire, rows sorted by
offset_s, missing frames absent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from smokesentry import paths
from smokesentry.contracts import validate_feature_file, validate_feature_meta, validate_preds
from smokesentry.data.build_index import load_frame_index
from smokesentry.data.datasets import load_frame, normalize_tiles
from smokesentry.data.tile_labels import load_tile_labels
from smokesentry.data.tiling import N_TILES, TILE, frame_to_tiles
from smokesentry.encoder.models import DINO_ENCODER_NAMES, TileClassifier, build_encoder
from smokesentry.utils import get_git_commit, now_utc_iso

ARCH = {"mnv3l": "mobilenet_v3_large", "dinov2s-frozen": "dinov2_vits14",
        "dinov2s-ft4": "dinov2_vits14"}


def encoder_pretrained_for_reload(cfg) -> bool:
    """Choose ``pretrained=`` when rebuilding an encoder before ``load_state_dict``.

    MobileNetV3's architecture is the same with or without ImageNet weights, so reload
    keeps ``pretrained=False`` (checkpoint supplies the weights; no download).

    DINOv2's ``pretrained=False`` path is the offline stub, which is **not**
    state-dict-compatible with a production hub ``dinov2_vits14`` checkpoint. Production
    DINOv2 runs (``name`` in ``DINO_ENCODER_NAMES`` and ``pretrained`` not false) therefore
    request ``pretrained=True`` so torch.hub builds the real backbone, then the checkpoint
    overwrites the weights. Explicit smoke / ``pretrained=false`` configs keep the stub.
    """
    if bool(cfg.get("smoke_test")):
        return False
    if "pretrained" in cfg and not bool(cfg.get("pretrained")):
        return False
    return str(cfg.name) in DINO_ENCODER_NAMES


def load_encoder_run(run: str | Path, device: torch.device | str = "cpu") -> tuple:
    """(TileClassifier in eval mode, config) from runs/{run_id}/best.pt + config.yaml.

    Rebuilds the architecture, then loads the checkpoint. See
    ``encoder_pretrained_for_reload`` for the DINOv2 vs MobileNetV3 ``pretrained`` choice.
    """
    run = Path(run)
    cfg = OmegaConf.load(run / "config.yaml")
    pretrained = encoder_pretrained_for_reload(cfg)
    try:
        clf = TileClassifier(build_encoder(str(cfg.name), pretrained=pretrained))
    except Exception as exc:
        if pretrained and str(cfg.name) in DINO_ENCODER_NAMES:
            raise RuntimeError(
                f"Failed to build the real DINOv2 backbone for run {run} "
                f"(config name={cfg.name!r}, pretrained=True). Production DINOv2 "
                "checkpoints cannot be loaded onto the offline stub. Install "
                "torch.hub facebookresearch/dinov2 weights or use a smoke/offline run. "
                f"Underlying error: {exc}"
            ) from exc
        raise
    ckpt = torch.load(run / "best.pt", map_location=device, weights_only=False)
    clf.load_state_dict(ckpt["state_dict"])
    return clf.to(device).eval(), cfg


@torch.no_grad()
def encode_frames(clf: TileClassifier, proc_paths: list[Path], device: torch.device,
                  batch_frames: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Processed frames -> (feats [N, 45, D] float16, tile_logits [N, 45] float16)."""
    feats, logits = [], []
    for i in range(0, len(proc_paths), batch_frames):
        tiles = torch.stack([frame_to_tiles(load_frame(p)) for p in
                             proc_paths[i:i + batch_frames]])          # [B, 45, 3, 224, 224]
        b = tiles.shape[0]
        f, lg = clf(normalize_tiles(tiles.flatten(0, 1)).to(device))  # [B*45, D], [B*45]
        feats.append(f.view(b, N_TILES, -1).float().cpu().numpy().astype(np.float16))
        logits.append(lg.view(b, N_TILES).float().cpu().numpy().astype(np.float16))
    return np.concatenate(feats), np.concatenate(logits)


def write_feature_file(path: Path, feats: np.ndarray, tile_logits: np.ndarray,
                       fire_frames: pd.DataFrame, tile_labels: np.ndarray) -> None:
    """Write one C4 file (fire_frames: that fire's C1 rows, sorted) and validate it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, feats=feats.astype(np.float16), tile_logits=tile_logits.astype(np.float16),
             offset_s=fire_frames["offset_s"].to_numpy(np.int32),
             label=fire_frames["label"].to_numpy(np.int8),
             tile_labels=tile_labels.astype(np.int8),
             frame_ids=fire_frames["frame_id"].to_numpy(dtype=str))
    validate_feature_file(path, feats.shape[-1])


def write_meta(encoder_id: str, cfg, D: int, checkpoint: str,
               root: str | Path | None = None) -> Path:
    data_cfg = OmegaConf.load(paths.configs_dir() / "data.yaml")
    meta = {
        "encoder_id": encoder_id, "arch": ARCH.get(cfg.name, cfg.name), "D": int(D),
        "checkpoint": checkpoint, "input_size": TILE, "normalization": "imagenet",
        "preprocess_version": data_cfg.preprocess_version, "git_commit": get_git_commit(),
        "created_utc": now_utc_iso(),
        "checkpoint_sha256": (
            hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
            if Path(checkpoint).is_file() else None),
    }
    path = paths.feature_meta_path(encoder_id, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    validate_feature_meta(path, D)
    return path


def extract(run: str | Path, encoder_id: str, splits: list[str] | None = None,
            root: str | Path | None = None, max_fires: int | None = None,
            batch_frames: int = 4, overwrite: bool = False) -> list[Path]:
    """Write C4 for every fire of the given splits (all splits if None). Returns the files.

    A fire whose npz already validates is skipped unless overwrite.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clf, cfg = load_encoder_run(run, device)
    frames = load_frame_index(root)
    c3 = load_tile_labels(root)
    row_of = {f: i for i, f in enumerate(c3["frame_ids"])}
    if splits:
        frames = frames[frames["split"].isin(splits)]
    fires = sorted(frames["fire_id"].unique())[:max_fires]
    written = []
    digest = hashlib.sha256(Path(run, "best.pt").read_bytes()).hexdigest()
    for fire_id in tqdm(fires, desc=f"extract {encoder_id}"):
        path = paths.feature_file(encoder_id, fire_id, root)
        sidecar = path.with_suffix(".sha")
        same_ckpt = sidecar.is_file() and sidecar.read_text(encoding="utf-8").strip() == digest
        if not overwrite and same_ckpt and path.is_file():
            try:
                validate_feature_file(path, clf.encoder.D)
            except (AssertionError, OSError, ValueError, KeyError) as exc:
                print(f"recomputing {fire_id}: {exc}")
            else:
                written.append(path)
                continue
        g = frames[frames["fire_id"] == fire_id].sort_values("offset_s")
        feats, logits = encode_frames(
            clf, [paths.resolve(p, root) for p in g["proc_path"]], device, batch_frames)
        tl = c3["labels"][[row_of[f] for f in g["frame_id"]]]
        write_feature_file(path, feats, logits, g, tl)
        sidecar.write_text(digest + "\n", encoding="utf-8")
        written.append(path)
    write_meta(encoder_id, cfg, clf.encoder.D, Path(run, "best.pt").as_posix(), root)
    return written


def baseline_preds_from_cache(encoder_id: str, frames: pd.DataFrame, run_id: str, seed: int,
                              root: str | Path | None = None) -> pd.DataFrame:
    """Single-frame C5 rows from cached tile logits: p_tiles = sigmoid, p_smoke = max tile prob.

    frames: the C1 rows of one split.
    """
    parts = []
    for fire_id in sorted(frames["fire_id"].unique()):
        with np.load(paths.feature_file(encoder_id, fire_id, root), allow_pickle=False) as z:
            p_tiles = 1.0 / (1.0 + np.exp(-z["tile_logits"].astype(np.float32)))
            offsets = z["offset_s"]
            labels = z["label"]
        parts.append(pd.DataFrame({
            "fire_id": fire_id, "offset_s": offsets, "label": labels,
            "p_smoke": p_tiles.max(1).astype(np.float32),
            "p_tiles": list(p_tiles.astype(np.float32)), "run_id": run_id, "seed": int(seed),
        }))
    df = pd.concat(parts, ignore_index=True)
    validate_preds(df, frames)
    return df


def write_baseline_preds(run: str | Path, encoder_id: str, split: str, run_id: str, seed: int,
                         root: str | Path | None = None, overwrite: bool = False) -> Path:
    """Write runs/{run}/preds_{split}.parquet for the encoder-only baseline, validated."""
    out = paths.preds_path(run, split)
    if out.is_file() and not overwrite:
        print(f"baseline already exists: {out}")
        return out
    frames = load_frame_index(root, split)
    df = baseline_preds_from_cache(encoder_id, frames, run_id, seed, root)
    out = paths.preds_path(run, split)
    Path(run).mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    validate_preds(pd.read_parquet(out), frames)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="runs/<encoder run> folder")
    ap.add_argument("--encoder-id", required=True, help="e.g. mnv3l-v1")
    ap.add_argument("--splits", nargs="*", default=None, help="default: every split in C1")
    ap.add_argument("--baseline-splits", nargs="*", default=["val", "test"])
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--batch-frames", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true", help="recompute features and baselines")
    args = ap.parse_args(argv)
    files = extract(args.run, args.encoder_id, args.splits, args.data_root,
                    batch_frames=args.batch_frames, overwrite=args.overwrite)
    print(f"wrote {len(files)} C4 files to {paths.features_dir(args.encoder_id, args.data_root)}")
    cfg = OmegaConf.load(args.run / "config.yaml")
    for split in args.baseline_splits:
        out = write_baseline_preds(args.run, args.encoder_id, split, str(cfg.run_id),
                                   int(cfg.seed), args.data_root, overwrite=args.overwrite)
        print(f"wrote baseline {out}")


if __name__ == "__main__":
    main()
