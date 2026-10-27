"""Write C5 predictions for one split from a trained temporal run (design doc section 7, C5).

python -m smokesentry.temporal.predict --run runs/<run_id> --split val|test [--data-root DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from smokesentry import paths
from smokesentry.contracts import validate_preds
from smokesentry.temporal.models import build_head
from smokesentry.temporal.windows import TemporalWindowDataset, fire_files_for_split


def load_run(run: str | Path, device: torch.device | str = "cpu"):
    """(model in eval mode, resolved config) from runs/{run_id}/best.pt + config.yaml."""
    run = Path(run)
    cfg = OmegaConf.load(run / "config.yaml")
    ckpt = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model = build_head(cfg, int(cfg.D)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), cfg


@torch.no_grad()
def predict_split(run: str | Path, split: str, data_root: str | Path | None = None,
                  batch_size: int = 256) -> pd.DataFrame:
    """C5 rows (fire_id, offset_s, label, p_smoke, p_tiles [45], run_id, seed) for a split."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_run(run, device)
    ds = TemporalWindowDataset(fire_files_for_split(cfg.encoder_id, split, data_root),
                               int(cfg.T), float(cfg.dt_clip_min))
    parts = []
    for batch in DataLoader(ds, batch_size=batch_size, shuffle=False):
        img_logit, tile_logit = model(batch["x"].to(device), batch["dt"].to(device))
        p_tiles = torch.sigmoid(tile_logit).cpu().numpy().astype(np.float32)
        parts.append(pd.DataFrame({
            "fire_id": list(batch["fire_id"]),
            "offset_s": batch["offset_s"].numpy().astype(np.int32),
            "label": batch["y"].numpy().astype(np.int8),
            "p_smoke": torch.sigmoid(img_logit).cpu().numpy().astype(np.float32),
            "p_tiles": list(p_tiles),
        }))
    df = pd.concat(parts, ignore_index=True)
    df["run_id"] = str(cfg.run_id)
    df["seed"] = int(cfg.seed)
    return df


def write_preds(df: pd.DataFrame, run: str | Path, split: str,
                data_root: str | Path | None = None) -> Path:
    """Validate (against the C1 rows of the split) and write preds_{split}.parquet."""
    frames = pd.read_parquet(paths.frame_index_path(data_root))
    frames = frames[frames["split"] == split]
    validate_preds(df, frames)
    out = paths.preds_path(run, split)
    df.to_parquet(out, index=False)
    validate_preds(pd.read_parquet(out), frames)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help="runs/<run_id> folder")
    ap.add_argument("--split", required=True, choices=["train", "check", "val", "test", "test2"])
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--force", action="store_true", help="rewrite predictions that already exist")
    args = ap.parse_args(argv)
    out = paths.preds_path(args.run, args.split)
    best = args.run / "best.pt"
    fresh = best.is_file() and out.is_file() and out.stat().st_mtime >= best.stat().st_mtime
    if fresh and not args.force:
        print(f"predictions already exist: {out}")
        return
    df = predict_split(args.run, args.split, args.data_root, args.batch_size)
    out = write_preds(df, args.run, args.split, args.data_root)
    print(f"wrote {out}: {len(df)} frames, {df['fire_id'].nunique()} fires, "
          f"mean p_smoke {df['p_smoke'].mean():.3f}")


if __name__ == "__main__":
    main()
