"""Train the tile classifier head on a frozen C4 feature cache (design doc tip, M-3).

python -m smokesentry.encoder.train_head_on_cache --encoder-id dinov2s-frozen-v1
    --backbone-run runs/<init-or-encoder-run> [--config dinov2s_frozen] [--data-root DIR]
    [--runs-root runs] [--smoke-test] [key=value ...]

Loads cached tile embeddings [N, 45, D], trains TileClassifier.make_head(D) with the same
weak-supervision recipe as ``encoder.train`` (tile BCE on known labels + frame MIL when
``supervision=mil``, the default here). AdamW at lr_head; best.pt by val image AP. Never
tunes on test. Outside --smoke-test, --backbone-run is required so best.pt embeds the real
backbone rather than the offline stub.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

from smokesentry import paths
from smokesentry.contracts import validate_feature_meta, validate_preds
from smokesentry.data.build_index import load_frame_index
from smokesentry.data.tiling import N_TILES
from smokesentry.encoder.extract_features import ARCH, load_encoder_run
from smokesentry.encoder.models import DinoV2Tile, TileClassifier, build_encoder
from smokesentry.encoder.train import (
    LOG_FIELDS,
    load_config,
    mil_loss,
    mil_pool,
    mil_r_from_cfg,
    select_score,
    tile_loss,
    warmup_cosine,
)
from smokesentry.eval.metrics import best_threshold_on_val, ranking_metrics, threshold_grid
from smokesentry.utils import (
    get_git_commit,
    loss_keep_mask,
    mark_done,
    now_utc_iso,
    seed_everything,
    today_yyyymmdd,
    training_run,
)

# Canonical run-identity flag (string, matching other training_run expect values).
CACHE_HEAD_FLAG = "1"


class CachedTileFrames(Dataset):
    """One row per frame from a C4 cache split: feats [45, D], tile_labels, frame label, offset."""

    def __init__(self, encoder_id: str, split: str, root: str | Path | None = None,
                 max_frames: int | None = None) -> None:
        frames = load_frame_index(root, split)
        feats, tile_y, frame_y, offsets = [], [], [], []
        for fire_id in sorted(frames["fire_id"].unique()):
            path = paths.feature_file(encoder_id, fire_id, root)
            with np.load(path, allow_pickle=False) as z:
                feats.append(z["feats"].astype(np.float32))
                tile_y.append(z["tile_labels"].astype(np.int8))
                frame_y.append(z["label"].astype(np.int8))
                offsets.append(z["offset_s"].astype(np.int32))
        self.feats = np.concatenate(feats)          # [N, 45, D]
        self.tile_labels = np.concatenate(tile_y)
        self.labels = np.concatenate(frame_y)
        self.offsets = np.concatenate(offsets)
        if max_frames is not None:
            self.feats = self.feats[:max_frames]
            self.tile_labels = self.tile_labels[:max_frames]
            self.labels = self.labels[:max_frames]
            self.offsets = self.offsets[:max_frames]
        self.D = int(self.feats.shape[-1])

    def __len__(self) -> int:
        return int(self.feats.shape[0])

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {
            "feats": torch.from_numpy(self.feats[i]),                 # [45, D]
            "tile_labels": torch.from_numpy(self.tile_labels[i]),     # [45]
            "label": torch.tensor(int(self.labels[i]), dtype=torch.int64),
            "offset_s": torch.tensor(int(self.offsets[i]), dtype=torch.int64),
        }


def require_backbone_run(smoke_test: bool, backbone_run: str | Path | None) -> None:
    """Production runs must pass --backbone-run; smoke-test may use the offline stub."""
    if not smoke_test and backbone_run is None:
        raise ValueError(
            "--backbone-run is required outside --smoke-test so best.pt embeds the real "
            "DINOv2 (or other) backbone instead of the offline stub")


def cache_head_expect(cfg: DictConfig, encoder_id: str, epochs: int, batch_frames: int,
                      metric: str, min_pos, mil_r: float | None, supervision: str
                      ) -> dict[str, str]:
    """Identity dict for training_run / skip detection (all string values)."""
    return {
        "name": str(cfg.name), "seed": str(int(cfg.seed)), "epochs": str(epochs),
        "encoder_id": encoder_id, "batch_frames": str(batch_frames),
        "select_metric": metric, "min_pos_offset_s": str(min_pos),
        "mil_r": str(mil_r), "supervision": supervision, "cache_head": CACHE_HEAD_FLAG,
    }


def _classifier_with_head(cfg_name: str, head: nn.Module,
                          backbone_run: str | Path | None = None) -> TileClassifier:
    """TileClassifier with backbone from ``backbone_run`` or an offline stub, plus trained head."""
    if backbone_run is not None:
        clf, _ = load_encoder_run(backbone_run, "cpu")
    else:
        enc = build_encoder(str(cfg_name), pretrained=False)
        for p in enc.parameters():
            p.requires_grad = False
        clf = TileClassifier(enc)
    clf.head.load_state_dict(head.state_dict())
    return clf


def _save_last(path: Path, payload: dict) -> None:
    partial = path.with_name("_last.partial")
    torch.save(payload, partial)
    partial.replace(path)


@torch.no_grad()
def frame_probs_from_cache(head: nn.Module, loader: DataLoader, device: torch.device,
                           max_batches: int | None = None, r: float | None = None
                           ) -> tuple[np.ndarray, np.ndarray]:
    """(frame labels [N], p_img [N] = sigmoid of pooled tile logits; max if r is None)."""
    head.eval()
    ys, ps = [], []
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        feats = batch["feats"].to(device)                       # [B, 45, D]
        bsz = feats.shape[0]
        logit = head(feats.flatten(0, 1)).squeeze(-1).float().view(bsz, -1)
        ps.append(torch.sigmoid(mil_pool(logit, r)).cpu().numpy())
        ys.append(batch["label"].numpy())
    return np.concatenate(ys), np.concatenate(ps)


@torch.no_grad()
def baseline_from_head(head: nn.Module, encoder_id: str, frames: pd.DataFrame,
                       run_id: str, seed: int, root: str | Path | None,
                       device: torch.device) -> pd.DataFrame:
    """C5 rows: p_tiles = sigmoid(head(feats)), p_smoke = max tile prob."""
    head.eval()
    parts = []
    for fire_id in sorted(frames["fire_id"].unique()):
        with np.load(paths.feature_file(encoder_id, fire_id, root), allow_pickle=False) as z:
            feats = torch.from_numpy(z["feats"].astype(np.float32)).to(device)
            n = feats.shape[0]
            logit = head(feats.flatten(0, 1)).squeeze(-1).float().view(n, N_TILES)
            p_tiles = torch.sigmoid(logit).cpu().numpy().astype(np.float32)
            offsets, labels = z["offset_s"], z["label"]
        parts.append(pd.DataFrame({
            "fire_id": fire_id, "offset_s": offsets, "label": labels,
            "p_smoke": p_tiles.max(1).astype(np.float32),
            "p_tiles": list(p_tiles), "run_id": run_id, "seed": int(seed),
        }))
    df = pd.concat(parts, ignore_index=True)
    validate_preds(df, frames)
    return df


def train_head_on_cache(cfg: DictConfig, encoder_id: str,
                        data_root: str | Path | None = None,
                        runs_root: str | Path | None = None,
                        smoke_test: bool = False, force: bool = False,
                        write_baseline: bool = True,
                        backbone_run: str | Path | None = None) -> Path:
    """Train head on C4 cache with tile + MIL losses; returns the run folder."""
    require_backbone_run(smoke_test, backbone_run)
    if cfg.get("supervision") is None:
        cfg.supervision = "mil"  # cache-head default: weak image labels (masks not public)
    if cfg.get("pos_weight_img") is None:
        cfg.pos_weight_img = 1.0
    st = cfg.smoke_test
    epochs = int(st.epochs if smoke_test else cfg.epochs)
    batch_frames = int(st.batch_frames if smoke_test else cfg.batch_frames)
    workers = int(st.num_workers if smoke_test else cfg.num_workers)
    max_batches = int(st.max_batches) if smoke_test else None
    max_val = int(st.max_val_frames) if smoke_test else None
    mil = str(cfg.supervision) == "mil"
    mil_r = mil_r_from_cfg(cfg)
    metric = str(cfg.get("select_metric", "ap"))
    min_pos = cfg.get("labels", {}).get("min_pos_offset_s") if cfg.get("labels") else None
    seed_everything(int(cfg.seed))

    meta = validate_feature_meta(paths.feature_meta_path(encoder_id, data_root))
    D = int(meta["D"])
    if (not smoke_test) and "dinov2" in encoder_id and D != DinoV2Tile.D:
        raise ValueError(f"expected D={DinoV2Tile.D} for DINOv2 cache, got D={D}")

    run_id = f"encoder-{cfg.name}-cachehead-s{cfg.seed}-{today_yyyymmdd()}"
    runs = paths.runs_dir(runs_root)
    expect = cache_head_expect(cfg, encoder_id, epochs, batch_frames, metric, min_pos, mil_r,
                               str(cfg.supervision))
    if smoke_test:
        run, mode = runs / run_id, "new"
    else:
        run, mode = training_run(
            runs, run_id, f"encoder-{cfg.name}-cachehead-s{cfg.seed}-", expect, force)
        if mode == "skip":
            return run

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = CachedTileFrames(encoder_id, "train", data_root,
                                max_frames=max_val if smoke_test else None)
    val_ds = CachedTileFrames(encoder_id, "val", data_root, max_frames=max_val)
    if train_ds.D != D:
        raise ValueError(f"cache D={train_ds.D} != meta D={D}")
    gen = torch.Generator().manual_seed(int(cfg.seed))
    train_dl = DataLoader(train_ds, batch_size=batch_frames, shuffle=True, generator=gen,
                          num_workers=workers)
    val_dl = DataLoader(val_ds, batch_size=batch_frames, shuffle=False, num_workers=workers)

    head = TileClassifier.make_head(D).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=float(cfg.lr_head),
                            weight_decay=float(cfg.weight_decay))
    steps_per_epoch = min(len(train_dl), max_batches or len(train_dl))
    total = max(1, epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: warmup_cosine(s, int(cfg.warmup_epochs) * steps_per_epoch, total))
    grid = threshold_grid(**cfg.threshold_grid)

    run.mkdir(parents=True, exist_ok=True)
    if mode == "new":
        (run / "DONE").unlink(missing_ok=True)
        resolved = OmegaConf.to_container(cfg, resolve=True)
        resolved.update(
            run_id=run.name, git_commit=get_git_commit(), smoke_test=smoke_test,
            data_root=str(paths.data_root(data_root)), created_utc=now_utc_iso(),
            epochs=epochs, batch_frames=batch_frames, select_metric=metric,
            min_pos_offset_s=min_pos, encoder_id=encoder_id,
            cache_head=CACHE_HEAD_FLAG, mil_r=mil_r, supervision=str(cfg.supervision),
            D=D, arch=ARCH.get(str(cfg.name), meta.get("arch", cfg.name)),
            backbone_run=None if backbone_run is None else Path(backbone_run).as_posix(),
        )
        OmegaConf.save(OmegaConf.create(resolved), run / "config.yaml")
    else:
        resolved = OmegaConf.to_container(OmegaConf.load(run / "config.yaml"), resolve=True)

    best, bad, start_epoch = -math.inf, 0, 1
    if mode == "resume":
        ckpt = torch.load(run / "last.pt", map_location=device, weights_only=False)
        head.load_state_dict(ckpt["state_dict"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best, bad = float(ckpt["best_score"]), int(ckpt["bad"])

    fresh_log = mode != "resume" or not (run / "train_log.csv").is_file()
    with open(run / "train_log.csv", "w" if fresh_log else "a", newline="", encoding="utf-8") as fh:
        log = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        if fresh_log:
            log.writeheader()
        for epoch in range(start_epoch, epochs + 1):
            t0 = time.perf_counter()
            head.train()
            losses = []
            for b, batch in enumerate(train_dl):
                if max_batches is not None and b >= max_batches:
                    break
                feats = batch["feats"].to(device)                       # [B, 45, D]
                bsz = feats.shape[0]
                frame_y = batch["label"].to(device)
                keep = loss_keep_mask(frame_y, batch["offset_s"].to(device), min_pos)
                tile_y = batch["tile_labels"].to(device).clone()
                tile_y[~keep] = -1  # early positives: excluded from tile loss
                logit = head(feats.flatten(0, 1)).squeeze(-1).float().view(bsz, -1)
                # Same recipe as encoder.train: tile BCE on known labels, plus MIL on kept frames.
                loss = tile_loss(logit.flatten(), tile_y.flatten(), float(cfg.pos_weight_tile))
                if mil:
                    loss = loss + mil_loss(logit[keep], frame_y[keep],
                                           float(cfg.pos_weight_img), mil_r)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                losses.append(loss.item())
            y, p = frame_probs_from_cache(head, val_dl, device, r=mil_r)
            thr, f1 = best_threshold_on_val(y, p, grid)
            ap = ranking_metrics(y, p)["average_precision"]
            score = select_score(metric, ap, f1)
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else 0.0,
                   "val_ap": float("nan") if ap is None else ap, "val_f1": f1,
                   "val_threshold": thr, "lr_head": opt.param_groups[0]["lr"],
                   "seconds": time.perf_counter() - t0}
            log.writerow(row)
            fh.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in row.items()))
            if score > best:
                best, bad = score, 0
                clf = _classifier_with_head(str(cfg.name), head, backbone_run)
                torch.save({"state_dict": clf.state_dict(), "head_state_dict": head.state_dict(),
                            "config": resolved, "epoch": epoch, "val_ap": ap, "val_f1": f1,
                            "val_threshold": thr, "select_metric": metric,
                            "encoder_id": encoder_id, "D": D,
                            "backbone_run": resolved.get("backbone_run"),
                            }, run / "best.pt")
            else:
                bad += 1
            _save_last(run / "last.pt", {
                "state_dict": head.state_dict(), "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(), "epoch": epoch, "best_score": best, "bad": bad,
            })
            if bad >= int(cfg.patience):
                print(f"early stop at epoch {epoch} (best val {metric} {best:.4f})")
                break
    if not smoke_test and (run / "best.pt").is_file():
        mark_done(run)
    if write_baseline and (run / "best.pt").is_file():
        frames = load_frame_index(data_root, "val")
        out = paths.preds_path(run, "val")
        df = baseline_from_head(head, encoder_id, frames, run.name, int(cfg.seed),
                                data_root, device)
        df.to_parquet(out, index=False)
        print(f"wrote baseline {out}")
    print(f"run saved to {run}")
    return run


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder-id", default=None,
                    help="C4 encoder id (default: dinov2s-frozen-v1; smoke: fake-dinov2s)")
    ap.add_argument("--config", default="dinov2s_frozen", help="configs/encoder/<name>.yaml")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--runs-root", type=Path, default=None, help="default: <repo>/runs")
    ap.add_argument("--smoke-test", action="store_true", help="1 epoch, few batches, fake cache")
    ap.add_argument("--force", action="store_true", help="train again even if DONE exists")
    ap.add_argument("--no-baseline", action="store_true", help="skip writing preds_val.parquet")
    ap.add_argument("--backbone-run", type=Path, default=None,
                    help="required outside --smoke-test: run whose backbone is copied into best.pt")
    args, overrides = ap.parse_known_args(argv)
    bad = [o for o in overrides if "=" not in o]
    if bad:
        ap.error(f"unrecognized arguments: {bad} (overrides must be key=value)")
    try:
        require_backbone_run(args.smoke_test, args.backbone_run)
    except ValueError as exc:
        ap.error(str(exc))
    encoder_id = args.encoder_id or ("fake-dinov2s" if args.smoke_test else "dinov2s-frozen-v1")
    train_head_on_cache(
        load_config(args.config, overrides), encoder_id, args.data_root, args.runs_root,
        args.smoke_test, args.force, write_baseline=not args.no_baseline,
        backbone_run=args.backbone_run)


if __name__ == "__main__":
    main()
