"""Train a tile encoder + head on processed frames (design doc section 8.2).

python -m smokesentry.encoder.train [--config mnv3l|dinov2s_frozen|dinov2s_ft] [--data-root DIR]
    [--runs-root runs] [--smoke-test] [key=value ...]

Train frames: split=train with C3 source 0/1/2. Loss: BCEWithLogits(pos_weight) on tiles with
label >= 0. Model selection: val image F1 with p_img = max tile probability, threshold tuned on
val. Saves runs/{run_id}/best.pt, config.yaml and train_log.csv; run_id = encoder-{name}-s{seed}-
{yyyymmdd}.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from smokesentry import paths
from smokesentry.data.datasets import FrameDataset
from smokesentry.encoder.models import TileClassifier, build_encoder
from smokesentry.eval.metrics import best_threshold_on_val, threshold_grid
from smokesentry.utils import get_git_commit, now_utc_iso, seed_everything, today_yyyymmdd

LOG_FIELDS = ["epoch", "train_loss", "val_f1", "val_threshold", "lr_head", "seconds"]


def load_config(name: str = "mnv3l", overrides: list[str] | None = None) -> DictConfig:
    """configs/encoder/{name}.yaml <- dotlist overrides."""
    path = paths.configs_dir() / "encoder" / f"{name}.yaml"
    return OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(list(overrides or [])))


def build_classifier(cfg: DictConfig) -> TileClassifier:
    return TileClassifier(build_encoder(cfg.name, pretrained=bool(cfg.pretrained)))


def param_groups(clf: TileClassifier, cfg: DictConfig) -> list[dict]:
    """Backbone at lr_backbone (skipped if null/frozen), head at lr_head."""
    groups = [{"params": list(clf.head.parameters()), "lr": float(cfg.lr_head), "name": "head"}]
    backbone = [p for p in clf.encoder.parameters() if p.requires_grad]
    if cfg.lr_backbone is None:
        for p in backbone:
            p.requires_grad = False
    elif backbone:
        groups.append({"params": backbone, "lr": float(cfg.lr_backbone), "name": "backbone"})
    return groups


def warmup_cosine(step: int, warmup_steps: int, total_steps: int) -> float:
    """LR multiplier: linear warm-up, then cosine to 0."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def tile_loss(logits: torch.Tensor, labels: torch.Tensor, pos_weight: float) -> torch.Tensor:
    """BCE on tiles with label >= 0. logits, labels: [B*45]."""
    known = labels >= 0
    if not known.any():
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(
        logits[known], labels[known].float(),
        pos_weight=torch.tensor(pos_weight, device=logits.device))


@torch.no_grad()
def frame_probs(clf: TileClassifier, loader: DataLoader, device: torch.device,
                max_batches: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(frame labels [N], p_img [N] = max sigmoid over the 45 tile logits)."""
    clf.eval()
    ys, ps = [], []
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        tiles = batch["tiles"].to(device)                       # [B, 45, 3, 224, 224]
        _, logit = clf(tiles.flatten(0, 1))                     # [B*45]
        ps.append(torch.sigmoid(logit.view(tiles.shape[0], -1)).amax(1).cpu().numpy())
        ys.append(batch["label"].numpy())
    return np.concatenate(ys), np.concatenate(ps)


def train(cfg: DictConfig, data_root: str | Path | None = None,
          runs_root: str | Path | None = None, smoke_test: bool = False) -> Path:
    """Train one encoder; returns the run folder."""
    st = cfg.smoke_test
    epochs = int(st.epochs if smoke_test else cfg.epochs)
    batch_frames = int(st.batch_frames if smoke_test else cfg.batch_frames)
    workers = int(st.num_workers if smoke_test else cfg.num_workers)
    max_batches = int(st.max_batches) if smoke_test else None
    seed_everything(int(cfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.amp) and device.type == "cuda"

    train_ds = FrameDataset(data_root, "train", augment=cfg.augment, known_tiles_only=True)
    val_ds = FrameDataset(data_root, "val", max_frames=int(st.max_val_frames) if smoke_test
                          else None)
    gen = torch.Generator().manual_seed(int(cfg.seed))
    train_dl = DataLoader(train_ds, batch_size=batch_frames, shuffle=True, generator=gen,
                          num_workers=workers)
    val_dl = DataLoader(val_ds, batch_size=batch_frames, shuffle=False, num_workers=workers)

    clf = build_classifier(cfg).to(device)
    opt = torch.optim.AdamW(param_groups(clf, cfg), weight_decay=float(cfg.weight_decay))
    steps_per_epoch = min(len(train_dl), max_batches or len(train_dl))
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: warmup_cosine(s, int(cfg.warmup_epochs) * steps_per_epoch, total))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grid = threshold_grid(**cfg.threshold_grid)

    run_id = f"encoder-{cfg.name}-s{cfg.seed}-{today_yyyymmdd()}"
    run = paths.run_dir(run_id, runs_root)
    run.mkdir(parents=True, exist_ok=True)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    resolved.update(run_id=run_id, git_commit=get_git_commit(), smoke_test=smoke_test,
                    data_root=str(paths.data_root(data_root)), created_utc=now_utc_iso())
    OmegaConf.save(OmegaConf.create(resolved), run / "config.yaml")

    best_f1, bad = -math.inf, 0
    with open(run / "train_log.csv", "w", newline="", encoding="utf-8") as fh:
        log = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        log.writeheader()
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            clf.train()
            losses = []
            for b, batch in enumerate(train_dl):
                if max_batches is not None and b >= max_batches:
                    break
                tiles = batch["tiles"].to(device).flatten(0, 1)        # [B*45, 3, 224, 224]
                labels = batch["tile_labels"].to(device).flatten()     # [B*45]
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    _, logit = clf(tiles)
                    loss = tile_loss(logit.float(), labels, float(cfg.pos_weight_tile))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                losses.append(loss.item())
            y, p = frame_probs(clf, val_dl, device)
            thr, f1 = best_threshold_on_val(y, p, grid)
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_f1": f1,
                   "val_threshold": thr, "lr_head": opt.param_groups[0]["lr"],
                   "seconds": time.perf_counter() - t0}
            log.writerow(row)
            fh.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in row.items()))
            if f1 > best_f1:
                best_f1, bad = f1, 0
                torch.save({"state_dict": clf.state_dict(), "config": resolved, "epoch": epoch,
                            "val_f1": f1, "val_threshold": thr}, run / "best.pt")
            else:
                bad += 1
                if bad >= int(cfg.patience):
                    print(f"early stop at epoch {epoch} (best val F1 {best_f1:.4f})")
                    break
    print(f"run saved to {run}")
    return run


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="mnv3l", help="configs/encoder/<name>.yaml")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--runs-root", type=Path, default=None, help="default: <repo>/runs")
    ap.add_argument("--smoke-test", action="store_true", help="1 epoch, 2 batches")
    args, overrides = ap.parse_known_args(argv)
    bad = [o for o in overrides if "=" not in o]
    if bad:
        ap.error(f"unrecognized arguments: {bad} (overrides must be key=value)")
    train(load_config(args.config, overrides), args.data_root, args.runs_root, args.smoke_test)


if __name__ == "__main__":
    main()
