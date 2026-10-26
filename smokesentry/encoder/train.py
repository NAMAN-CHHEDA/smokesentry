"""Train a tile encoder + head on processed frames (design doc section 8.2).

python -m smokesentry.encoder.train [--config mnv3l|dinov2s_frozen|dinov2s_ft] [--data-root DIR]
    [--runs-root runs] [--smoke-test] [key=value ...]

Train frames: split=train. supervision=tiles (default) uses C3 source 0/1/2 and BCE on tiles with
label >= 0. supervision=mil trains every frame: BCE on the max tile logit against the image
label (masks are not public), plus the tile loss wherever a tile label is known.
Model selection: val image F1 with p_img = max tile probability, threshold tuned on val.
Saves runs/{run_id}/best.pt, last.pt, config.yaml and train_log.csv. A later run with the same
name, seed, epochs, supervision and batch skips when DONE exists, or resumes from last.pt.
run_id = encoder-{name}-s{seed}-{yyyymmdd}.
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
from smokesentry.utils import (
    get_git_commit,
    mark_done,
    now_utc_iso,
    seed_everything,
    today_yyyymmdd,
    training_run,
)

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


def mil_loss(logits: torch.Tensor, frame_labels: torch.Tensor, pos_weight: float) -> torch.Tensor:
    """BCE on the max tile logit. logits [B, 45], frame_labels [B]."""
    bag = logits.amax(dim=1)
    return F.binary_cross_entropy_with_logits(
        bag, frame_labels.float(),
        pos_weight=torch.tensor(float(pos_weight), device=bag.device))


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


def _save_last(path: Path, payload: dict) -> None:
    partial = path.with_name("_last.partial")
    torch.save(payload, partial)
    partial.replace(path)


def train(cfg: DictConfig, data_root: str | Path | None = None,
          runs_root: str | Path | None = None, smoke_test: bool = False,
          force: bool = False) -> Path:
    """Train one encoder; returns the run folder. Skips or resumes unless smoke_test or force."""
    if cfg.get("supervision") is None:
        cfg.supervision = "tiles"
    if cfg.get("pos_weight_img") is None:
        cfg.pos_weight_img = 1.0
    st = cfg.smoke_test
    epochs = int(st.epochs if smoke_test else cfg.epochs)
    batch_frames = int(st.batch_frames if smoke_test else cfg.batch_frames)
    workers = int(st.num_workers if smoke_test else cfg.num_workers)
    max_batches = int(st.max_batches) if smoke_test else None
    mil = str(cfg.supervision) == "mil"
    seed_everything(int(cfg.seed))
    run_id = f"encoder-{cfg.name}-s{cfg.seed}-{today_yyyymmdd()}"
    runs = paths.runs_dir(runs_root)
    if smoke_test:
        run, mode = runs / run_id, "new"
    else:
        run, mode = training_run(runs, run_id, f"encoder-{cfg.name}-s{cfg.seed}-", {
            "name": str(cfg.name), "seed": str(int(cfg.seed)), "epochs": str(epochs),
            "supervision": str(cfg.supervision), "batch_frames": str(batch_frames),
        }, force)
        if mode == "skip":
            return run
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.amp) and device.type == "cuda"

    train_ds = FrameDataset(data_root, "train", augment=cfg.augment, known_tiles_only=not mil)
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

    run_id = run.name
    run.mkdir(parents=True, exist_ok=True)
    if mode == "new":
        (run / "DONE").unlink(missing_ok=True)
        resolved = OmegaConf.to_container(cfg, resolve=True)
        resolved.update(run_id=run_id, git_commit=get_git_commit(), smoke_test=smoke_test,
                        data_root=str(paths.data_root(data_root)), created_utc=now_utc_iso(),
                        epochs=epochs, batch_frames=batch_frames)
        OmegaConf.save(OmegaConf.create(resolved), run / "config.yaml")
    else:
        resolved = OmegaConf.to_container(OmegaConf.load(run / "config.yaml"), resolve=True)

    best_f1, bad, start_epoch = -math.inf, 0, 1
    if mode == "resume":
        ckpt = torch.load(run / "last.pt", map_location=device, weights_only=False)
        clf.load_state_dict(ckpt["state_dict"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_f1, bad = float(ckpt["best_f1"]), int(ckpt["bad"])
    if start_epoch > epochs:
        if not smoke_test:
            mark_done(run, f"already at epoch {epochs}")
        print(f"run saved to {run}")
        return run

    fresh_log = mode != "resume" or not (run / "train_log.csv").is_file()
    with open(run / "train_log.csv", "w" if fresh_log else "a", newline="", encoding="utf-8") as fh:
        log = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        if fresh_log:
            log.writeheader()
        for epoch in range(start_epoch, epochs + 1):
            t0 = time.perf_counter()
            clf.train()
            losses = []
            for b, batch in enumerate(train_dl):
                if max_batches is not None and b >= max_batches:
                    break
                tiles = batch["tiles"].to(device)                       # [B, 45, 3, 224, 224]
                bsz = tiles.shape[0]
                labels = batch["tile_labels"].to(device).flatten()      # [B*45]
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    _, logit = clf(tiles.flatten(0, 1))
                    logit = logit.float().view(bsz, -1)                  # [B, 45]
                    loss = tile_loss(logit.flatten(), labels, float(cfg.pos_weight_tile))
                    if mil:
                        loss = loss + mil_loss(logit, batch["label"].to(device),
                                               float(cfg.pos_weight_img))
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
            _save_last(run / "last.pt", {
                "state_dict": clf.state_dict(), "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                "epoch": epoch, "best_f1": best_f1, "bad": bad,
            })
            if bad >= int(cfg.patience):
                print(f"early stop at epoch {epoch} (best val F1 {best_f1:.4f})")
                break
    if not smoke_test and (run / "best.pt").is_file():
        mark_done(run)
    print(f"run saved to {run}")
    return run


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="mnv3l", help="configs/encoder/<name>.yaml")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--runs-root", type=Path, default=None, help="default: <repo>/runs")
    ap.add_argument("--smoke-test", action="store_true", help="1 epoch, 2 batches")
    ap.add_argument("--force", action="store_true", help="train again even if DONE exists")
    args, overrides = ap.parse_known_args(argv)
    bad = [o for o in overrides if "=" not in o]
    if bad:
        ap.error(f"unrecognized arguments: {bad} (overrides must be key=value)")
    train(load_config(args.config, overrides), args.data_root, args.runs_root, args.smoke_test,
          args.force)


if __name__ == "__main__":
    main()
