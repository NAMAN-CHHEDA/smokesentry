"""Train a temporal head on cached C4 features (design doc section 8.3).

python -m smokesentry.temporal.train [--data-root DIR] [--runs-root runs] [--smoke-test]
    [key=value ...]          e.g. encoder_id=mnv3l-v1 temporal=cfc T=4 seed=1

Config: configs/temporal/base.yaml, then configs/temporal/{temporal}.yaml, then CLI overrides.
Saves runs/{run_id}/best.pt, config.yaml (with git_commit) and train_log.csv, where
run_id = temporal-{temporal}-{encoder_id}-T{T}-s{seed}-{yyyymmdd}.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from smokesentry import paths
from smokesentry.contracts import validate_feature_meta
from smokesentry.eval.metrics import f1_score
from smokesentry.temporal.models import SmokeSentryHead, build_head
from smokesentry.temporal.windows import TemporalWindowDataset, fire_files_for_split
from smokesentry.utils import get_git_commit, now_utc_iso, seed_everything, today_yyyymmdd

LOG_FIELDS = ["epoch", "train_loss", "val_loss", "val_f1", "lr", "seconds"]


def load_config(overrides: list[str] | None = None) -> DictConfig:
    """base.yaml <- {temporal}.yaml <- dotlist overrides (key=value)."""
    cdir = paths.configs_dir() / "temporal"
    cli = OmegaConf.from_dotlist(list(overrides or []))
    cfg = OmegaConf.load(cdir / "base.yaml")
    kind = cli.get("temporal", cfg.temporal)
    kind_file = cdir / f"{kind}.yaml"
    if not kind_file.is_file():
        raise ValueError(f"unknown temporal kind {kind!r} (no {kind_file})")
    return OmegaConf.merge(cfg, OmegaConf.load(kind_file), cli)


def make_run_id(cfg: DictConfig, date: str | None = None) -> str:
    """temporal-{temporal}-{encoder_id}-T{T}[-{run_tag}]-s{seed}-{yyyymmdd}.

    run_tag (e.g. "nots" for cfc_timespans=false) keeps ablation runs from overwriting the
    main run with the same temporal/T/seed; it sits before the seed so report_tables still groups
    seeds together.
    """
    tag = f"-{cfg.run_tag}" if cfg.get("run_tag") else ""
    return (f"temporal-{cfg.temporal}-{cfg.encoder_id}-T{cfg.T}{tag}-s{cfg.seed}-"
            f"{date or today_yyyymmdd()}")


def compute_loss(img_logit: torch.Tensor, tile_logit: torch.Tensor, batch: dict,
                 cfg: DictConfig) -> torch.Tensor:
    """BCE(image, pos_weight_img) + tile_loss_weight * BCE(tiles with label >= 0,
    pos_weight_tile). img_logit [B], tile_logit [B, 45]."""
    dev = img_logit.device
    img_loss = F.binary_cross_entropy_with_logits(
        img_logit, batch["y"].float(),
        pos_weight=torch.tensor(float(cfg.pos_weight_img), device=dev))
    known = batch["y_tiles"] >= 0
    tile_loss = (F.binary_cross_entropy_with_logits(
        tile_logit[known], batch["y_tiles"][known].float(),
        pos_weight=torch.tensor(float(cfg.pos_weight_tile), device=dev))
        if known.any() else img_logit.new_zeros(()))
    return img_loss + float(cfg.tile_loss_weight) * tile_loss


def _to(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def evaluate(model: SmokeSentryHead, loader: DataLoader, cfg: DictConfig, device: torch.device,
             max_batches: int | None = None) -> tuple[float, float]:
    """(mean val loss, image F1 at cfg.val_threshold)."""
    model.eval()
    losses, ys, ps = [], [], []
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        batch = _to(batch, device)
        img_logit, tile_logit = model(batch["x"], batch["dt"])
        losses.append(float(compute_loss(img_logit, tile_logit, batch, cfg)))
        ys.append(batch["y"].cpu().numpy())
        ps.append(torch.sigmoid(img_logit).cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return float(np.mean(losses)), f1_score(y, p, float(cfg.val_threshold))


def train(cfg: DictConfig, data_root: str | Path | None = None,
          runs_root: str | Path | None = None, smoke_test: bool = False) -> Path:
    """Train one temporal head; returns the run folder."""
    if smoke_test:
        cfg.epochs = cfg.smoke_test.epochs
    max_batches = int(cfg.smoke_test.max_batches) if smoke_test else None
    seed_everything(int(cfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta_path = paths.feature_meta_path(cfg.encoder_id, data_root)
    meta = validate_feature_meta(meta_path)
    train_ds = TemporalWindowDataset(fire_files_for_split(cfg.encoder_id, "train", data_root),
                                     int(cfg.T), float(cfg.dt_clip_min))
    val_ds = TemporalWindowDataset(fire_files_for_split(cfg.encoder_id, "val", data_root),
                                   int(cfg.T), float(cfg.dt_clip_min))
    gen = torch.Generator().manual_seed(int(cfg.seed))
    train_dl = DataLoader(train_ds, batch_size=int(cfg.batch_size), shuffle=True, generator=gen,
                          num_workers=int(cfg.num_workers))
    val_dl = DataLoader(val_ds, batch_size=int(cfg.batch_size), shuffle=False,
                        num_workers=int(cfg.num_workers))

    model = build_head(cfg, meta["D"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr),
                            weight_decay=float(cfg.weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(cfg.epochs))

    run_id = make_run_id(cfg)
    run = paths.run_dir(run_id, runs_root)
    if (run / "best.pt").exists():
        print(f"WARNING: overwriting existing run {run} (set run_tag=... to keep both)")
    run.mkdir(parents=True, exist_ok=True)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    resolved.update(run_id=run_id, D=meta["D"], git_commit=get_git_commit(),
                    encoder_meta_sha256=hashlib.sha256(meta_path.read_bytes()).hexdigest(),
                    data_root=str(paths.data_root(data_root)), smoke_test=smoke_test,
                    created_utc=now_utc_iso())
    OmegaConf.save(OmegaConf.create(resolved), run / "config.yaml")

    best_f1, bad_epochs = -math.inf, 0
    with open(run / "train_log.csv", "w", newline="", encoding="utf-8") as fh:
        log = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        log.writeheader()
        for epoch in range(1, int(cfg.epochs) + 1):
            t0 = time.perf_counter()
            model.train()
            losses = []
            for b, batch in enumerate(train_dl):
                if max_batches is not None and b >= max_batches:
                    break
                batch = _to(batch, device)
                img_logit, tile_logit = model(batch["x"], batch["dt"])
                loss = compute_loss(img_logit, tile_logit, batch, cfg)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip))
                opt.step()
                losses.append(loss.item())
            lr = opt.param_groups[0]["lr"]
            sched.step()
            val_loss, val_f1 = evaluate(model, val_dl, cfg, device, max_batches)
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss,
                   "val_f1": val_f1, "lr": lr, "seconds": time.perf_counter() - t0}
            log.writerow(row)
            fh.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in row.items()))
            if val_f1 > best_f1:
                best_f1, bad_epochs = val_f1, 0
                torch.save({"state_dict": model.state_dict(), "config": resolved,
                            "epoch": epoch, "val_f1": val_f1}, run / "best.pt")
            else:
                bad_epochs += 1
                if bad_epochs >= int(cfg.patience):
                    print(f"early stop at epoch {epoch} (best val F1 {best_f1:.4f})")
                    break
    print(f"run saved to {run}")
    return run


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--runs-root", type=Path, default=None, help="default: <repo>/runs")
    ap.add_argument("--smoke-test", action="store_true", help="2 epochs, a few batches")
    args, overrides = ap.parse_known_args(argv)
    bad = [o for o in overrides if "=" not in o]
    if bad:
        ap.error(f"unrecognized arguments: {bad} (overrides must be key=value)")
    train(load_config(overrides), args.data_root, args.runs_root, args.smoke_test)


if __name__ == "__main__":
    main()
