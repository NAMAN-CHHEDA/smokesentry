"""Train a temporal head on cached C4 features (design doc section 8.3).

python -m smokesentry.temporal.train [--data-root DIR] [--runs-root runs] [--smoke-test]
    [key=value ...]          e.g. encoder_id=mnv3l-v1 temporal=cfc T=4 seed=1

Config: configs/temporal/base.yaml, then configs/temporal/{temporal}.yaml, then CLI overrides.
Saves runs/{run_id}/best.pt, config.yaml (with git_commit) and train_log.csv, where
run_id = temporal-{temporal}-{encoder_id}-T{T}-s{seed}-{yyyymmdd}.
Early stopping and best.pt use val average precision (select_metric: ap; f1 = F1 at
val_threshold, the old rule). labels.min_pos_offset_s drops early positives from the training
loss only. temporal_input auto resolves to both (feats + deltas) when T >= 2, else feats.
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
from torch.utils.data import DataLoader, WeightedRandomSampler

from smokesentry import paths
from smokesentry.contracts import validate_feature_meta
from smokesentry.eval.metrics import f1_score, ranking_metrics
from smokesentry.temporal.models import SmokeSentryHead, build_head, resolve_temporal_input
from smokesentry.temporal.windows import (
    TemporalWindowDataset,
    balanced_sample_weights,
    fire_files_for_split,
)
from smokesentry.utils import (
    get_git_commit,
    loss_keep_mask,
    mark_done,
    now_utc_iso,
    seed_everything,
    today_yyyymmdd,
    training_run,
)

LOG_FIELDS = ["epoch", "train_loss", "val_loss", "val_ap", "val_f1", "lr", "seconds"]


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


def min_pos_offset(cfg: DictConfig) -> float | None:
    labels = cfg.get("labels")
    return None if labels is None else labels.get("min_pos_offset_s")


def rank_weight(cfg: DictConfig) -> float:
    """Weight of the pairwise ranking loss (N-6 fallback b); 0 = off."""
    return float(cfg.get("rank_weight") or 0.0)


def fallback_flags(cfg: DictConfig) -> dict[str, str]:
    """The N-6 fallback settings that differ from configs/temporal/base.yaml, as {key: str}.

    Empty when every flag is off (the PR #2 recipe). topk only counts with image_pool=topk.
    """
    base = OmegaConf.load(paths.configs_dir() / "temporal" / "base.yaml")
    out = {}
    for key in ("balance_pre_post", "rank_weight", "image_pool"):
        if cfg.get(key) != base.get(key):
            out[key] = str(cfg.get(key))
    if cfg.get("image_pool") == "topk" and cfg.get("topk") != base.get("topk"):
        out["topk"] = str(cfg.get("topk"))
    if min_pos_offset(cfg) != base.labels.min_pos_offset_s:
        out["labels.min_pos_offset_s"] = str(min_pos_offset(cfg))
    return out


def require_run_tag(cfg: DictConfig) -> None:
    """A non-default fallback flag needs run_tag: run ids carry no flag values, so without a tag
    two variants trained on the same day would share a run id and overwrite each other."""
    flags = fallback_flags(cfg)
    if flags and not cfg.get("run_tag"):
        raise ValueError(f"fallback flags {flags} need a run_tag (e.g. run_tag=rank) so this run "
                         "does not overwrite or resume a run with other settings")


def run_identity(cfg: DictConfig) -> dict[str, str]:
    """The settings that make two runs "the same run" for skip / resume, as strings compared with
    a saved config.yaml (utils.training_run). cfg.temporal_input must already be resolved.

    Fallback flags join only when non-default, so runs started before those keys existed (no such
    keys in their config.yaml) still resume and skip as before. Nested keys (labels.*) cannot be
    looked up there; run_tag (in the run id prefix) covers them.
    """
    flags = {k: v for k, v in fallback_flags(cfg).items() if "." not in k}
    return {
        "temporal": str(cfg.temporal), "encoder_id": str(cfg.encoder_id),
        "T": str(int(cfg.T)), "seed": str(int(cfg.seed)), "epochs": str(int(cfg.epochs)),
        "aggregator": str(cfg.aggregator), "d": str(int(cfg.d)),
        "lr": f"{float(cfg.lr):.8g}", "temporal_input": str(cfg.temporal_input),
        "select_metric": str(cfg.get("select_metric", "ap")),
        "pos_weight_img": f"{float(cfg.pos_weight_img):.8g}", **flags,
    }


def pairwise_rank_loss(logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean softplus(-(s_pos - s_neg)) over every (positive, negative) pair. logit [B], y [B].

    Pushes smoke frames above no-smoke frames whatever the base rate, so scores must separate
    the classes instead of sitting at the prior. A batch with only one class gives a zero that
    is still attached to the graph (backward works).
    """
    pos, neg = logit[y == 1], logit[y == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return logit.sum() * 0.0
    return F.softplus(-(pos[:, None] - neg[None, :])).mean()


def train_sampler(ds: TemporalWindowDataset, cfg: DictConfig,
                  gen: torch.Generator) -> WeightedRandomSampler | None:
    """Balanced pre/post-ignition sampler when cfg.balance_pre_post, else None (plain shuffle)."""
    if not bool(cfg.get("balance_pre_post")):
        return None
    tab = ds.item_table()
    w = balanced_sample_weights(tab["y"], tab["offset_s"], tab["fire"], min_pos_offset(cfg))
    return WeightedRandomSampler(torch.from_numpy(w), num_samples=len(ds), replacement=True,
                                 generator=gen)


def keep_rows(batch: dict, cfg: DictConfig, training: bool) -> torch.Tensor:
    """[B] bool: rows that count toward the loss. With training=True, positives earlier than
    labels.min_pos_offset_s are dropped (validation keeps every row)."""
    if not training:
        return torch.ones_like(batch["y"], dtype=torch.bool)
    return loss_keep_mask(batch["y"], batch["offset_s"], min_pos_offset(cfg))


def compute_loss(img_logit: torch.Tensor, tile_logit: torch.Tensor, batch: dict,
                 cfg: DictConfig, training: bool = False) -> torch.Tensor:
    """BCE(image, pos_weight_img) + tile_loss_weight * BCE(tiles with label >= 0,
    pos_weight_tile). img_logit [B], tile_logit [B, 45]. With training=True, positives earlier
    than labels.min_pos_offset_s are left out of both terms (validation loss keeps them).
    A term with no rows is `logit.sum() * 0`, a zero that is still attached to the graph, so
    backward() works (a bare zeros(()) has no grad_fn and raises). With cfg.rank_weight > 0 a
    pairwise ranking loss on the kept image logits is added (N-6 fallback b)."""
    dev = img_logit.device
    keep = keep_rows(batch, cfg, training)
    img_loss = (F.binary_cross_entropy_with_logits(
        img_logit[keep], batch["y"][keep].float(),
        pos_weight=torch.tensor(float(cfg.pos_weight_img), device=dev))
        if keep.any() else img_logit.sum() * 0.0)
    known = (batch["y_tiles"] >= 0) & keep[:, None]
    tile_loss = (F.binary_cross_entropy_with_logits(
        tile_logit[known], batch["y_tiles"][known].float(),
        pos_weight=torch.tensor(float(cfg.pos_weight_tile), device=dev))
        if known.any() else tile_logit.sum() * 0.0)
    loss = img_loss + float(cfg.tile_loss_weight) * tile_loss
    if rank_weight(cfg) > 0:
        loss = loss + rank_weight(cfg) * pairwise_rank_loss(img_logit[keep], batch["y"][keep])
    return loss


def _to(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def evaluate(model: SmokeSentryHead, loader: DataLoader, cfg: DictConfig, device: torch.device,
             max_batches: int | None = None) -> tuple[float, float, float | None]:
    """(mean val loss, image F1 at cfg.val_threshold, image average precision)."""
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
    return (float(np.mean(losses)), f1_score(y, p, float(cfg.val_threshold)),
            ranking_metrics(y, p)["average_precision"])


def select_score(metric: str, ap: float | None, f1: float) -> float:
    """Early-stopping / best.pt score: val AP ("ap", the default) or F1 ("f1").
    AP is undefined when val has one class; then F1 is used so a best.pt is still written."""
    if metric == "f1" or ap is None:
        return f1
    return ap


def _save_last(path: Path, payload: dict) -> None:
    partial = path.with_name("_last.partial")
    torch.save(payload, partial)
    partial.replace(path)


def train(cfg: DictConfig, data_root: str | Path | None = None,
          runs_root: str | Path | None = None, smoke_test: bool = False,
          force: bool = False) -> Path:
    """Train one temporal head; returns the run folder. Skips or resumes a matching real run."""
    if smoke_test:
        cfg.epochs = cfg.smoke_test.epochs
    max_batches = int(cfg.smoke_test.max_batches) if smoke_test else None
    cfg.temporal_input = resolve_temporal_input(cfg.get("temporal_input"), int(cfg.T))
    metric = str(cfg.get("select_metric", "ap"))
    require_run_tag(cfg)
    seed_everything(int(cfg.seed))
    run_id = make_run_id(cfg)
    tag = f"-{cfg.run_tag}" if cfg.get("run_tag") else ""
    prefix = f"temporal-{cfg.temporal}-{cfg.encoder_id}-T{cfg.T}{tag}-s{cfg.seed}-"
    if smoke_test:
        run, mode = paths.run_dir(run_id, runs_root), "new"
    else:
        run, mode = training_run(paths.runs_dir(runs_root), run_id, prefix, run_identity(cfg),
                                 force)
        if mode == "skip":
            return run
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta_path = paths.feature_meta_path(cfg.encoder_id, data_root)
    meta = validate_feature_meta(meta_path)
    train_ds = TemporalWindowDataset(fire_files_for_split(cfg.encoder_id, "train", data_root),
                                     int(cfg.T), float(cfg.dt_clip_min))
    val_ds = TemporalWindowDataset(fire_files_for_split(cfg.encoder_id, "val", data_root),
                                   int(cfg.T), float(cfg.dt_clip_min))
    gen = torch.Generator().manual_seed(int(cfg.seed))
    sampler = train_sampler(train_ds, cfg, gen)
    train_dl = DataLoader(train_ds, batch_size=int(cfg.batch_size), shuffle=sampler is None,
                          sampler=sampler, generator=gen, num_workers=int(cfg.num_workers))
    val_dl = DataLoader(val_ds, batch_size=int(cfg.batch_size), shuffle=False,
                        num_workers=int(cfg.num_workers))

    model = build_head(cfg, meta["D"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr),
                            weight_decay=float(cfg.weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(cfg.epochs))

    run_id = run.name
    run.mkdir(parents=True, exist_ok=True)
    if mode == "new":
        (run / "DONE").unlink(missing_ok=True)
        resolved = OmegaConf.to_container(cfg, resolve=True)
        resolved["lr"] = f"{float(cfg.lr):.8g}"
        resolved["pos_weight_img"] = f"{float(cfg.pos_weight_img):.8g}"
        resolved.update(run_id=run_id, D=meta["D"], git_commit=get_git_commit(),
                        encoder_meta_sha256=hashlib.sha256(meta_path.read_bytes()).hexdigest(),
                        data_root=str(paths.data_root(data_root)), smoke_test=smoke_test,
                        created_utc=now_utc_iso())
        OmegaConf.save(OmegaConf.create(resolved), run / "config.yaml")
    else:
        resolved = OmegaConf.to_container(OmegaConf.load(run / "config.yaml"), resolve=True)

    best, bad_epochs, start_epoch = -math.inf, 0, 1
    if mode == "resume":
        ckpt = torch.load(run / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best, bad_epochs = float(ckpt.get("best_score", ckpt.get("best_f1"))), int(ckpt["bad"])
    fresh_log = mode != "resume" or not (run / "train_log.csv").is_file()
    with open(run / "train_log.csv", "w" if fresh_log else "a", newline="", encoding="utf-8") as fh:
        log = csv.DictWriter(fh, fieldnames=LOG_FIELDS)
        if fresh_log:
            log.writeheader()
        for epoch in range(start_epoch, int(cfg.epochs) + 1):
            t0 = time.perf_counter()
            model.train()
            losses = []
            for b, batch in enumerate(train_dl):
                if max_batches is not None and b >= max_batches:
                    break
                batch = _to(batch, device)
                if not keep_rows(batch, cfg, training=True).any():
                    continue  # every row is an early positive: nothing to learn, no optimizer step
                img_logit, tile_logit = model(batch["x"], batch["dt"])
                loss = compute_loss(img_logit, tile_logit, batch, cfg, training=True)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip))
                opt.step()
                losses.append(loss.item())
            lr = opt.param_groups[0]["lr"]
            sched.step()
            val_loss, val_f1, val_ap = evaluate(model, val_dl, cfg, device, max_batches)
            score = select_score(metric, val_ap, val_f1)
            row = {"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else float("nan"),
                   "val_loss": val_loss,
                   "val_ap": float("nan") if val_ap is None else val_ap, "val_f1": val_f1,
                   "lr": lr, "seconds": time.perf_counter() - t0}
            log.writerow(row)
            fh.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in row.items()))
            if score > best:
                best, bad_epochs = score, 0
                torch.save({"state_dict": model.state_dict(), "config": resolved,
                            "epoch": epoch, "val_f1": val_f1, "val_ap": val_ap,
                            "select_metric": metric}, run / "best.pt")
            else:
                bad_epochs += 1
            _save_last(run / "last.pt", {
                "state_dict": model.state_dict(), "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(), "epoch": epoch,
                "best_score": best, "bad": bad_epochs,
            })
            if bad_epochs >= int(cfg.patience):
                print(f"early stop at epoch {epoch} (best val {metric} {best:.4f})")
                break
    if not smoke_test and (run / "best.pt").is_file():
        mark_done(run)
    print(f"run saved to {run}")
    return run


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--runs-root", type=Path, default=None, help="default: <repo>/runs")
    ap.add_argument("--smoke-test", action="store_true", help="2 epochs, a few batches")
    ap.add_argument("--force", action="store_true", help="train again even if DONE exists")
    args, overrides = ap.parse_known_args(argv)
    bad = [o for o in overrides if "=" not in o]
    if bad:
        ap.error(f"unrecognized arguments: {bad} (overrides must be key=value)")
    train(load_config(overrides), args.data_root, args.runs_root, args.smoke_test, args.force)


if __name__ == "__main__":
    main()
