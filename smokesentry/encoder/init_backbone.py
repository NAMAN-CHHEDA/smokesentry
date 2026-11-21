"""Write a pretrained (or offline) encoder checkpoint with a fresh head, no image training.

Used for the frozen-DINOv2 tip: init once, extract C4 features, then train the head on the
cache with ``train_head_on_cache``.

python -m smokesentry.encoder.init_backbone --config dinov2s_frozen [--runs-root runs]
    [--smoke-test] [key=value ...]

smoke-test forces pretrained=false so no torch.hub download is required.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from smokesentry import paths
from smokesentry.encoder.models import TileClassifier, build_encoder
from smokesentry.encoder.train import load_config
from smokesentry.utils import get_git_commit, now_utc_iso, seed_everything, today_yyyymmdd


def init_backbone(cfg: DictConfig, runs_root: str | Path | None = None,
                  smoke_test: bool = False) -> Path:
    """Build encoder+head, save runs/{run_id}/best.pt + config.yaml; return the run folder."""
    if smoke_test:
        cfg = OmegaConf.merge(cfg, OmegaConf.create({"pretrained": False}))
    seed_everything(int(cfg.seed))
    run_id = f"encoder-{cfg.name}-s{cfg.seed}-{today_yyyymmdd()}"
    if smoke_test:
        run_id = f"{run_id}-smoke-init"
    run = paths.runs_dir(runs_root) / run_id
    run.mkdir(parents=True, exist_ok=True)
    clf = TileClassifier(build_encoder(str(cfg.name), pretrained=bool(cfg.pretrained)))
    resolved = OmegaConf.to_container(cfg, resolve=True)
    resolved.update(
        run_id=run_id, git_commit=get_git_commit(), smoke_test=smoke_test,
        created_utc=now_utc_iso(), init_backbone_only=True,
    )
    OmegaConf.save(OmegaConf.create(resolved), run / "config.yaml")
    payload = {
        "state_dict": clf.state_dict(), "config": resolved, "epoch": 0,
        "val_ap": None, "val_f1": None, "val_threshold": None,
        "select_metric": str(cfg.get("select_metric", "ap")), "init_backbone_only": True,
    }
    torch.save(payload, run / "best.pt")
    torch.save(payload, run / "last.pt")
    print(f"init backbone saved to {run} (pretrained={bool(cfg.pretrained)})")
    return run


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="dinov2s_frozen", help="configs/encoder/<name>.yaml")
    ap.add_argument("--runs-root", type=Path, default=None, help="default: <repo>/runs")
    ap.add_argument("--smoke-test", action="store_true",
                    help="offline weights (pretrained=false); no DINOv2 download")
    args, overrides = ap.parse_known_args(argv)
    bad = [o for o in overrides if "=" not in o]
    if bad:
        ap.error(f"unrecognized arguments: {bad} (overrides must be key=value)")
    init_backbone(load_config(args.config, overrides), args.runs_root, args.smoke_test)


if __name__ == "__main__":
    main()
