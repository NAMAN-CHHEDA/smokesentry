"""Linear probe: does a cached C4 feature cache carry frame-level smoke signal at all?

python scripts/linear_probe.py --encoder-id mnv3l-v1 [--data-root DIR] [--out runs/probe-...]

For each pooling in configs/probe.yaml (max and mean over the 45 tiles of a frame), fit sklearn
LogisticRegression (standardized features) on the train split and report frame-level ROC-AUC and
average precision on val. ROC-AUC near 0.5 means the features are not separable by a linear model;
compare it with the trained models' diagnostics.roc_auc in metrics_val.json.
Writes {out}/probe_val.json (default runs/probe-{encoder_id}-{yyyymmdd}/).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from smokesentry import paths
from smokesentry.eval.metrics import always_positive_f1, ranking_metrics
from smokesentry.utils import get_git_commit, now_utc_iso, today_yyyymmdd


def pooled_split(encoder_id: str, split: str, root: str | Path | None,
                 poolings: list[str]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """{pooling: [N, D] float32} and frame labels [N] for every fire of a split (C1 order)."""
    frames = pd.read_parquet(paths.frame_index_path(root), columns=["fire_id", "split"])
    fires = sorted(frames.loc[frames["split"] == split, "fire_id"].unique())
    pooled: dict[str, list[np.ndarray]] = {p: [] for p in poolings}
    labels = []
    for fire in fires:
        path = paths.feature_file(encoder_id, fire, root)
        if not path.is_file():
            raise FileNotFoundError(f"missing C4 file {path}")
        with np.load(path, allow_pickle=False) as z:
            feats = z["feats"].astype(np.float32)          # [n, 45, D]
            labels.append(z["label"].astype(np.int8))
        for p in poolings:
            pooled[p].append(feats.max(axis=1) if p == "max" else feats.mean(axis=1))
    return {p: np.concatenate(v) for p, v in pooled.items()}, np.concatenate(labels)


def probe(encoder_id: str, root: str | Path | None = None, cfg=None) -> dict:
    """Fit on train, score val; returns the result dict written to probe_val.json."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cfg = cfg or OmegaConf.load(paths.configs_dir() / "probe.yaml")
    poolings = list(cfg.poolings)
    x_tr, y_tr = pooled_split(encoder_id, "train", root, poolings)
    x_va, y_va = pooled_split(encoder_id, "val", root, poolings)
    rng = np.random.default_rng(int(cfg.seed))
    idx = np.arange(len(y_tr))
    if cfg.max_train_frames and len(idx) > int(cfg.max_train_frames):
        idx = np.sort(rng.choice(idx, int(cfg.max_train_frames), replace=False))
    out = {"encoder_id": encoder_id, "n_train": int(len(idx)), "n_val": int(len(y_va)),
           "val_positive_share": float(y_va.mean()),
           "val_always_positive_f1": always_positive_f1(y_va), "results": {}}
    for p in poolings:
        t = time.perf_counter()
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            C=float(cfg.C), max_iter=int(cfg.max_iter), class_weight=cfg.class_weight))
        clf.fit(x_tr[p][idx], y_tr[idx])
        out["results"][p] = {
            "val": ranking_metrics(y_va, clf.predict_proba(x_va[p])[:, 1]),
            "train": ranking_metrics(y_tr[idx], clf.predict_proba(x_tr[p][idx])[:, 1]),
            "seconds": round(time.perf_counter() - t, 2),
        }
    out.update(config=OmegaConf.to_container(cfg), git_commit=get_git_commit(),
               created_utc=now_utc_iso())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder-id", required=True, help="e.g. mnv3l-v1")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None, help="output folder")
    args = ap.parse_args(argv)
    res = probe(args.encoder_id, args.data_root)
    out = args.out or paths.run_dir(f"probe-{args.encoder_id}-{today_yyyymmdd()}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe_val.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"{args.encoder_id}: {res['n_train']} train / {res['n_val']} val frames, "
          f"val positive share {res['val_positive_share']:.4f}")
    for p, r in res["results"].items():
        print(f"  {p:>4}-pool  val ROC-AUC {r['val']['roc_auc']}  val AP "
              f"{r['val']['average_precision']}  (train ROC-AUC {r['train']['roc_auc']})")
    print(f"wrote {out / 'probe_val.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
