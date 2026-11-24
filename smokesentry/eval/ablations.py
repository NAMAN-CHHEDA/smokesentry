"""N-4 and N-7: seed-matched ablation pairs, the main results table and a bootstrap over fires.

python -m smokesentry.eval.ablations --runs-root runs [--out-dir runs/n4]

Reads runs/*/metrics_{val,test}.json and preds_{val,test}.parquet (never writes into a run).
Writes into --out-dir:
  n4_pairs.md (+ .csv, n4_pairs_per_seed.csv)   E3 and E4 pairs (configs/eval_n4.yaml)
  n7_main_table.md / .csv     single-frame models and the chosen temporal configurations
  n7_e2_grid.md / .csv        every kind x window with collapse counts
  n7_bootstrap.md / .csv      AP difference to the single-frame run, 95% CI over fires, test and val

A run is "collapsed" when its val ROC-AUC is below collapse_min_val_auc (one constant score). Means
are given over the healthy seeds and the number of each is always shown: with 3 seeds and a collapse
rate this high, a mean over all seeds mixes two different things. Test numbers use the operating
points fixed on val; nothing here picks anything on test.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from smokesentry import paths
from smokesentry.eval.metrics import ranking_metrics
from smokesentry.eval.report_tables import collect_metrics

SEED_RE = re.compile(r"-s(\d+)(-\d{8})?$")


def label_of(run_id: str, encoder_id: str) -> str:
    """temporal-gru-<enc>-T8-max-s0-<date> -> gru-T8-max; encoder/detector runs keep their name."""
    m = SEED_RE.search(run_id)
    base = run_id[: m.start()] if m else run_id
    if base.startswith("temporal-"):
        base = base[len("temporal-") :].replace(f"-{encoder_id}", "")
    return base


def load_table(runs_root: Path, encoder_id: str, min_auc: float) -> pd.DataFrame:
    """One row per run: val and test metrics side by side, seed, label, collapsed flag."""
    rows: dict[str, dict] = {}
    for split in ("val", "test"):
        df = collect_metrics(runs_root, split)
        if df.empty:
            continue
        for _, r in df.iterrows():
            d = rows.setdefault(r["run_id"], {"run_id": r["run_id"]})
            d.update(
                {
                    f"{split}_ap": r["diagnostics.average_precision"],
                    f"{split}_auc": r["diagnostics.roc_auc"],
                    f"{split}_f1": r["f1"],
                    f"{split}_pttd": r["alarm.pttd_min"],
                    f"{split}_fa_h": r["alarm.fa_per_camera_hour"],
                    f"{split}_det5": r["alarm.detect_rate_5min"],
                }
            )
    t = pd.DataFrame(rows.values())
    for c in ("test_ap", "test_auc", "test_f1", "test_pttd", "test_fa_h", "test_det5"):
        if c not in t:
            t[c] = np.nan
    t["label"] = t["run_id"].map(lambda x: label_of(x, encoder_id))
    t["seed"] = t["run_id"].map(
        lambda x: int(SEED_RE.search(x).group(1)) if SEED_RE.search(x) else -1
    )
    t["collapsed"] = t["val_auc"] < min_auc
    return t


def _ms(x: pd.Series, nd: int = 3) -> str:
    x = x.dropna()
    if x.empty:
        return "—"
    return f"{x.mean():.{nd}f}" if len(x) == 1 else f"{x.mean():.{nd}f} ± {x.std(ddof=1):.{nd}f}"


def pair_tables(t: pd.DataFrame, pairs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-seed rows and one summary row per pair; differences are variant minus reference."""
    per, summ = [], []
    for p in pairs:
        ref, var = (
            t[t.label == p.reference].set_index("seed"),
            t[t.label == p.variant].set_index("seed"),
        )
        rows = []
        for s in sorted(set(ref.index) & set(var.index)):
            r, v = ref.loc[s], var.loc[s]
            rows.append(
                {
                    "pair": p.name,
                    "seed": s,
                    "reference": p.reference,
                    "variant": p.variant,
                    "ref_val_auc": r.val_auc,
                    "var_val_auc": v.val_auc,
                    "ref_collapsed": bool(r.collapsed),
                    "var_collapsed": bool(v.collapsed),
                    "d_val_ap": v.val_ap - r.val_ap,
                    "d_val_auc": v.val_auc - r.val_auc,
                    "d_test_ap": v.test_ap - r.test_ap,
                }
            )
        d = pd.DataFrame(
            rows,
            columns=[
                "pair",
                "seed",
                "reference",
                "variant",
                "ref_val_auc",
                "var_val_auc",
                "ref_collapsed",
                "var_collapsed",
                "d_val_ap",
                "d_val_auc",
                "d_test_ap",
            ],
        )
        per.append(d)
        both = d[~d.ref_collapsed & ~d.var_collapsed]
        summ.append(
            {
                "pair": p.name,
                "reference": p.reference,
                "variant": p.variant,
                "seeds": len(d),
                "ref_collapsed": int(d.ref_collapsed.sum()),
                "var_collapsed": int(d.var_collapsed.sum()),
                "both_healthy": len(both),
                "d_val_ap_both_healthy": both.d_val_ap.mean() if len(both) else np.nan,
                "d_test_ap_both_healthy": both.d_test_ap.mean() if len(both) else np.nan,
                "d_val_ap_all_seeds": d.d_val_ap.mean() if len(d) else np.nan,
            }
        )
    return pd.concat(per, ignore_index=True), pd.DataFrame(summ)


def e2_grid(t: pd.DataFrame) -> pd.DataFrame:
    """Every config label: seeds, collapsed count, val/test AP over all and over healthy seeds."""
    rows = []
    for lab, g in t.groupby("label"):
        h = g[~g.collapsed]
        rows.append(
            {
                "config": lab,
                "runs": len(g),
                "collapsed": int(g.collapsed.sum()),
                "val_ap_all": _ms(g.val_ap),
                "val_ap_healthy": _ms(h.val_ap),
                "val_auc_healthy": _ms(h.val_auc),
                "test_ap_all": _ms(g.test_ap),
                "test_ap_healthy": _ms(h.test_ap),
                "test_auc_healthy": _ms(h.test_auc),
            }
        )
    return pd.DataFrame(rows)


def main_table(t: pd.DataFrame, cfg) -> pd.DataFrame:
    """Single-frame model, detector and the chosen temporal configs (healthy seeds)."""
    order = [
        cfg.single_frame_run.rsplit("-s", 1)[0],
        cfg.detector_run.rsplit("-s", 1)[0],
        *cfg.main_configs,
    ]
    rows = []
    for lab in order:
        g = t[t.label == lab]
        if g.empty:
            continue
        h = g[~g.collapsed]
        rows.append(
            {
                "model": lab,
                "runs": len(g),
                "healthy": len(h),
                "val_ap": _ms(h.val_ap),
                "val_auc": _ms(h.val_auc),
                "test_ap": _ms(h.test_ap),
                "test_auc": _ms(h.test_auc),
                "test_f1_val_thr": _ms(h.test_f1),
                "test_alarm_pttd_min": _ms(h.test_pttd, 2),
                "test_detect_5min": _ms(h.test_det5, 2),
                "test_fa_per_camera_hour": _ms(h.test_fa_h, 2),
            }
        )
    return pd.DataFrame(rows)


def _per_fire(preds: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        f: (g["label"].to_numpy(), g["p_smoke"].to_numpy()) for f, g in preds.groupby("fire_id")
    }


def _ap(fires: dict, ids) -> float:
    y = np.concatenate([fires[i][0] for i in ids])
    p = np.concatenate([fires[i][1] for i in ids])
    return float(ranking_metrics(y, p)["average_precision"])


def bootstrap_vs_single(runs_root: Path, t: pd.DataFrame, cfg, split: str) -> pd.DataFrame:
    """AP(temporal) - AP(single frame): mean over healthy seeds, with a CI from resampling fires."""
    rng = np.random.default_rng(int(cfg.bootstrap.seed))
    base = _per_fire(pd.read_parquet(paths.preds_path(runs_root / cfg.single_frame_run, split)))
    ids = sorted(base)
    draws = [rng.choice(len(ids), len(ids), replace=True) for _ in range(int(cfg.bootstrap.n))]
    pick = [[ids[i] for i in d] for d in draws]
    lo = (100 - float(cfg.bootstrap.ci)) / 2
    base_ap = [_ap(base, p) for p in pick]
    base_point = _ap(base, ids)
    rows = []
    for lab in cfg.vs_single_frame:
        runs = t[(t.label == lab) & ~t.collapsed]
        if runs.empty:
            continue
        diffs, points = [], []
        for rid in runs.run_id:
            fires = _per_fire(pd.read_parquet(paths.preds_path(runs_root / rid, split)))
            if set(fires) != set(base):
                raise ValueError(f"{rid}: fires differ from the single-frame run")
            diffs.append([_ap(fires, p) - b for p, b in zip(pick, base_ap, strict=True)])
            points.append(_ap(fires, ids) - base_point)
        d = np.mean(np.asarray(diffs), axis=0)
        low, high = float(np.percentile(d, lo)), float(np.percentile(d, 100 - lo))
        rows.append(
            {
                "split": split,
                "config": lab,
                "healthy_seeds": len(runs),
                "d_ap": float(np.mean(points)),
                "ci_low": low,
                "ci_high": high,
                "ci_excludes_zero": bool(low > 0 or high < 0),
            }
        )
    return pd.DataFrame(rows)


def to_md(df: pd.DataFrame, title: str, nd: int = 3) -> str:
    """A GitHub table with floats rounded."""
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "—" if pd.isna(v) else f"{v:.{nd}f}")
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    body = "".join("| " + " | ".join(map(str, r)) + " |\n" for r in d.to_numpy())
    return f"## {title}\n\n{head}{body}\n"


def run(runs_root: Path, out_dir: Path) -> list[Path]:
    """Write all tables into out_dir and return the markdown files."""
    cfg = OmegaConf.load(paths.configs_dir() / "eval_n4.yaml")
    t = load_table(runs_root, cfg.encoder_id, float(cfg.collapse_min_val_auc))
    out_dir.mkdir(parents=True, exist_ok=True)
    per, summ = pair_tables(t, cfg.pairs)
    per.to_csv(out_dir / "n4_pairs_per_seed.csv", index=False)
    boot = pd.concat(
        [bootstrap_vs_single(runs_root, t, cfg, s) for s in ("test", "val")], ignore_index=True
    )
    outputs = {
        "n4_pairs": (
            summ,
            "N-4 pairs: summary (variant minus reference, same seed)",
            per,
            "N-4 pairs: per seed",
        ),
        "n7_main_table": (
            main_table(t, cfg),
            "N-7 main table (healthy seeds, mean ± std; test at the val-fixed points)",
            None,
            "",
        ),
        "n7_e2_grid": (
            e2_grid(t[t.run_id.str.contains(cfg.encoder_id)]),
            "N-7 every configuration (all and healthy seeds)",
            None,
            "",
        ),
        "n7_bootstrap": (
            boot,
            "N-7 AP difference to the single-frame run (healthy seeds, 95% CI over fires)",
            None,
            "",
        ),
    }
    files = []
    for name, (df, title, extra, extra_title) in outputs.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
        text = to_md(df, title) + (to_md(extra, extra_title) if extra is not None else "")
        (out_dir / f"{name}.md").write_text(text, encoding="utf-8")
        files.append(out_dir / f"{name}.md")
    return files


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: <runs root>/n4")
    args = ap.parse_args(argv)
    for f in run(args.runs_root, args.out_dir or args.runs_root / "n4"):
        print("wrote", f)


if __name__ == "__main__":
    main()
