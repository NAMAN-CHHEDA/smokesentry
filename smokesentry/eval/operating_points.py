"""N-3: choose alarm operating points (theta, k) on val for several false-alarm budgets.

python -m smokesentry.eval.operating_points --runs runs/<id> [runs/<id> ...]
    [--baseline-run runs/<id>] [--out-dir runs/n3] [--score-test]

For every run the (theta, k) sweep is computed on preds_val.parquet only. For each false-alarm
budget (configs/eval_n3.yaml, plus the baseline's own val rate when --baseline-run is given) the
point with the lowest penalized TTD whose val FA/camera-hour stays within the budget is chosen,
using run_eval.choose_operating_point. Writes operating_points_val.csv (one row per run and
budget) and operating_points_summary.csv (mean and std over the seeds of each configuration,
once over all seeds and once over the healthy ones).

A model that outputs one constant score above theta alarms on every frame. That is ONE false
alarm event per fire, so it meets any FA/camera-hour budget and gets pTTD 0. Every row therefore
carries pre_alarm_frac (share of pre-ignition frames under alarm), val_roc_auc and a collapsed
flag (val ROC-AUC below configs/eval_n3.yaml collapse_min_val_auc); compare only healthy runs.

--score-test also scores preds_test.parquet at the point fixed on val and adds test_* columns.
The point never depends on test; run this only after results are frozen (AGENTS.md rule 9).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from smokesentry import paths
from smokesentry.contracts import validate_preds
from smokesentry.eval.false_alarms import fa_per_camera_hour
from smokesentry.eval.metrics import best_threshold_on_val, ranking_metrics, threshold_grid
from smokesentry.eval.report_tables import group_id
from smokesentry.eval.run_eval import alarm_block, alarm_sweep, choose_operating_point, sweep_thetas
from smokesentry.temporal.alarm import alarm_mask

KEEP = ["theta", "k", "pttd_min", "ttd_mean_min", "detect_rate_2min", "detect_rate_5min",
        "fa_events", "fa_per_camera_hour", "fires_detected"]


def load_configs() -> tuple:
    """(eval cfg, n3 cfg) from configs/."""
    return (OmegaConf.load(paths.configs_dir() / "eval.yaml"),
            OmegaConf.load(paths.configs_dir() / "eval_n3.yaml"))


def baseline_fa_cap(baseline_run: Path, cfg) -> float | None:
    """FA/camera-hour of the single-frame baseline on val at its fixed (theta, k)."""
    base = pd.read_parquet(paths.preds_path(baseline_run, "val"))
    validate_preds(base)
    return fa_per_camera_hour(base, cfg.alarm_sweep.baseline_theta, cfg.alarm_sweep.baseline_k)[2]


def budgets_for(n3, cap: float | None) -> list[tuple[str, float | None]]:
    """[(label, FA cap)] for the budgets tried, e.g. ("fa<=2", 2.0) and ("baseline-cap", cap)."""
    out: list[tuple[str, float | None]] = [(f"fa<={b:g}", float(b)) for b in n3.fa_budgets]
    if n3.include_baseline_cap and cap is not None:
        out.append(("baseline-cap", float(cap)))
    return out


def pre_alarm_frac(preds: pd.DataFrame, theta: float, k: int) -> float:
    """Share of pre-ignition frames under alarm (1.0 = the alarm is on for the whole lead-in)."""
    on = total = 0
    for _, g in preds.sort_values("offset_s").groupby("fire_id"):
        m = alarm_mask(g["p_smoke"].to_numpy(), theta, k) & (g["offset_s"].to_numpy() < 0)
        on, total = on + int(m.sum()), total + int((g["offset_s"] < 0).sum())
    return on / total if total else float("nan")


def points_for_run(run: Path, cfg, n3, budgets: Sequence[tuple[str, float | None]],
                   score_test: bool = False) -> pd.DataFrame:
    """One row per budget for one run: the val-chosen (theta, k) and its val metrics."""
    val = pd.read_parquet(paths.preds_path(run, "val"))
    validate_preds(val)
    thr, _ = best_threshold_on_val(val["label"].to_numpy(), val["p_smoke"].to_numpy(),
                                   threshold_grid(**cfg.threshold_grid))
    thetas = sweep_thetas(threshold_grid(**cfg.alarm_sweep.theta), thr,
                          bool(cfg.alarm_sweep.get("include_frame_threshold", True)))
    sweep = alarm_sweep(val, thetas, list(n3.k), list(cfg.detect_rate_minutes))
    auc = float(ranking_metrics(val["label"].to_numpy(), val["p_smoke"].to_numpy())["roc_auc"])
    test = None
    if score_test:
        test = pd.read_parquet(paths.preds_path(run, "test"))
        validate_preds(test)
    rows = []
    for label, cap in budgets:
        theta, k = choose_operating_point(sweep, cap)
        row = sweep[(sweep["theta"] == theta) & (sweep["k"] == k)].iloc[0]
        out = {"run_id": run.name, "group": group_id(run.name), "budget": label, "fa_cap": cap,
               "frame_threshold": thr, **{c: row[c] for c in KEEP},
               "pre_alarm_frac": pre_alarm_frac(val, theta, k), "val_roc_auc": auc,
               "collapsed": auc < float(n3.collapse_min_val_auc),
               "within_cap": cap is None or (row["fa_per_camera_hour"] or 0.0) <= cap + 1e-12}
        if test is not None:
            tb = alarm_block(test, theta, k, list(cfg.detect_rate_minutes))
            out.update({f"test_{c}": tb[c] for c in KEEP if c not in ("theta", "k")})
            out["test_pre_alarm_frac"] = pre_alarm_frac(test, theta, k)
        rows.append(out)
    return pd.DataFrame(rows)


def summarize(points: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample std over the seeds of each (group, budget), for subset "all" and for
    "healthy" (collapsed runs left out; n_runs says how many remain)."""
    cols = [c for c in points.columns if c.startswith("test_") or c in
            ("pttd_min", "detect_rate_5min", "fa_per_camera_hour", "pre_alarm_frac",
             "val_roc_auc", "theta", "k")]
    parts = []
    for subset, sub in (("all", points), ("healthy", points[~points["collapsed"]])):
        num = sub[["group", "budget", *cols]].copy()
        num[cols] = num[cols].apply(pd.to_numeric, errors="coerce")
        g = num.groupby(["group", "budget"])
        out = g.size().rename("n_runs").to_frame()
        for c in cols:
            out[f"{c}_mean"] = g[c].mean()
            out[f"{c}_std"] = g[c].std(ddof=1)
        out.insert(0, "subset", subset)
        parts.append(out.reset_index())
    return pd.concat(parts, ignore_index=True)


def run_n3(runs: Sequence[Path], baseline_run: Path | None, out_dir: Path,
           score_test: bool = False) -> tuple[Path, Path]:
    """Write operating_points_val.csv and operating_points_summary.csv into ``out_dir``."""
    cfg, n3 = load_configs()
    cap = baseline_fa_cap(baseline_run, cfg) if baseline_run is not None else None
    budgets = budgets_for(n3, cap)
    points = pd.concat([points_for_run(Path(r), cfg, n3, budgets, score_test) for r in runs],
                       ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    pts, summ = out_dir / "operating_points_val.csv", out_dir / "operating_points_summary.csv"
    points.to_csv(pts, index=False)
    summarize(points).to_csv(summ, index=False)
    return pts, summ


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="runs/<run_id> folders")
    ap.add_argument("--baseline-run", type=Path, default=None,
                    help="single-frame baseline whose val FA rate is one of the budgets")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: <runs root>/n3")
    ap.add_argument("--score-test", action="store_true",
                    help="also score test at the val-chosen point (results frozen only)")
    args = ap.parse_args(argv)
    out_dir = args.out_dir or args.runs[0].parent / "n3"
    pts, summ = run_n3(args.runs, args.baseline_run, out_dir, args.score_test)
    print(f"wrote {pts}\nwrote {summ}")


if __name__ == "__main__":
    main()
