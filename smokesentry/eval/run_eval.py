"""Score one run's C5 predictions and write C8 (design doc section 10).

python -m smokesentry.eval.run_eval --run runs/<run_id> --split val|test
    [--threshold T] [--theta TH --k K] [--tune-on-val [--baseline-run runs/<id>]] [--data-root DIR]
    [--rescore] [--plots]

With --tune-on-val, the frame threshold (best val F1) and the alarm (theta, k) are picked on
preds_val.parquet: lowest penalized TTD whose FA/camera-hour stays at or below the single-frame
baseline's rate at theta=0.5, k=1 (needs --baseline-run; without it there is no FA cap). The theta
sweep also includes the tuned frame threshold, so the alarm can fire whenever the frame rule does.
Held-out splits reuse metrics_val.json without tuning; explicit operating-point flags override
its values. Without that file all three operating-point flags are required.

--rescore recomputes metrics_{split}.json from the existing preds parquet (no model is loaded),
re-tuning on val if the old file was tuned and reusing its recorded baseline run.
--plots writes plots_{split}/score_hist.png and p_vs_minutes.png(.csv) next to the metrics.
C8 gains a "diagnostics" block: ROC-AUC, AP, F1/P/R at a fixed 0.5, always-positive F1, and
p_smoke summaries, so a collapsed model is visible at a glance.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from smokesentry import paths
from smokesentry.contracts import validate_metrics, validate_preds
from smokesentry.eval.false_alarms import cloud_fa_rate, fa_per_camera_hour, load_cloud_tags
from smokesentry.eval.metrics import (
    always_positive_f1,
    best_threshold_on_val,
    binary_metrics,
    ranking_metrics,
    score_summary,
    threshold_grid,
)
from smokesentry.eval.ttd import alarm_ttd_summary, ttd_smokeynet
from smokesentry.utils import get_git_commit, now_utc_iso


def _clean(v):
    """NaN -> None so the JSON stays valid."""
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def alarm_block(preds: pd.DataFrame, theta: float, k: int,
                rate_minutes: Sequence[float] = (2, 5)) -> dict:
    """The C8 "alarm" object for one (theta, k)."""
    summ = alarm_ttd_summary(preds, theta, k, rate_minutes)
    events, hours, rate = fa_per_camera_hour(preds, theta, k)
    return {
        "theta": float(theta), "k": int(k),
        "ttd_mean_min": summ["ttd_mean_min"], "ttd_median_min": summ["ttd_median_min"],
        "pttd_min": summ["pttd_min"],
        "detect_rate_2min": summ.get("detect_rate_2min"),
        "detect_rate_5min": summ.get("detect_rate_5min"),
        "fa_events": int(events), "camera_hours": float(hours), "fa_per_camera_hour": rate,
        "fires_detected": summ["n_fires_detected"],
    }


def diagnostics_block(preds: pd.DataFrame, fixed_threshold: float = 0.5) -> dict:
    """Threshold-free and untuned metrics that expose a collapsed (near-constant) model."""
    y, p = preds["label"].to_numpy(), preds["p_smoke"].to_numpy()
    fixed = binary_metrics(y, p, fixed_threshold)
    return {
        **ranking_metrics(y, p),
        "fixed_threshold": float(fixed_threshold),
        "f1_at_fixed": fixed["f1"], "precision_at_fixed": fixed["precision"],
        "recall_at_fixed": fixed["recall"],
        "always_positive_f1": always_positive_f1(y),
        **score_summary(p, preds["offset_s"].to_numpy()),
    }


def compute_metrics(preds: pd.DataFrame, *, split: str, threshold: float, theta: float, k: int,
                    cloudy: set[str] | None = None,
                    rate_minutes: Sequence[float] = (2, 5), fixed_threshold: float = 0.5) -> dict:
    """C5 rows of one split -> C8 dict (not yet validated or written)."""
    m = binary_metrics(preds["label"].to_numpy(), preds["p_smoke"].to_numpy(), threshold)
    ttd, missed = ttd_smokeynet(preds, threshold)
    out = {
        "run_id": str(preds["run_id"].iloc[0]), "split": split,
        "n_fires": int(preds["fire_id"].nunique()), "n_frames": int(len(preds)),
        "threshold": float(threshold), **{key: float(v) for key, v in m.items()},
        "ttd_smokeynet_min": _clean(ttd), "n_fires_missed": int(missed),
        "alarm": alarm_block(preds, theta, k, rate_minutes),
        "cloud_fa_rate": cloud_fa_rate(preds, threshold, cloudy),
        "diagnostics": diagnostics_block(preds, fixed_threshold),
        "latency_ms_per_frame": {"cpu": None, "gpu": None},
        "git_commit": get_git_commit(), "created_utc": now_utc_iso(),
    }
    return out


def alarm_sweep(preds: pd.DataFrame, thetas: Sequence[float], ks: Sequence[int],
                rate_minutes: Sequence[float] = (2, 5)) -> pd.DataFrame:
    """Full (theta, k) trade-off curve: one row per pair with pTTD and FA/camera-hour."""
    return pd.DataFrame([alarm_block(preds, float(t), int(k), rate_minutes)
                         for k in ks for t in thetas])


def choose_operating_point(sweep: pd.DataFrame, fa_cap: float | None) -> tuple[float, int]:
    """Lowest pTTD with fa_per_camera_hour <= fa_cap (no cap if None). If no pair meets the cap,
    take the lowest FA rate instead. Ties: lower FA rate, then smaller k, then higher theta."""
    s = sweep.copy()
    s["fa"] = s["fa_per_camera_hour"].fillna(0.0)
    s["pttd"] = s["pttd_min"].fillna(float("inf"))
    ok = s if fa_cap is None else s[s["fa"] <= fa_cap + 1e-12]
    if ok.empty:
        ok = s[s["fa"] == s["fa"].min()]
    best = ok.sort_values(["pttd", "fa", "k", "theta"], ascending=[True, True, True, False]).iloc[0]
    return float(best["theta"]), int(best["k"])


def tune_on_val(run: Path, cfg, baseline_run: Path | None = None) -> dict:
    """Pick the frame threshold and (theta, k) on preds_val.parquet; writes the sweep CSV."""
    val = pd.read_parquet(paths.preds_path(run, "val"))
    validate_preds(val)
    grid = threshold_grid(**cfg.threshold_grid)
    thr, _ = best_threshold_on_val(val["label"].to_numpy(), val["p_smoke"].to_numpy(), grid)
    fa_cap = None
    if baseline_run is not None:
        base = pd.read_parquet(paths.preds_path(baseline_run, "val"))
        _, _, fa_cap = fa_per_camera_hour(base, cfg.alarm_sweep.baseline_theta,
                                          cfg.alarm_sweep.baseline_k)
    thetas = sweep_thetas(threshold_grid(**cfg.alarm_sweep.theta), thr,
                          bool(cfg.alarm_sweep.get("include_frame_threshold", True)))
    sweep = alarm_sweep(val, thetas, list(cfg.alarm_sweep.k), list(cfg.detect_rate_minutes))
    sweep.to_csv(Path(run) / "alarm_sweep_val.csv", index=False)
    theta, k = choose_operating_point(sweep, fa_cap)
    return {"threshold": thr, "theta": theta, "k": k, "fa_cap": fa_cap,
            "baseline_run": str(baseline_run) if baseline_run is not None else None}


def sweep_thetas(grid: Sequence[float], frame_threshold: float, include: bool) -> list[float]:
    """Alarm theta candidates: the fixed grid, plus the tuned frame threshold when ``include``.

    Without it a model whose scores never reach the grid's floor (0.30) gets a frame threshold
    that flags every positive while no (theta, k) can fire, so the alarm 'never fires'.
    """
    thetas = {round(float(t), 6) for t in grid}
    if include:
        thetas.add(round(float(frame_threshold), 6))
    return sorted(thetas)


def run_eval(run: str | Path, split: str, *, threshold: float | None = None,
             theta: float | None = None, k: int | None = None, tune: bool = False,
             baseline_run: str | Path | None = None, data_root: str | Path | None = None,
             force: bool = False, rescore: bool = False, plots: bool = False) -> Path:
    """Score runs/{run_id}/preds_{split}.parquet and write metrics_{split}.json (C8)."""
    if tune and split != "val":
        raise ValueError("--tune-on-val is only allowed with --split val; freeze it before scoring")
    cfg = OmegaConf.load(paths.configs_dir() / "eval.yaml")
    run = Path(run)
    existing = paths.metrics_path(run, split)
    preds_file = paths.preds_path(run, split)
    if rescore or plots:
        force = True
    if rescore:
        if existing.is_file():  # keep how the old file was produced
            old = json.loads(existing.read_text(encoding="utf-8"))
            tune = tune or (split == "val" and old.get("tuned_on") == "val")
            if baseline_run is None and old.get("baseline_run"):
                baseline_run = old["baseline_run"]
    frozen = {}
    if split != "val":
        val_file = paths.metrics_path(run, "val")
        if val_file.is_file():
            val = json.loads(val_file.read_text(encoding="utf-8"))
            validate_metrics(val)
            if val["split"] != "val":
                raise ValueError(f"{val_file} must contain validation metrics")
            frozen = {"threshold": val["threshold"], "theta": val["alarm"]["theta"],
                      "k": val["alarm"]["k"], "baseline_run": val.get("baseline_run"),
                      "fa_cap": val.get("fa_cap")}
        elif any(value is None for value in (threshold, theta, k)):
            raise ValueError("Held-out evaluation needs metrics_val.json or explicit "
                             "--threshold, --theta and --k")
    eval_args = {"tune": bool(tune), "threshold": threshold, "theta": theta, "k": k,
                 "baseline_run": None if baseline_run is None else str(baseline_run)}
    if frozen:
        eval_args["val_operating_point"] = frozen
    if (not force and existing.is_file() and preds_file.is_file()
            and existing.stat().st_mtime >= preds_file.stat().st_mtime
            and json.loads(existing.read_text(encoding="utf-8")).get("eval_args") == eval_args):
        print(f"metrics already current: {existing}")
        return existing
    preds = pd.read_parquet(paths.preds_path(run, split))
    frames = None
    try:
        index_path = paths.frame_index_path(data_root)
        if index_path.is_file():
            frames = pd.read_parquet(index_path)
            frames = frames[frames["split"] == split]
    except RuntimeError:  # no data root configured: skip the coverage check
        frames = None
    validate_preds(preds, frames)
    tuned = tune_on_val(run, cfg, Path(baseline_run) if baseline_run else None) if tune else frozen
    threshold = threshold if threshold is not None else tuned.get("threshold", cfg.threshold)
    theta = theta if theta is not None else tuned.get("theta", cfg.alarm.theta)
    k = k if k is not None else tuned.get("k", cfg.alarm.k)
    metrics = compute_metrics(preds, split=split, threshold=float(threshold), theta=float(theta),
                              k=int(k), cloudy=load_cloud_tags(paths.cloud_tags_file()),
                              rate_minutes=list(cfg.detect_rate_minutes),
                              fixed_threshold=float(cfg.diagnostics.fixed_threshold))
    metrics["tuned_on"] = "val" if tune or frozen else None
    metrics["baseline_run"] = tuned.get("baseline_run")
    metrics["fa_cap"] = tuned.get("fa_cap")
    metrics["eval_args"] = eval_args  # a later call with the same options may skip recomputing
    validate_metrics(metrics)
    out = paths.metrics_path(run, split)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    validate_metrics(out)
    if plots:
        from smokesentry.eval.plots import write_plots

        write_plots(preds, run / f"plots_{split}", f"({run.name}, {split})")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="runs/<run_id> folder")
    ap.add_argument("--split", choices=["val", "test", "check", "test2"], required=True)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--theta", type=float, default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--tune-on-val", action="store_true")
    ap.add_argument("--baseline-run", type=Path, default=None,
                    help="single-frame baseline run whose val FA rate caps the alarm sweep")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--force", action="store_true", help="recompute metrics even if current")
    ap.add_argument("--rescore", action="store_true",
                    help="recompute from the existing preds parquet (no model), keeping tuning")
    ap.add_argument("--plots", action="store_true", help="write plots_{split}/ next to the run")
    args = ap.parse_args(argv)
    out = run_eval(args.run, args.split, threshold=args.threshold, theta=args.theta, k=args.k,
                   tune=args.tune_on_val, baseline_run=args.baseline_run,
                   data_root=args.data_root, force=args.force, rescore=args.rescore,
                   plots=args.plots)
    print(out.read_text(encoding="utf-8"))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
