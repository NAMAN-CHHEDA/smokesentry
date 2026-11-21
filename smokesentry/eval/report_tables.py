"""Merge C8 metrics files into report tables: mean ± std over seeds (task AG-9).

python -m smokesentry.eval.report_tables [--runs-root runs] [--split test] [--out-dir runs]

Runs are grouped by run_id with the seed (and the trailing date) removed, e.g.
temporal-cfc-mnv3l-v1-T4-s0-20261101 and ...-s1-20261102 -> temporal-cfc-mnv3l-v1-T4.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from smokesentry import paths
from smokesentry.contracts import validate_metrics

SEED_RE = re.compile(r"-s\d+(-\d{8})?$")
METRICS = [
    "f1", "precision", "recall", "accuracy", "ttd_smokeynet_min", "n_fires_missed",
    "alarm.pttd_min", "alarm.ttd_mean_min", "alarm.detect_rate_2min", "alarm.detect_rate_5min",
    "alarm.fa_events", "alarm.fa_per_camera_hour", "cloud_fa_rate",
    "diagnostics.roc_auc", "diagnostics.average_precision", "diagnostics.always_positive_f1",
]


def group_id(run_id: str) -> str:
    """run_id minus the seed (and trailing yyyymmdd)."""
    return SEED_RE.sub("", run_id)


def collect_metrics(runs_root: str | Path, split: str) -> pd.DataFrame:
    """Every runs/*/metrics_{split}.json, validated and flattened (alarm.* columns)."""
    rows = []
    for p in sorted(Path(runs_root).glob(f"*/metrics_{split}.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        validate_metrics(m)
        rows.append(m)
    if not rows:
        return pd.DataFrame()
    df = pd.json_normalize(rows)
    df["group"] = df["run_id"].map(group_id)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One row per group: n_runs, and {metric}_mean / {metric}_std (sample std, NaN if 1 run)."""
    cols = [c for c in METRICS if c in df.columns]
    num = df[["group", *cols]].copy()
    num[cols] = num[cols].apply(pd.to_numeric, errors="coerce")
    g = num.groupby("group")
    out = g.size().rename("n_runs").to_frame()
    for c in cols:
        out[f"{c}_mean"] = g[c].mean()
        out[f"{c}_std"] = g[c].std(ddof=1)
    return out.reset_index()


def to_markdown(summary: pd.DataFrame, digits: int = 3) -> str:
    """Markdown table with 'mean ± std' cells (no extra dependency)."""
    metrics = [c[: -len("_mean")] for c in summary.columns if c.endswith("_mean")]
    header = ["group", "n_runs", *metrics]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for _, r in summary.iterrows():
        cells = [str(r["group"]), str(int(r["n_runs"]))]
        for m in metrics:
            mean, std = r[f"{m}_mean"], r[f"{m}_std"]
            if pd.isna(mean):
                cells.append("—")
            elif pd.isna(std):
                cells.append(f"{mean:.{digits}f}")
            else:
                cells.append(f"{mean:.{digits}f} ± {std:.{digits}f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_tables(runs_root: str | Path, split: str, out_dir: str | Path) -> tuple[Path, Path]:
    df = collect_metrics(runs_root, split)
    if df.empty:
        raise FileNotFoundError(f"no metrics_{split}.json under {runs_root}")
    summary = summarize(df)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = out_dir / f"tables_{split}.csv", out_dir / f"tables_{split}.md"
    summary.replace({np.nan: None}).to_csv(csv_path, index=False)
    md_path.write_text(to_markdown(summary), encoding="utf-8")
    return csv_path, md_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, default=paths.runs_dir())
    ap.add_argument("--split", default="test")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    csv_path, md_path = write_tables(args.runs_root, args.split, args.out_dir or args.runs_root)
    print(md_path.read_text(encoding="utf-8"))
    print(f"wrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
