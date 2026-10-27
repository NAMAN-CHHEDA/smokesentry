"""Diagnostic plots for one run's C5 predictions (run_eval --plots)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def p_vs_minutes(preds: pd.DataFrame) -> pd.DataFrame:
    """Mean p_smoke per whole minute from ignition, first within each fire, then over fires.

    Returns columns minute, mean_p, n_fires. Minute m holds offsets in [60m, 60m + 60).
    """
    df = preds.assign(minute=np.floor(preds["offset_s"] / 60.0).astype(int))
    per_fire = df.groupby(["fire_id", "minute"])["p_smoke"].mean().reset_index()
    out = per_fire.groupby("minute")["p_smoke"].agg(mean_p="mean", n_fires="size")
    return out.reset_index()


def write_plots(preds: pd.DataFrame, out_dir: str | Path, title: str = "") -> list[Path]:
    """score_hist.png (p_smoke by label) and p_vs_minutes.png. Returns the written files."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bins = np.linspace(0, 1, 41)
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, name, color in ((0, "pre-ignition (label 0)", "#4c78a8"),
                               (1, "post-ignition (label 1)", "#e45756")):
        ax.hist(preds.loc[preds["label"] == label, "p_smoke"], bins=bins, alpha=0.6,
                label=name, color=color)
    ax.set(xlabel="p_smoke", ylabel="frames", title=f"Score histogram {title}".strip())
    ax.legend()
    fig.tight_layout()
    hist = out_dir / "score_hist.png"
    fig.savefig(hist, dpi=120)
    plt.close(fig)

    curve = p_vs_minutes(preds)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(curve["minute"], curve["mean_p"], marker=".", color="#e45756")
    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax.set(xlabel="minutes from ignition", ylabel="mean p_smoke (over fires)", ylim=(0, 1),
           title=f"Mean p_smoke vs time {title}".strip())
    fig.tight_layout()
    line = out_dir / "p_vs_minutes.png"
    fig.savefig(line, dpi=120)
    plt.close(fig)
    curve.to_csv(out_dir / "p_vs_minutes.csv", index=False)
    return [hist, line]
