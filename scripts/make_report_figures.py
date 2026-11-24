"""Vector figures for the final report (docs/report/latex/figures), from the Drive runs folder.

python scripts/make_report_figures.py --runs <runs folder> \
    --derived <folder with n3/ and rescore/> --audit <audit.csv> --out docs/report/latex/figures

Reads only files that the evaluation harness and the analysis tools wrote (metrics, p_vs_minutes,
the N-3 summary, the cloud rate per run). Nothing is typed in from memory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

COL = {"gru": "#1b7837", "lstm": "#2166ac", "cfc": "#b2182b", "none": "#777777"}
plt.rcParams.update(
    {"font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42, "font.family": "serif"}
)


def pipeline(out: Path) -> None:
    """Block diagram of the pipeline (frame to alarm)."""
    fig, ax = plt.subplots(figsize=(7.0, 1.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 22)
    ax.axis("off")
    boxes = [
        (1, "Frame\n1040x1856"),
        (14, "45 tiles\n224 px"),
        (27, "Tile encoder\nDINOv2 / MobileNetV3"),
        (45, "Cached C4\nfeatures"),
        (58, "Temporal head\nnone / LSTM / GRU / CfC"),
        (76, "Cross-tile\ntransformer"),
        (89, "p(smoke) +\nalarm rule"),
    ]
    widths = [11, 11, 16, 11, 16, 11, 10]
    for (x, label), w in zip(boxes, widths, strict=True):
        ax.add_patch(
            FancyBboxPatch(
                (x, 5), w, 12, boxstyle="round,pad=0.3", fc="#eef2f7", ec="#334155", lw=0.7
            )
        )
        ax.text(x + w / 2, 11, label, ha="center", va="center", fontsize=6.3)
    for (x, _), w, (x2, _) in zip(boxes[:-1], widths[:-1], boxes[1:], strict=True):
        ax.annotate(
            "",
            xy=(x2 - 0.2, 11),
            xytext=(x + w + 0.4, 11),
            arrowprops={"arrowstyle": "->", "lw": 0.8},
        )
    ax.text(
        50,
        1.2,
        "per-gap input dt (real time since the previous frame) feeds every temporal head",
        ha="center",
        fontsize=6,
        style="italic",
    )
    fig.savefig(out / "fig_pipeline.pdf", bbox_inches="tight")
    plt.close(fig)


def p_vs_minutes(runs: Path, out: Path) -> None:
    """Mean p(smoke) by minute relative to ignition on validation, three single-frame models."""
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for run, label, color in (
        ("encoder-dinov2s-frozen-s0-20261117", "DINOv2 encoder", COL["gru"]),
        ("encoder-mnv3l-s0-20261116", "MobileNetV3 encoder", COL["cfc"]),
        ("det-yolo11s-dfire-figlib-s0-20261116", "YOLO11s detector", COL["lstm"]),
    ):
        d = pd.read_csv(runs / run / "plots_val" / "p_vs_minutes.csv")
        ax.plot(d["minute"], d["mean_p"], label=label, color=color, lw=1.0)
    ax.axvline(0, color="k", lw=0.6, ls="--")
    ax.set_xlabel("minutes relative to ignition (validation, 64 fires)")
    ax.set_ylabel("mean p(smoke)")
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(out / "fig_p_vs_minutes.pdf", bbox_inches="tight")
    plt.close(fig)


def seed_scatter(audit: Path, out: Path) -> None:
    """Test AP per seed for every temporal configuration; collapsed seeds in red."""
    a = pd.read_csv(audit)
    a = a[a["run"].str.contains("dinov2s-frozen-v1") & a["has_test"]].copy()
    a["label"] = (
        a["run"]
        .str.replace("temporal-", "", regex=False)
        .str.replace("-dinov2s-frozen-v1", "", regex=False)
    )
    a["label"] = a["label"].str.replace(r"-s\d-\d{8}$", "", regex=True)
    a["collapsed"] = a["val_auc"] < 0.70
    order = [
        "none-T1",
        "lstm-T2",
        "lstm-T4",
        "lstm-T8",
        "lstm-T8-nodt",
        "gru-T2",
        "gru-T4",
        "gru-T8",
        "gru-T8-max",
        "gru-T8-mean",
        "cfc-T2",
        "cfc-T4",
        "cfc-T8",
        "cfc-T8-nots",
    ]
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    rng = np.random.default_rng(0)
    for i, lab in enumerate(order):
        g = a[a["label"] == lab]
        x = i + rng.uniform(-0.12, 0.12, len(g))
        ax.scatter(
            x, g["test_ap"], c=np.where(g["collapsed"], "#b2182b", "#1b7837"), s=14, zorder=3
        )
        h = g[~g["collapsed"]]
        if len(h):
            ax.hlines(h["test_ap"].mean(), i - 0.3, i + 0.3, color="k", lw=0.9, zorder=4)
    enc = pd.read_csv(audit)
    enc = enc[enc["run"] == "encoder-dinov2s-frozen-s0-20261117"]["test_ap"].iloc[0]
    ax.axhline(enc, color="#2166ac", lw=0.8, ls="--")
    ax.text(
        len(order) - 0.5,
        enc + 0.008,
        "single-frame DINOv2",
        color="#2166ac",
        ha="right",
        fontsize=6,
    )
    ax.axhline(0.5, color="#999999", lw=0.5, ls=":")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=40, ha="right")
    ax.set_ylabel("test average precision")
    ax.set_ylim(0.46, 0.84)
    ax.scatter([], [], c="#1b7837", s=14, label="healthy seed")
    ax.scatter([], [], c="#b2182b", s=14, label="collapsed seed (val AUC < 0.70)")
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2)
    fig.savefig(out / "fig_seed_scatter.pdf", bbox_inches="tight")
    plt.close(fig)


def tradeoff(derived: Path, out: Path) -> None:
    """Test pTTD against test false alarms per camera-hour at three validation budgets."""
    s = pd.read_csv(derived / "n3" / "n3_summary_healthy_trimmed.csv")
    s["cfg"] = (
        s["group"]
        .str.replace("temporal-", "", regex=False)
        .str.replace("-dinov2s-frozen-v1", "", regex=False)
    )
    keep = {
        "gru-T8-max": "GRU T8 max",
        "gru-T8": "GRU T8",
        "lstm-T4": "LSTM T4",
        "lstm-T8": "LSTM T8",
        "none-T1": "T=1 head",
        "encoder-dinov2s-frozen": "single-frame DINOv2",
        "det-yolo11s-dfire-figlib": "YOLO11s detector",
    }
    colors = {
        "gru-T8-max": COL["gru"],
        "gru-T8": "#5aae61",
        "lstm-T4": COL["lstm"],
        "lstm-T8": "#92c5de",
        "none-T1": COL["none"],
        "encoder-dinov2s-frozen": "#e08214",
        "det-yolo11s-dfire-figlib": "#762a83",
    }
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for cfg, name in keep.items():
        d = s[s["cfg"] == cfg].copy()
        d["b"] = d["budget"].map({"fa<=1": 0, "fa<=2": 1, "baseline-cap": 2})
        d = d.sort_values("b")
        ax.plot(
            d["test_fa_per_camera_hour_mean"],
            d["test_pttd_min_mean"],
            "-o",
            ms=2.5,
            lw=0.8,
            color=colors[cfg],
            label=name,
        )
    ax.set_xlabel("test false alarms per camera-hour")
    ax.set_ylabel("test penalized TTD (min)")
    ax.legend(frameon=False, fontsize=5.5)
    fig.savefig(out / "fig_tradeoff.pdf", bbox_inches="tight")
    plt.close(fig)


def cloud_bars(derived: Path, out: Path) -> None:
    """Frame false-positive rate on cloudy against clear fires (test), healthy runs."""
    d = pd.read_csv(derived / "rescore" / "cloud_fpr_per_run.csv")
    d = d[(d["split"] == "test") & (~d["collapsed"])]
    d = d[d["run_id"].str.contains("dinov2s-frozen-v1|encoder-dinov2|det-")]
    keep = [
        ("encoder-dinov2s-frozen", "DINOv2\nencoder"),
        ("gru-T8-max", "GRU T8\nmax"),
        ("gru-T8", "GRU T8"),
        ("lstm-T8", "LSTM T8"),
        ("det-yolo11s-dfire-figlib", "YOLO11s\ndetector"),
    ]
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    for i, (lab, _name) in enumerate(keep):
        g = d[d["label"] == lab]
        for j, (col, c) in enumerate((("cloudy_fpr", "#e08214"), ("clear_fpr", "#2166ac"))):
            ax.bar(
                i + (j - 0.5) * 0.38,
                g[col].mean(),
                0.36,
                color=c,
                label=("cloudy fires" if col == "cloudy_fpr" else "clear fires")
                if i == 0
                else None,
                yerr=g[col].std(ddof=1) if len(g) > 1 else None,
                capsize=1.5,
                error_kw={"lw": 0.6},
            )
    ax.set_xticks(range(len(keep)))
    ax.set_xticklabels([n for _, n in keep], fontsize=6)
    ax.set_ylabel("false-positive rate, pre-ignition frames")
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(out / "fig_cloud.pdf", bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--derived", type=Path, required=True, help="folder holding n3/ and rescore/")
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    pipeline(args.out)
    p_vs_minutes(args.runs, args.out)
    seed_scatter(args.audit, args.out)
    tradeoff(args.derived, args.out)
    cloud_bars(args.derived, args.out)
    print("wrote", sorted(p.name for p in args.out.glob("*.pdf")))


if __name__ == "__main__":
    main()
