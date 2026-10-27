"""Dataset statistics and the two report figures (task AG-6).

python -m smokesentry.data.stats [--data-root DIR] [--force]

Writes <data-root>/index/stats.json plus
index/figures/frames_per_split.png and index/figures/missing_frames.png.
Re-running is a no-op when both figures are newer than the frame index.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from smokesentry import paths
from smokesentry.data.build_index import load_frame_index

SPLIT_ORDER = ["train", "val", "test", "check", "test2", "omitted"]
NOMINAL_STEP_S = 60


def missing_per_fire(frames: pd.DataFrame) -> pd.DataFrame:
    """One row per fire: n_frames, n_missing, positive_share.

    A fire's expected length is a 60-second grid from its first offset to its last.
    n_missing = expected - frames on disk (0 when the sequence is already complete).
    """
    rows = []
    for fire_id, group in frames.groupby("fire_id", sort=True):
        offsets = np.sort(group["offset_s"].to_numpy(np.int64))
        if len(offsets) >= 2:
            expected = int(round((offsets[-1] - offsets[0]) / NOMINAL_STEP_S)) + 1
            missing = max(0, expected - len(offsets))
        else:
            missing = 0
        rows.append({
            "fire_id": fire_id,
            "split": group["split"].iloc[0],
            "n_frames": int(len(offsets)),
            "n_missing": int(missing),
            "n_positive": int((group["label"] == 1).sum()),
        })
    return pd.DataFrame(rows)


def summarize(frames: pd.DataFrame) -> dict:
    """JSON-ready counts. Positive share is positives / frames, per split and overall."""
    per = missing_per_fire(frames)
    splits = []
    for split in SPLIT_ORDER:
        sub = frames[frames["split"] == split]
        fires = per[per["split"] == split]
        if sub.empty:
            continue
        splits.append({
            "split": split,
            "n_fires": int(fires["fire_id"].nunique()),
            "n_frames": int(len(sub)),
            "n_positive_frames": int((sub["label"] == 1).sum()),
            "positive_share": float((sub["label"] == 1).mean()),
            "n_fires_with_missing_frames": int((fires["n_missing"] > 0).sum()),
        })
    return {
        "n_fires": int(per["fire_id"].nunique()),
        "n_frames": int(len(frames)),
        "positive_share": float((frames["label"] == 1).mean()),
        "n_fires_with_missing_frames": int((per["n_missing"] > 0).sum()),
        "splits": splits,
    }


def _frames_figure(frames: pd.DataFrame, dest: Path) -> None:
    counts = (frames.groupby(["split", "label"]).size().unstack(fill_value=0)
              .reindex([s for s in SPLIT_ORDER if s in set(frames["split"])]))
    neg = counts[0] if 0 in counts.columns else 0
    pos = counts[1] if 1 in counts.columns else 0
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(counts))
    ax.bar(x, neg, label="negative (offset < 0)")
    ax.bar(x, pos, bottom=neg, label="positive (offset >= 0)")
    ax.set_xticks(x, counts.index.tolist())
    ax.set_ylabel("frames")
    ax.set_title("Frames per split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(dest, dpi=120)
    plt.close(fig)


def _missing_figure(per: pd.DataFrame, dest: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(per["n_missing"], bins=min(40, max(1, int(per["n_missing"].max()) + 1)),
            color="0.35")
    ax.set_xlabel("missing frames on the 60-second grid")
    ax.set_ylabel("fires")
    ax.set_title("Missing frames per fire")
    fig.tight_layout()
    fig.savefig(dest, dpi=120)
    plt.close(fig)


def write_stats(root: str | Path | None = None, force: bool = False) -> Path:
    """Write stats.json and the two figures. Returns the json path."""
    index = paths.index_dir(root)
    fig_dir = index / "figures"
    json_path = index / "stats.json"
    frames_png = fig_dir / "frames_per_split.png"
    missing_png = fig_dir / "missing_frames.png"
    c1 = paths.frame_index_path(root)
    current = (json_path.is_file() and frames_png.is_file() and missing_png.is_file()
               and json_path.stat().st_mtime >= c1.stat().st_mtime)
    if current and not force:
        print(f"stats already current: {json_path}")
        return json_path
    frames = load_frame_index(root)
    summary = summarize(frames)
    fig_dir.mkdir(parents=True, exist_ok=True)
    _frames_figure(frames, frames_png)
    _missing_figure(missing_per_fire(frames), missing_png)
    summary["figures"] = [frames_png.as_posix(), missing_png.as_posix()]
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return json_path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    write_stats(args.data_root, args.force)


if __name__ == "__main__":
    main()
