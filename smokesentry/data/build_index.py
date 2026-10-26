"""Build the C1 frame index from raw FIgLib folders (design doc sections 4.2, 4.3 and 7).

python -m smokesentry.data.build_index [--data-root DIR]
    [--split-csv data/splits/figlib_split_v1.csv]
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from smokesentry import paths
from smokesentry.contracts import validate_frame_index

FNAME_RE = re.compile(r"^(?P<epoch>\d+)_(?P<offset>[+-]?\d+)\.jpg$")


def parse_frame(path: Path) -> dict:
    """Parse {fire_id}/{epoch_s}_{offset_s}.jpg (section 4.2 reference parser)."""
    m = FNAME_RE.match(path.name)
    if m is None:
        raise ValueError(f"Unexpected FIgLib filename: {path.name}")
    fire_id = path.parent.name
    return {
        "fire_id": fire_id,
        "camera": fire_id.rsplit("_", 1)[-1],
        "epoch_s": int(m["epoch"]),
        "offset_s": int(m["offset"]),
    }


def finalize_index(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived C1 columns, sort and cast dtypes.

    Input needs fire_id, camera, split, offset_s, epoch_s, raw_path, orig_h, orig_w, has_mask,
    has_box. Adds frame_id, frame_idx, prev_gap_s (from offset_s, not epoch_s), label, proc_path.
    """
    df = df.sort_values(["fire_id", "offset_s"], kind="stable").reset_index(drop=True)
    df["frame_id"] = df["fire_id"] + "/" + df["offset_s"].astype(int).astype(str)
    df["frame_idx"] = df.groupby("fire_id").cumcount()
    df["prev_gap_s"] = df.groupby("fire_id")["offset_s"].diff()
    df["label"] = (df["offset_s"] >= 0).astype(int)
    df["proc_path"] = [
        paths.processed_frame_relpath(f, o) for f, o in zip(df["fire_id"], df["offset_s"],
                                                            strict=True)
    ]
    dtypes = {
        "frame_idx": "int16", "offset_s": "int32", "epoch_s": "int64", "prev_gap_s": "float32",
        "label": "int8", "orig_h": "int16", "orig_w": "int16", "has_mask": "bool",
        "has_box": "bool",
    }
    df = df.astype(dtypes)
    cols = ["frame_id", "fire_id", "camera", "split", "frame_idx", "offset_s", "epoch_s",
            "prev_gap_s", "label", "raw_path", "proc_path", "orig_h", "orig_w", "has_mask",
            "has_box"]
    return df[cols]


def read_split_csv(split_csv: Path) -> dict[str, str]:
    """fire_id -> split from a fire_id,split CSV."""
    s = pd.read_csv(split_csv, dtype=str)
    if list(s.columns) != ["fire_id", "split"]:
        raise ValueError(f"{split_csv} must have columns fire_id,split")
    return dict(zip(s["fire_id"], s["split"], strict=True))


def build_index(raw_dir: Path, split_csv: Path) -> pd.DataFrame:
    """Scan raw_dir/{fire_id}/*.jpg and return the C1 DataFrame (not yet written).

    raw_dir must be <data-root>/raw/figlib; raw_path is stored relative to <data-root>.
    Fires missing from split_csv get split "omitted" with a warning.
    """
    raw_dir = Path(raw_dir)
    root = raw_dir.parents[1]
    split_of = read_split_csv(Path(split_csv))
    rows = []
    for fire_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        for jpg in sorted(fire_dir.glob("*.jpg")):
            rec = parse_frame(jpg)
            with Image.open(jpg) as im:
                w, h = im.size
            rec.update(
                raw_path=jpg.relative_to(root).as_posix(), orig_h=h, orig_w=w,
                # TODO(D-0): set from the FIgLib annotations once their location/format is known.
                has_mask=False, has_box=False,
            )
            rows.append(rec)
    if not rows:
        raise FileNotFoundError(f"no FIgLib frames found under {raw_dir}")
    df = pd.DataFrame(rows)
    unknown = sorted(set(df["fire_id"]) - set(split_of))
    if unknown:
        warnings.warn(f"{len(unknown)} fires not in {split_csv}; marked 'omitted'", stacklevel=2)
    df["split"] = df["fire_id"].map(split_of).fillna("omitted")
    return finalize_index(df)


def load_frame_index(root: str | Path | None = None, split: str | None = None) -> pd.DataFrame:
    """Read C1 from <root>/index/frames.parquet, optionally filtered to one split."""
    df = pd.read_parquet(paths.frame_index_path(root))
    if split is not None:
        df = df[df["split"] == split].reset_index(drop=True)
    return df


def write_frame_index(df: pd.DataFrame, root: str | Path | None = None) -> Path:
    """Validate and write C1."""
    validate_frame_index(df)
    out = paths.frame_index_path(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    validate_frame_index(pd.read_parquet(out))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--split-csv", type=Path, default=paths.figlib_split_file())
    args = ap.parse_args(argv)
    df = build_index(paths.raw_figlib_dir(args.data_root), args.split_csv)
    out = write_frame_index(df, args.data_root)
    counts = df.groupby("split")["fire_id"].nunique().to_dict()
    print(f"wrote {out}: {len(df)} frames, fires per split {counts}, "
          f"positive share {np.mean(df['label']):.3f}")


if __name__ == "__main__":
    main()
