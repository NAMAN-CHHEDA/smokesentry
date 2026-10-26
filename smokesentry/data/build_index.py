"""Build the C1 frame index from raw FIgLib folders (design doc sections 4.2, 4.3 and 7).

python -m smokesentry.data.build_index [--data-root DIR]
    [--split-csv data/splits/figlib_split_v1.csv]
"""

from __future__ import annotations

import argparse
import hashlib
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from smokesentry import paths
from smokesentry.contracts import validate_frame_index
from smokesentry.data.boxes import boxed_frames

FNAME_RE = re.compile(r"^(?P<epoch>\d+)_(?P<offset>[+-]?\d+)\.jpg$")


def normalize_figlib_name(name: str) -> str:
    """Turn URL-encoded plus and minus signs back into + and -."""
    for token, sign in (("%%2B", "+"), ("%%2b", "+"), ("%2B", "+"), ("%2b", "+"),
                        ("%%2D", "-"), ("%%2d", "-"), ("%2D", "-"), ("%2d", "-")):
        name = name.replace(token, sign)
    return name


def parse_frame(path: Path) -> dict:
    """Parse {fire_id}/{epoch_s}_{offset_s}.jpg (section 4.2 reference parser)."""
    m = FNAME_RE.match(normalize_figlib_name(path.name))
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
    boxed = boxed_frames(root)
    rows = []
    skipped = 0
    for fire_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        for jpg in sorted(fire_dir.glob("*.jpg")):
            try:
                rec = parse_frame(jpg)
            except ValueError:
                skipped += 1
                continue
            try:
                with Image.open(jpg) as im:
                    w, h = im.size
            except (UnidentifiedImageError, OSError):
                skipped += 1
                continue
            rec.update(
                raw_path=jpg.relative_to(root).as_posix(), orig_h=h, orig_w=w,
                has_mask=False, has_box=(rec["fire_id"], rec["offset_s"]) in boxed,
            )
            rows.append(rec)
    if not rows:
        raise FileNotFoundError(f"no FIgLib frames found under {raw_dir}")
    df = pd.DataFrame(rows)
    # A few tarballs store the same offset twice, once with '+' and once with '%%2B'.
    prefer_plain = df["raw_path"].str.contains("%").astype("int8")
    df = df.assign(_prefer=prefer_plain).sort_values(
        ["fire_id", "offset_s", "_prefer"], kind="stable")
    before = len(df)
    df = df.drop_duplicates(["fire_id", "offset_s"], keep="first").drop(columns="_prefer")
    skipped += before - len(df)
    if skipped:
        warnings.warn(f"skipped {skipped} unreadable, oddly named, or duplicate frames",
                      stacklevel=2)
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


def index_stamp(root: str | Path | None = None, split_csv: Path | None = None) -> str:
    """Jpeg count, label-csv count, and a hash of the split file."""
    raw = paths.raw_figlib_dir(root)
    csv_dir = raw.parent / "figlib_labels" / "csv"
    n_jpg = sum(1 for _ in raw.glob("*/*.jpg")) if raw.is_dir() else 0
    label_hash = hashlib.sha256()
    n_csv = 0
    if csv_dir.is_dir():
        for path in sorted(csv_dir.glob("*.csv")):
            n_csv += 1
            label_hash.update(path.name.encode())
            label_hash.update(path.read_bytes())
    split_path = Path(split_csv) if split_csv is not None else paths.figlib_split_file()
    if split_path.is_file():
        digest = hashlib.sha256(split_path.read_bytes()).hexdigest()[:12]
    else:
        digest = "none"
    return f"{n_jpg} {n_csv} {digest} {label_hash.hexdigest()[:12]}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--split-csv", type=Path, default=paths.figlib_split_file())
    ap.add_argument("--force", action="store_true", help="rebuild even if the stamp matches")
    args = ap.parse_args(argv)
    stamp_path = paths.index_dir(args.data_root) / "frames.stamp"
    stamp = index_stamp(args.data_root, args.split_csv)
    out = paths.frame_index_path(args.data_root)
    fresh = stamp_path.is_file() and stamp_path.read_text(encoding="utf-8").strip() == stamp
    if out.is_file() and fresh and not args.force:
        print(f"frame index up to date ({stamp} jpgs,label-csvs): {out}")
        return
    df = build_index(paths.raw_figlib_dir(args.data_root), args.split_csv)
    out = write_frame_index(df, args.data_root)
    stamp_path.write_text(stamp + "\n", encoding="utf-8")
    counts = df.groupby("split")["fire_id"].nunique().to_dict()
    print(f"wrote {out}: {len(df)} frames, fires per split {counts}, "
          f"positive share {np.mean(df['label']):.3f}")


if __name__ == "__main__":
    main()
