"""Pointing table for the report (task S-5): Grad-CAM vs Grad-CAM++ vs a random point.

python -m smokesentry.explain.pointing_table --runs runs/xai-gradcam-... runs/xai-gradcampp-...
    [--out runs/xai-pointing-table]
python -m smokesentry.explain.pointing_table --smoke-test

Every number comes from the runs' pointing.csv (hit per frame) and pointing_baseline.csv
(box_share per frame), both written by smokesentry.explain.gradcam. The random row is the mean
box_share over the same frames, i.e. the expected hit rate of a uniformly random point.
Writes pointing_table.csv and pointing_table.md to --out and prints the markdown.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import pandas as pd

from smokesentry import paths
from smokesentry.explain.pointing import (
    BASELINE_COLUMNS,
    POINTING_COLUMNS,
    write_baseline_csv,
    write_pointing_csv,
)

TABLE_COLUMNS = ["method", "frames", "fires", "hits", "hit_rate", "times_random"]


def load_run(run: str | Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """(pointing rows, baseline rows or None) of one xai run folder."""
    run = Path(run)
    hits = pd.read_csv(run / "pointing.csv", dtype={"fire_id": str})
    missing = set(POINTING_COLUMNS) - set(hits.columns)
    if missing:
        raise ValueError(f"{run / 'pointing.csv'} lacks {sorted(missing)}")
    hits["hit"] = hits["hit"].astype(str).str.lower().isin({"true", "1"})
    base_path = run / "pointing_baseline.csv"
    base = pd.read_csv(base_path, dtype={"fire_id": str}) if base_path.is_file() else None
    if base is not None and set(BASELINE_COLUMNS) - set(base.columns):
        raise ValueError(f"{base_path} lacks {BASELINE_COLUMNS}")
    return hits, base


def pointing_table(runs: list[str | Path]) -> pd.DataFrame:
    """One row per method plus a `random` row over the frames every method scored."""
    hits_all, bases = [], []
    for run in runs:
        hits, base = load_run(run)
        hits_all.append(hits)
        if base is not None:
            bases.append(base)
    hits = pd.concat(hits_all, ignore_index=True)
    if hits.duplicated(["fire_id", "offset_s", "method"]).any():
        raise ValueError("the same frame and method appears in two runs")
    rows = [{"method": m, "frames": len(g), "fires": g["fire_id"].nunique(),
             "hits": int(g["hit"].sum()), "hit_rate": float(g["hit"].mean())}
            for m, g in hits.groupby("method", sort=True)]
    random_rate = None
    if bases:
        base = pd.concat(bases).drop_duplicates(["fire_id", "offset_s"])
        common = hits.groupby(["fire_id", "offset_s"]).size().reset_index()[["fire_id",
                                                                              "offset_s"]]
        base = common.merge(base, on=["fire_id", "offset_s"], how="inner")
        if len(base):
            random_rate = float(base["box_share"].mean())
            rows.append({"method": "random", "frames": len(base),
                         "fires": base["fire_id"].nunique(), "hits": None,
                         "hit_rate": random_rate})
    table = pd.DataFrame(rows)
    table["hits"] = table["hits"].astype("Int64")
    table["times_random"] = (table["hit_rate"] / random_rate) if random_rate else None
    return table[TABLE_COLUMNS]


def to_markdown(table: pd.DataFrame) -> str:
    """Plain pipe table (no tabulate dependency); rates as given, not rounded away."""
    lines = ["| " + " | ".join(TABLE_COLUMNS) + " |", "|" + "---|" * len(TABLE_COLUMNS)]
    for rec in table.to_dict("records"):
        cells = ["" if v is None or v is pd.NA or (isinstance(v, float) and pd.isna(v))
                 else str(v)
                 for v in (rec[c] for c in TABLE_COLUMNS)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_table(table: pd.DataFrame, out: str | Path) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "pointing_table.csv", index=False)
    (out / "pointing_table.md").write_text(to_markdown(table), encoding="utf-8")
    return out


def _smoke_runs(tmp: Path) -> list[Path]:
    """Two tiny synthetic xai runs (gradcam hits 2/3, gradcampp 1/3, box_share 0.1)."""
    frames = [("F1", 0), ("F1", 60), ("F2", 0)]
    runs = []
    for method, hits in (("gradcam", [1, 1, 0]), ("gradcampp", [1, 0, 0])):
        run = tmp / f"xai-{method}-smoke"
        write_pointing_csv([{"fire_id": f, "offset_s": o, "method": method, "hit": bool(h)}
                            for (f, o), h in zip(frames, hits, strict=True)], run)
        write_baseline_csv([{"fire_id": f, "offset_s": o, "box_share": 0.1}
                            for f, o in frames], run)
        runs.append(run)
    return runs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args(argv)
    if args.smoke_test:
        tmp = Path(tempfile.mkdtemp(prefix="pointing-smoke-"))
        runs, out = _smoke_runs(tmp), args.out or tmp / "table"
    else:
        if not args.runs:
            ap.error("--runs is required without --smoke-test")
        runs, out = args.runs, args.out or paths.run_dir("xai-pointing-table")
    table = pointing_table(runs)
    write_table(table, out)
    print(to_markdown(table), end="")
    print(f"wrote {out / 'pointing_table.md'}")


if __name__ == "__main__":
    main()
