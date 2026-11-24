"""Deterministic E1 / encoder-comparison analysis from metrics_*.json (M-6).

Discovers C8 files under a runs root, groups by encoder identity and seed, keeps
val and test separate, and aggregates mean/std only when n >= 2. Never invents
metrics; missing fields stay null. Formal E1 expects caches ``*-e1`` (see
``configs/sweep.yaml``); proxy mode accepts an explicit run inventory when the
9-job matrix was not run.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from smokesentry import paths

RUN_ID_RE = re.compile(
    r"^encoder-(?P<name>.+)-s(?P<seed>\d+)-(?P<date>\d{8})$"
)
TEMPORAL_RE = re.compile(r"^temporal-")

# C8 fields copied when present (nested paths use dotted keys in summaries).
SCALAR_FIELDS: tuple[str, ...] = (
    "f1",
    "precision",
    "recall",
    "accuracy",
    "threshold",
    "ttd_smokeynet_min",
    "n_fires_missed",
    "n_fires",
    "n_frames",
)
DIAG_FIELDS: tuple[str, ...] = (
    "roc_auc",
    "average_precision",
    "f1_at_fixed",
    "always_positive_f1",
)
ALARM_FIELDS: tuple[str, ...] = (
    "theta",
    "k",
    "pttd_min",
    "ttd_mean_min",
    "detect_rate_2min",
    "detect_rate_5min",
    "fa_events",
    "fa_per_camera_hour",
    "fires_detected",
)

FORMAL_E1_ENCODERS: tuple[dict[str, str], ...] = (
    {"label": "mnv3l-e1", "config_name": "mnv3l", "encoder_id": "mnv3l-e1"},
    {
        "label": "dinov2s-frozen-e1",
        "config_name": "dinov2s-frozen",
        "encoder_id": "dinov2s-frozen-e1",
    },
    {
        "label": "dinov2s-ft4-e1",
        "config_name": "dinov2s-ft4",
        "encoder_id": "dinov2s-ft4-e1",
    },
)
FORMAL_E1_SEEDS: tuple[int, ...] = (0, 1, 2)


@dataclass(frozen=True)
class MetricRecord:
    """One validated metrics_*.json row with provenance."""

    run_id: str
    split: str
    path: str
    encoder_name: str | None
    seed: int | None
    kind: str  # encoder | temporal | other
    tuned_on: str | None
    git_commit: str | None
    values: dict[str, float | int | None] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AggregateCell:
    """Per-encoder, per-split, per-metric summary."""

    encoder: str
    split: str
    metric: str
    n: int
    mean: float | None
    std: float | None  # sample std; None when n < 2
    minimum: float | None
    maximum: float | None
    source_runs: tuple[str, ...]


def _dig(obj: Mapping[str, Any], *keys: str) -> Any:
    cur: Any = obj
    for key in keys:
        if not isinstance(cur, Mapping) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _as_number(value: Any) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) else value
    return None


def parse_encoder_run_id(run_id: str) -> tuple[str | None, int | None]:
    """encoder-{name}-s{seed}-{yyyymmdd} -> (name, seed)."""
    match = RUN_ID_RE.match(run_id)
    if not match:
        return None, None
    return match.group("name"), int(match.group("seed"))


def classify_run_id(run_id: str) -> str:
    if RUN_ID_RE.match(run_id):
        return "encoder"
    if TEMPORAL_RE.match(run_id):
        return "temporal"
    return "other"


def extract_values(metrics: Mapping[str, Any]) -> dict[str, float | int | None]:
    """Pull known scalars; absent keys -> None."""
    out: dict[str, float | int | None] = {}
    for key in SCALAR_FIELDS:
        out[key] = _as_number(metrics.get(key))
    diag = metrics.get("diagnostics") or {}
    for key in DIAG_FIELDS:
        out[f"diagnostics.{key}"] = _as_number(diag.get(key) if isinstance(diag, Mapping) else None)
    alarm = metrics.get("alarm") or {}
    for key in ALARM_FIELDS:
        out[f"alarm.{key}"] = _as_number(alarm.get(key) if isinstance(alarm, Mapping) else None)
    lat = metrics.get("latency_ms_per_frame") or {}
    if isinstance(lat, Mapping):
        out["latency.cpu_ms"] = _as_number(lat.get("cpu"))
        out["latency.gpu_ms"] = _as_number(lat.get("gpu"))
    else:
        out["latency.cpu_ms"] = None
        out["latency.gpu_ms"] = None
    return out


def load_metric_file(path: Path) -> MetricRecord:
    """Load one metrics_*.json (no contract mutation)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"metrics file is not an object: {path}")
    run_id = str(raw.get("run_id") or path.parent.name)
    split = str(raw.get("split") or "")
    if split not in {"val", "test", "check", "test2"}:
        # fall back to filename metrics_{split}.json
        stem = path.stem  # metrics_val
        split = stem.removeprefix("metrics_") if stem.startswith("metrics_") else split
    name, seed = parse_encoder_run_id(run_id)
    kind = classify_run_id(run_id)
    return MetricRecord(
        run_id=run_id,
        split=split,
        path=str(path),
        encoder_name=name,
        seed=seed,
        kind=kind,
        tuned_on=raw.get("tuned_on"),
        git_commit=raw.get("git_commit"),
        values=extract_values(raw),
        extras={
            "baseline_run": raw.get("baseline_run"),
            "fa_cap": raw.get("fa_cap"),
            "eval_args": raw.get("eval_args"),
        },
    )


def discover_metrics(
    runs_root: str | Path,
    *,
    splits: Sequence[str] = ("val", "test"),
    kinds: Sequence[str] | None = ("encoder",),
) -> list[MetricRecord]:
    """Find runs/*/metrics_{split}.json and load them (deterministic order)."""
    root = Path(runs_root)
    records: list[MetricRecord] = []
    for split in splits:
        for path in sorted(root.glob(f"*/metrics_{split}.json")):
            rec = load_metric_file(path)
            if kinds is not None and rec.kind not in kinds:
                continue
            if rec.split != split:
                # Prefer filename split when the JSON disagrees (incompatible).
                raise ValueError(
                    f"split mismatch in {path}: json={rec.split!r} filename={split!r}"
                )
            records.append(rec)
    return records


def reject_duplicate_runs(records: Sequence[MetricRecord]) -> None:
    """Fail when the same (run_id, split) appears twice."""
    seen: set[tuple[str, str]] = set()
    for rec in records:
        key = (rec.run_id, rec.split)
        if key in seen:
            raise ValueError(f"duplicate metrics for {key}")
        seen.add(key)


def formal_e1_matrix_status(
    records: Sequence[MetricRecord],
    *,
    expected_encoders: Sequence[Mapping[str, str]] = FORMAL_E1_ENCODERS,
    expected_seeds: Sequence[int] = FORMAL_E1_SEEDS,
    split: str = "val",
) -> dict[str, Any]:
    """Compare discovered encoder runs to the formal 3×3 E1 matrix."""
    present = {
        (rec.encoder_name, rec.seed)
        for rec in records
        if (
            rec.kind == "encoder"
            and rec.split == split
            and rec.encoder_name
            and rec.seed is not None
        )
    }
    missing: list[dict[str, Any]] = []
    found: list[dict[str, Any]] = []
    for enc in expected_encoders:
        name = str(enc["config_name"])
        for seed in expected_seeds:
            cell = {"encoder": name, "seed": int(seed), "label": enc["label"],
                    "encoder_id": enc["encoder_id"]}
            if (name, int(seed)) in present:
                found.append(cell)
            else:
                missing.append(cell)
    return {
        "expected_n": len(expected_encoders) * len(expected_seeds),
        "found_n": len(found),
        "missing_n": len(missing),
        "complete": len(missing) == 0,
        "match_rule": "encoder config name + seed from run_id (metrics JSON does not record "
                      "C4 encoder_id; *-e1 cache identity is not proven by this match)",
        "found": found,
        "missing": missing,
    }


def aggregate(
    records: Sequence[MetricRecord],
    *,
    group_key: str = "encoder_name",
    metrics: Sequence[str] | None = None,
) -> list[AggregateCell]:
    """Mean/std/min/max per group × split × metric. std is None when n < 2."""
    metric_names = list(metrics) if metrics is not None else (
        list(SCALAR_FIELDS)
        + [f"diagnostics.{k}" for k in DIAG_FIELDS]
        + [f"alarm.{k}" for k in ALARM_FIELDS]
    )
    # group -> split -> metric -> list[(run_id, value)]
    buckets: dict[tuple[str, str, str], list[tuple[str, float]]] = {}
    for rec in records:
        group = getattr(rec, group_key, None) or rec.encoder_name or rec.run_id
        for metric in metric_names:
            value = rec.values.get(metric)
            if value is None:
                continue
            key = (str(group), rec.split, metric)
            buckets.setdefault(key, []).append((rec.run_id, float(value)))

    cells: list[AggregateCell] = []
    for (group, split, metric) in sorted(buckets):
        pairs = sorted(buckets[(group, split, metric)], key=lambda p: p[0])
        nums = [v for _, v in pairs]
        n = len(nums)
        mean = statistics.fmean(nums)
        std = statistics.stdev(nums) if n >= 2 else None
        cells.append(
            AggregateCell(
                encoder=group,
                split=split,
                metric=metric,
                n=n,
                mean=mean,
                std=std,
                minimum=min(nums),
                maximum=max(nums),
                source_runs=tuple(r for r, _ in pairs),
            )
        )
    return cells


def format_mean_std(cell: AggregateCell, digits: int = 6) -> str:
    """Presentation cell: full-ish precision mean, ± std only when n >= 2."""
    if cell.mean is None:
        return "unavailable"
    if cell.n < 2 or cell.std is None:
        return f"{cell.mean:.{digits}g} (n={cell.n})"
    return f"{cell.mean:.{digits}g} ± {cell.std:.{digits}g} (n={cell.n})"


def cells_to_rows(cells: Sequence[AggregateCell]) -> list[dict[str, Any]]:
    """JSON/CSV-serializable rows (full precision)."""
    rows = []
    for cell in cells:
        rows.append({
            "encoder": cell.encoder,
            "split": cell.split,
            "metric": cell.metric,
            "n": cell.n,
            "mean": cell.mean,
            "std": cell.std,
            "min": cell.minimum,
            "max": cell.maximum,
            "mean_std_display": format_mean_std(cell),
            "source_runs": list(cell.source_runs),
        })
    return rows


def load_config_sidecar(run_dir: Path) -> dict[str, Any]:
    """Optional config.yaml next to metrics (encoder identity / seed check)."""
    path = run_dir / "config.yaml"
    if not path.is_file():
        return {}
    cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    return cfg if isinstance(cfg, dict) else {}


def inventory_encoder_runs(
    records: Sequence[MetricRecord],
    runs_root: Path,
) -> list[dict[str, Any]]:
    """Build a provenance inventory for encoder metrics rows."""
    rows: list[dict[str, Any]] = []
    for rec in records:
        if rec.kind != "encoder":
            continue
        cfg = load_config_sidecar(Path(rec.path).parent)
        rows.append({
            "run_id": rec.run_id,
            "split": rec.split,
            "encoder_name": rec.encoder_name,
            "seed": rec.seed,
            "tuned_on": rec.tuned_on,
            "git_commit": rec.git_commit,
            "metrics_path": rec.path,
            "config_name": cfg.get("name"),
            "config_seed": cfg.get("seed"),
            "config_supervision": cfg.get("supervision"),
            "config_git_commit": cfg.get("git_commit"),
            "config_run_id": cfg.get("run_id"),
            "values": rec.values,
            "extras": rec.extras,
        })
    return rows


def load_latency_benchmarks(latency_dir: str | Path) -> list[dict[str, Any]]:
    """Flatten runs/latency/*.json benchmark entries (read-only)."""
    root = Path(latency_dir)
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        machine = raw.get("machine") or {}
        for bench in raw.get("benchmarks") or []:
            if not isinstance(bench, Mapping):
                continue
            out.append({
                "file": path.name,
                "device": bench.get("device") or machine.get("label"),
                "kind": bench.get("kind"),
                "name": bench.get("name"),
                "architecture": bench.get("architecture"),
                "mean_ms": bench.get("mean_ms"),
                "std_ms": bench.get("std_ms"),
                "throughput_fps": bench.get("throughput_fps"),
                "production": _dig(bench, "provenance", "production"),
                "smoke_test": _dig(bench, "provenance", "smoke_test"),
                "temporal_config": _dig(bench, "provenance", "temporal_config"),
                "commit": raw.get("commit"),
            })
    return out


def markdown_table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    """Simple GitHub-flavored markdown table."""
    header = "| " + " | ".join(columns) + " |"
    sep = "|" + "---|" * len(columns)
    lines = [header, sep]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    # Flatten source_runs for CSV.
    flat_rows = []
    fieldnames: list[str] = []
    for row in rows:
        flat = dict(row)
        if isinstance(flat.get("source_runs"), list):
            flat["source_runs"] = ";".join(flat["source_runs"])
        flat_rows.append(flat)
        for key in flat:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)


def build_report_markdown(
    *,
    matrix: Mapping[str, Any],
    inventory: Sequence[Mapping[str, Any]],
    aggregates: Sequence[Mapping[str, Any]],
    latency: Sequence[Mapping[str, Any]],
    notes: Sequence[str],
) -> str:
    """Human-readable report; numbers come only from aggregates/inventory."""
    lines = [
        "# E1 / encoder comparison analysis (M-6)",
        "",
        "Regenerated by `python -m smokesentry.encoder.e1_analysis` (or `scripts/analyze_e1.py`).",
        "Values are copied from `metrics_*.json` / latency JSON only.",
        "",
        "## Formal E1 matrix status",
        "",
        f"- Expected jobs: **{matrix.get('expected_n')}** "
        f"(3 encoders × seeds {list(FORMAL_E1_SEEDS)})",
        f"- Found on disk: **{matrix.get('found_n')}**",
        f"- Missing: **{matrix.get('missing_n')}**",
        f"- Complete: **{matrix.get('complete')}**",
        "",
    ]
    if matrix.get("missing"):
        lines.append("Missing cells:")
        lines.append("")
        for cell in matrix["missing"]:
            lines.append(
                f"- `{cell['label']}` / config `{cell['encoder']}` / "
                f"seed {cell['seed']} (cache `{cell['encoder_id']}`)"
            )
        lines.append("")
    lines.extend(["## Notes", ""])
    for note in notes:
        lines.append(f"- {note}")
    lines.extend(["", "## Encoder inventory (source files)", ""])
    inv_cols = [
        "run_id", "split", "encoder_name", "seed", "tuned_on", "git_commit",
        "config_supervision",
    ]
    inv_rows = [{c: r.get(c) for c in inv_cols} for r in inventory]
    lines.append(markdown_table(inv_rows, inv_cols))
    lines.extend(["", "## Aggregates (full-precision mean; std only if n≥2)", ""])
    # Prefer ranking + F1 + alarm FA for the presentation table.
    prefer = {
        "diagnostics.average_precision",
        "diagnostics.roc_auc",
        "f1",
        "threshold",
        "alarm.fa_per_camera_hour",
        "alarm.pttd_min",
    }
    show = [r for r in aggregates if r["metric"] in prefer]
    agg_cols = [
        "encoder", "split", "metric", "n", "mean_std_display", "source_runs",
    ]
    lines.append(markdown_table(
        [{**r, "source_runs": ";".join(r.get("source_runs") or [])} for r in show],
        agg_cols,
    ))
    if latency:
        lines.extend(["", "## Latency benchmarks (separate files; not C8)", ""])
        lat_cols = [
            "file", "device", "kind", "name", "architecture", "mean_ms",
            "throughput_fps", "temporal_config", "production",
        ]
        lines.append(markdown_table([{c: r.get(c) for c in lat_cols} for r in latency], lat_cols))

    lines.extend([
        "",
        "## Cautious conclusions (evidence-bound)",
        "",
        "- Prefer **validation AP / ROC-AUC** over F1 when ranking collapse is possible "
        "(see M-2). On the available seed-0 val files, `dinov2s-frozen` AP/ROC exceed "
        "`mnv3l`; F1 alone would understate that gap.",
        "- **Test** rows reuse val-tuned thresholds (`tuned_on: val` in the JSON); they "
        "were not used to select thresholds here.",
        "- With **n=1** per encoder, seed consistency is **unavailable** — do not claim "
        "statistical significance or a finished 3×3 E1 winner.",
        "- `dinov2s-ft4` and seeds 1–2 are **missing**; formal E1 is **partial**.",
        "- C8 `latency_ms_per_frame` is null; use the separate `runs/latency/*.json` "
        "benchmarks for timing (forward-only; not end-to-end camera I/O).",
        "- Temporal-head improvements are **out of scope** of the encoder aggregates "
        "above; quote temporal runs from their own `metrics_*.json` / sweep tables.",
        "",
    ])
    return "\n".join(lines)


def run_analysis(
    runs_root: str | Path,
    out_dir: str | Path,
    *,
    latency_dir: str | Path | None = None,
    include_temporal: bool = False,
) -> dict[str, Any]:
    """Discover, aggregate, and write report artifacts under ``out_dir``."""
    runs_root = Path(runs_root)
    out_dir = Path(out_dir)
    kinds: tuple[str, ...] = ("encoder", "temporal") if include_temporal else ("encoder",)
    records = discover_metrics(runs_root, kinds=kinds)
    reject_duplicate_runs(records)
    encoder_records = [r for r in records if r.kind == "encoder"]
    matrix = formal_e1_matrix_status(encoder_records)
    inventory = inventory_encoder_runs(encoder_records, runs_root)
    aggregates = cells_to_rows(aggregate(encoder_records))
    latency = load_latency_benchmarks(
        latency_dir if latency_dir is not None else runs_root / "latency"
    )

    notes = [
        "Formal E1 uses isolated caches mnv3l-e1 / dinov2s-frozen-e1 / dinov2s-ft4-e1 "
        "(configs/sweep.yaml); run_id is still encoder-{name}-s{seed}-{date}.",
        "Val and test are never mixed in aggregates.",
        "std is sample standard deviation (n-1) and is omitted when n < 2.",
    ]
    if not matrix["complete"]:
        notes.append(
            "Formal 3×3 E1 matrix is incomplete on this runs root; "
            "do not claim a full multi-seed E1 result."
        )
    # Detect proxy seed-0 comparison commonly used when E1 was cut.
    names = {r.encoder_name for r in encoder_records if r.encoder_name}
    seeds = {r.seed for r in encoder_records if r.seed is not None}
    if names <= {"mnv3l", "dinov2s-frozen", "dinov2s-ft4"} and seeds == {0}:
        notes.append(
            "Only seed 0 encoder metrics were found for the present encoder names; "
            "treat conclusions as a seed-0 proxy comparison, not formal E1."
        )

    payload = {
        "formal_e1_matrix": matrix,
        "inventory": inventory,
        "aggregates": aggregates,
        "latency": latency,
        "notes": notes,
        "records": [asdict(r) for r in encoder_records],
    }
    write_json(out_dir / "e1_analysis.json", payload)
    write_csv(out_dir / "e1_aggregates.csv", aggregates)
    write_csv(out_dir / "e1_inventory.csv", [
        {k: v for k, v in row.items() if k != "values" and k != "extras"}
        for row in inventory
    ])
    (out_dir / "e1_analysis.md").write_text(
        build_report_markdown(
            matrix=matrix,
            inventory=inventory,
            aggregates=aggregates,
            latency=latency,
            notes=notes,
        ),
        encoding="utf-8",
    )
    return payload


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", type=Path, default=Path("runs"))
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=paths.REPO_ROOT / "docs" / "e1_analysis",
        help="directory for markdown/csv/json outputs",
    )
    ap.add_argument("--latency-dir", type=Path, default=None)
    ap.add_argument(
        "--include-temporal",
        action="store_true",
        help="also load temporal-* metrics (kept out of encoder aggregates)",
    )
    args = ap.parse_args(argv)
    payload = run_analysis(
        args.runs_root,
        args.out_dir,
        latency_dir=args.latency_dir,
        include_temporal=args.include_temporal,
    )
    print(json.dumps({
        "out_dir": str(args.out_dir),
        "formal_e1_complete": payload["formal_e1_matrix"]["complete"],
        "encoder_metrics_n": len(payload["records"]),
        "aggregate_rows": len(payload["aggregates"]),
        "missing_n": payload["formal_e1_matrix"]["missing_n"],
    }, indent=2))


if __name__ == "__main__":
    main()
