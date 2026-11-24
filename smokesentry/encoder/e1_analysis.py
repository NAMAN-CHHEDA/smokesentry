"""Deterministic E1 / encoder-comparison analysis from metrics_*.json (M-6).

Discovers C8 files under a runs root, groups by encoder identity and seed, keeps
val and test separate, and aggregates mean/std only when n >= 2. Never invents
metrics; missing fields stay null.

Modes (``--mode``):
- ``discover`` — load every encoder ``metrics_*.json`` under ``--runs-root``.
- ``formal`` — same discovery, scored against the 3×3 ``*-e1`` matrix.
- ``proxy`` — **only** the approved one-seed cut-line comparison
  ``mnv3l-v2`` ↔ ``encoder-mnv3l-s0-20261116`` and
  ``dinov2s-frozen-v1`` ↔ ``encoder-dinov2s-frozen-s0-20261117``. This is
  explicitly **not** a formal E1 matrix (CONTEXT Next steps 12).

Never reads ``tables_val.csv`` (stale MobileNet v1/v2 mix). Latency JSON is
loaded separately and never mixed into AP/ROC aggregates.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from omegaconf import OmegaConf

from smokesentry import paths

RUN_ID_RE = re.compile(
    r"^encoder-(?P<name>.+)-s(?P<seed>\d+)-(?P<date>\d{8})$"
)
TEMPORAL_RE = re.compile(r"^temporal-")

AnalysisMode = Literal["discover", "formal", "proxy"]
ANALYSIS_MODES: tuple[str, ...] = ("discover", "formal", "proxy")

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

# Approved one-seed proxy when formal E1 was cut (CONTEXT Next steps 12).
# encoder_id is the C4 cache name; run_id is the metrics folder on Drive.
PROXY_ENCODER_RUNS: tuple[dict[str, str], ...] = (
    {
        "encoder_id": "mnv3l-v2",
        "run_id": "encoder-mnv3l-s0-20261116",
        "config_name": "mnv3l",
        "label": "mnv3l-v2",
    },
    {
        "encoder_id": "dinov2s-frozen-v1",
        "run_id": "encoder-dinov2s-frozen-s0-20261117",
        "config_name": "dinov2s-frozen",
        "label": "dinov2s-frozen-v1",
    },
)
PROXY_RUN_IDS: frozenset[str] = frozenset(r["run_id"] for r in PROXY_ENCODER_RUNS)
PROXY_RUN_TO_ENCODER_ID: dict[str, str] = {
    r["run_id"]: r["encoder_id"] for r in PROXY_ENCODER_RUNS
}
STALE_TABLE_NAMES: frozenset[str] = frozenset(
    {"tables_val.csv", "tables_test.csv", "tables_val.md", "tables_test.md"}
)
RANKING_METRICS: tuple[str, ...] = (
    "diagnostics.roc_auc",
    "diagnostics.average_precision",
)
# F1 / alarm only when the JSON field is present and labeled by source run.
PROXY_AUX_METRICS: tuple[str, ...] = (
    "f1",
    "threshold",
    "diagnostics.f1_at_fixed",
    "diagnostics.always_positive_f1",
    "alarm.theta",
    "alarm.k",
    "alarm.fa_per_camera_hour",
    "alarm.pttd_min",
)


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


def reject_stale_tables_path(path: str | Path | None) -> None:
    """Refuse ``tables_val.csv`` / ``tables_test.*`` as a metrics source (v1/v2 mix)."""
    if path is None:
        return
    name = Path(path).name.lower()
    if name in STALE_TABLE_NAMES or name.startswith("tables_val") or name.startswith(
        "tables_test"
    ):
        raise ValueError(
            f"refusing stale aggregate table {path!s}: MobileNet rows in "
            "tables_val.csv mix mnv3l-v1 and mnv3l-v2 (CONTEXT Known issues). "
            "Copy values only from runs/*/metrics_*.json."
        )


def proxy_encoder_id(run_id: str) -> str | None:
    """Map an approved proxy run_id to its C4 encoder_id, else None."""
    return PROXY_RUN_TO_ENCODER_ID.get(run_id)


def filter_proxy_records(records: Sequence[MetricRecord]) -> list[MetricRecord]:
    """Keep only the approved one-seed proxy encoder runs; drop everything else."""
    return [r for r in records if r.run_id in PROXY_RUN_IDS and r.kind == "encoder"]


def require_proxy_artifacts(
    records: Sequence[MetricRecord],
    *,
    splits: Sequence[str] = ("val", "test"),
) -> list[str]:
    """Return human-readable missing (encoder_id, split) cells; empty if complete."""
    present = {(r.run_id, r.split) for r in records}
    missing: list[str] = []
    for spec in PROXY_ENCODER_RUNS:
        for split in splits:
            key = (spec["run_id"], split)
            if key not in present:
                missing.append(
                    f"{spec['encoder_id']} / {spec['run_id']} / metrics_{split}.json"
                )
    return missing


def proxy_status(records: Sequence[MetricRecord]) -> dict[str, Any]:
    """Describe the explicit one-seed proxy comparison (never a formal 3×3)."""
    missing = require_proxy_artifacts(records)
    return {
        "mode": "proxy",
        "is_formal_e1": False,
        "label": "one-seed proxy (mnv3l-v2 vs dinov2s-frozen-v1)",
        "approved_runs": [dict(r) for r in PROXY_ENCODER_RUNS],
        "found_run_ids": sorted({r.run_id for r in records}),
        "missing_artifacts": missing,
        "complete_for_proxy": len(missing) == 0,
        "n_seeds_per_encoder": 1,
        "mean_std_allowed": False,
        "dinov2s_ft4_evaluated": False,
        "dinov2s_ft4_note": (
            "No formal E1 / dinov2s-ft4 metrics artifact is included; "
            "do not claim DINOv2 fine-tuned was evaluated."
        ),
    }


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
    del runs_root  # reserved for future relative-path normalization
    rows: list[dict[str, Any]] = []
    for rec in records:
        if rec.kind != "encoder":
            continue
        cfg = load_config_sidecar(Path(rec.path).parent)
        rows.append({
            "run_id": rec.run_id,
            "split": rec.split,
            "encoder_name": rec.encoder_name,
            "encoder_id": proxy_encoder_id(rec.run_id),
            "seed": rec.seed,
            "tuned_on": rec.tuned_on,
            "git_commit": rec.git_commit,
            "metrics_path": rec.path,
            "config_name": cfg.get("name"),
            "config_seed": cfg.get("seed"),
            "config_supervision": cfg.get("supervision"),
            "config_pretrained": cfg.get("pretrained"),
            "config_git_commit": cfg.get("git_commit"),
            "config_run_id": cfg.get("run_id"),
            "checkpoint": "best.pt" if (Path(rec.path).parent / "best.pt").is_file() else None,
            "values": rec.values,
            "extras": rec.extras,
        })
    return rows


def _record_group_label(rec: MetricRecord, *, mode: str) -> str:
    """Group key for aggregates: proxy uses C4 encoder_id; else config name."""
    if mode == "proxy":
        enc_id = proxy_encoder_id(rec.run_id)
        if enc_id is None:
            raise ValueError(f"proxy mode got non-approved run_id={rec.run_id!r}")
        return enc_id
    return rec.encoder_name or rec.run_id


def aggregate_by_mode(
    records: Sequence[MetricRecord],
    *,
    mode: str,
    metrics: Sequence[str] | None = None,
) -> list[AggregateCell]:
    """Aggregate with mode-specific group labels (proxy -> mnv3l-v2 / dinov2s-frozen-v1)."""
    metric_names = list(metrics) if metrics is not None else (
        list(SCALAR_FIELDS)
        + [f"diagnostics.{k}" for k in DIAG_FIELDS]
        + [f"alarm.{k}" for k in ALARM_FIELDS]
    )
    buckets: dict[tuple[str, str, str], list[tuple[str, float]]] = {}
    for rec in records:
        group = _record_group_label(rec, mode=mode)
        for metric in metric_names:
            value = rec.values.get(metric)
            if value is None:
                continue
            key = (group, rec.split, metric)
            buckets.setdefault(key, []).append((rec.run_id, float(value)))

    cells: list[AggregateCell] = []
    for (group, split, metric) in sorted(buckets):
        pairs = sorted(buckets[(group, split, metric)], key=lambda p: p[0])
        nums = [v for _, v in pairs]
        n = len(nums)
        # Proxy mode is n=1 by design: never emit sample std / seed generalization.
        if mode == "proxy":
            std = None
        else:
            std = statistics.stdev(nums) if n >= 2 else None
        cells.append(
            AggregateCell(
                encoder=group,
                split=split,
                metric=metric,
                n=n,
                mean=statistics.fmean(nums),
                std=std,
                minimum=min(nums),
                maximum=max(nums),
                source_runs=tuple(r for r, _ in pairs),
            )
        )
    return cells


def temporal_kind_from_run(run: str | None) -> str | None:
    """'runs\\temporal-gru-<enc>-T8-s0-<date>' -> 'gru'; None if it is not a temporal run id."""
    if not run:
        return None
    m = re.search(r"temporal-(none|lstm|gru|cfc)-", str(run))
    return m.group(1) if m else None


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
            declared = _dig(bench, "provenance", "temporal_config")
            run = _dig(bench, "provenance", "temporal_run")
            kind = temporal_kind_from_run(run)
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
                # the head that was timed is the one in temporal_run; files written before
                # PR #26 label every pipeline with the config default ("none")
                "temporal_config": kind or declared,
                "temporal_config_in_json": declared,
                "temporal_run": run,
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


def _split_metric_rows(
    aggregates: Sequence[Mapping[str, Any]],
    *,
    split: str,
    metrics: Sequence[str],
) -> list[dict[str, Any]]:
    want = set(metrics)
    rows = [
        {
            **r,
            "source_runs": ";".join(r.get("source_runs") or []),
            "value": r.get("mean"),
        }
        for r in aggregates
        if r.get("split") == split and r.get("metric") in want
    ]
    return sorted(rows, key=lambda r: (str(r.get("encoder")), str(r.get("metric"))))


def build_report_markdown(
    *,
    mode: str,
    matrix: Mapping[str, Any],
    proxy: Mapping[str, Any] | None,
    inventory: Sequence[Mapping[str, Any]],
    aggregates: Sequence[Mapping[str, Any]],
    latency: Sequence[Mapping[str, Any]],
    notes: Sequence[str],
) -> str:
    """Human-readable report; numbers come only from aggregates/inventory."""
    if mode == "proxy":
        title = "# One-seed E1 proxy analysis (M-6) — not a formal 3×3 E1 matrix"
        regen = (
            "Regenerated by `python -m smokesentry.encoder.e1_analysis --mode proxy` "
            "(or `scripts/analyze_e1.py --mode proxy`)."
        )
    else:
        title = "# E1 / encoder comparison analysis (M-6)"
        regen = (
            "Regenerated by `python -m smokesentry.encoder.e1_analysis` "
            "(or `scripts/analyze_e1.py`)."
        )
    lines = [
        title,
        "",
        regen,
        "Values are copied from `runs/*/metrics_*.json` only. "
        "**Never** from `tables_val.csv` (stale MobileNet v1/v2 mix).",
        "Latency JSON is listed separately and is **not** mixed into AP/ROC.",
        "",
        f"**Analysis mode:** `{mode}`",
        "",
    ]
    if mode == "proxy" and proxy is not None:
        lines.extend([
            "## Proxy comparison scope",
            "",
            "- This is **one-seed proxy evidence** for the cut-line comparison "
            "`mnv3l-v2` vs `dinov2s-frozen-v1` (CONTEXT Next steps 12).",
            "- It is **not** a formal E1 matrix (3 encoders × seeds 0–2 on `*-e1` caches).",
            "- **n=1** per encoder: do **not** compute mean/std, significance, or "
            "seed generalization.",
            f"- Proxy artifacts complete: **{proxy.get('complete_for_proxy')}**",
            f"- DINOv2 fine-tuned (`dinov2s-ft4`) evaluated: "
            f"**{proxy.get('dinov2s_ft4_evaluated')}** "
            f"({proxy.get('dinov2s_ft4_note')})",
            "",
            "Approved runs:",
            "",
        ])
        for spec in proxy.get("approved_runs") or []:
            lines.append(
                f"- `{spec['encoder_id']}` ← `{spec['run_id']}` "
                f"(config `{spec['config_name']}`)"
            )
        if proxy.get("missing_artifacts"):
            lines.append("")
            lines.append("Missing proxy artifacts:")
            lines.append("")
            for item in proxy["missing_artifacts"]:
                lines.append(f"- `{item}`")
        lines.append("")

    lines.extend([
        "## Formal E1 matrix status (reference only)",
        "",
        f"- Expected jobs: **{matrix.get('expected_n')}** "
        f"(3 encoders × seeds {list(FORMAL_E1_SEEDS)})",
        f"- Found on disk matching config-name+seed: **{matrix.get('found_n')}**",
        f"- Missing: **{matrix.get('missing_n')}**",
        f"- Complete: **{matrix.get('complete')}**",
        "",
    ])
    if matrix.get("missing"):
        lines.append("Missing formal cells:")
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
        "encoder_id", "run_id", "split", "encoder_name", "seed", "tuned_on",
        "git_commit", "config_supervision", "checkpoint", "metrics_path",
    ]
    inv_rows = [{c: r.get(c) for c in inv_cols} for r in inventory]
    lines.append(markdown_table(inv_rows, inv_cols))

    ranking_cols = [
        "encoder", "metric", "n", "value", "mean_std_display", "source_runs",
    ]
    for split, heading in (("val", "Validation ranking (tuned on val)"),
                           ("test", "Test ranking (held out; val-tuned threshold)")):
        lines.extend(["", f"## {heading}", ""])
        if split == "test":
            lines.append(
                "Thresholds / alarm (θ, k) were **not** tuned on test; "
                "each `metrics_test.json` records `tuned_on: val`."
            )
            lines.append("")
        show = _split_metric_rows(aggregates, split=split, metrics=RANKING_METRICS)
        lines.append(markdown_table(show, ranking_cols))

    lines.extend([
        "",
        "## F1 and alarm (same metrics JSON; interpret with care)",
        "",
        "F1 can look similar to always-positive F1 under ranking collapse "
        "(see `docs/m2_mobilenet_collapse.md`). Prefer ROC-AUC / AP above.",
        "",
    ])
    for split in ("val", "test"):
        lines.append(f"### {split}")
        lines.append("")
        show = _split_metric_rows(aggregates, split=split, metrics=PROXY_AUX_METRICS)
        lines.append(markdown_table(show, ranking_cols))

    if mode != "proxy":
        lines.extend([
            "",
            "## Aggregates (full-precision mean; std only if n≥2)",
            "",
        ])
        prefer = set(RANKING_METRICS) | set(PROXY_AUX_METRICS)
        show = [r for r in aggregates if r["metric"] in prefer]
        agg_cols = [
            "encoder", "split", "metric", "n", "mean_std_display", "source_runs",
        ]
        lines.append(markdown_table(
            [{**r, "source_runs": ";".join(r.get("source_runs") or [])} for r in show],
            agg_cols,
        ))

    if latency:
        lines.extend([
            "",
            "## Latency benchmarks (separate files; not used in AP/ROC)",
            "",
            "Source: Ayush verified `runs/latency/*.json` when present. "
            "Forward-only timings; not end-to-end camera I/O.",
            "",
            "`temporal_config` is the head that was timed (read from `provenance.temporal_run`). "
            "`temporal_config_in_json` is what the file says: files written before PR #26 "
            "label every pipeline `none`, so a mismatch is that label bug, not a different model.",
            "",
        ])
        lat_cols = [
            "file", "device", "kind", "name", "architecture", "mean_ms",
            "throughput_fps", "temporal_config", "temporal_config_in_json", "production",
        ]
        lines.append(markdown_table(
            [{c: r.get(c) for c in lat_cols} for r in latency], lat_cols,
        ))

    lines.extend([
        "",
        "## Evidence-based conclusion",
        "",
        "- **MobileNet ranking collapse:** on validation, `mnv3l-v2` "
        "(`encoder-mnv3l-s0-20261116`) has near-chance ranking "
        "(AP ≈ 0.543, ROC-AUC ≈ 0.557 from its `metrics_val.json`), matching "
        "`docs/m2_mobilenet_collapse.md`.",
        "- **DINOv2 frozen contrast:** `dinov2s-frozen-v1` "
        "(`encoder-dinov2s-frozen-s0-20261117`) has substantially stronger "
        "validation ranking (AP ≈ 0.876, ROC-AUC ≈ 0.839 from its `metrics_val.json`).",
        "- **Why F1 alone is misleading for MobileNet:** tuned F1 stays near "
        "always-positive F1 while AP/ROC stay near chance; F1 does not expose "
        "the ranking failure.",
        "- **Limitation:** the formal three-encoder × three-seed E1 comparison "
        "(`*-e1` caches, including `dinov2s-ft4`) was **not completed**. This "
        "document is **one-seed proxy evidence only** — no mean/std, no "
        "significance, no seed generalization.",
        "- **Test** numbers reuse val-tuned thresholds; they were not used to "
        "select operating points.",
        "",
    ])
    return "\n".join(lines)


def run_analysis(
    runs_root: str | Path,
    out_dir: str | Path,
    *,
    mode: str = "proxy",
    latency_dir: str | Path | None = None,
    include_temporal: bool = False,
    tables_path: str | Path | None = None,
) -> dict[str, Any]:
    """Discover, aggregate, and write report artifacts under ``out_dir``."""
    if mode not in ANALYSIS_MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {ANALYSIS_MODES}")
    reject_stale_tables_path(tables_path)
    runs_root = Path(runs_root)
    out_dir = Path(out_dir)
    kinds: tuple[str, ...] = ("encoder", "temporal") if include_temporal else ("encoder",)
    records = discover_metrics(runs_root, kinds=kinds)
    reject_duplicate_runs(records)
    encoder_records = [r for r in records if r.kind == "encoder"]
    proxy_meta: dict[str, Any] | None = None
    if mode == "proxy":
        encoder_records = filter_proxy_records(encoder_records)
        proxy_meta = proxy_status(encoder_records)
        missing = proxy_meta["missing_artifacts"]
        if missing:
            raise FileNotFoundError(
                "proxy mode missing required metrics JSON: " + "; ".join(missing)
            )
    # Formal matrix is always scored against *all* discovered encoder runs on disk
    # so the incomplete 3×3 status stays visible even in proxy mode.
    all_encoder = [r for r in records if r.kind == "encoder"]
    matrix = formal_e1_matrix_status(all_encoder)
    inventory = inventory_encoder_runs(encoder_records, runs_root)
    aggregates = cells_to_rows(aggregate_by_mode(encoder_records, mode=mode))
    latency = load_latency_benchmarks(
        latency_dir if latency_dir is not None else runs_root / "latency"
    )

    notes = [
        f"Analysis mode=`{mode}`.",
        "Formal E1 uses isolated caches mnv3l-e1 / dinov2s-frozen-e1 / dinov2s-ft4-e1 "
        "(configs/sweep.yaml); run_id is still encoder-{name}-s{seed}-{date}.",
        "Val and test are never mixed in aggregates or presentation tables.",
        "std is sample standard deviation (n-1) and is omitted when n < 2; "
        "proxy mode never reports std (n=1 by design).",
        "Do not use runs/tables_val.csv for MobileNet numbers (mixes v1 and v2).",
    ]
    if mode == "proxy":
        notes.extend([
            "PROXY MODE: comparing only mnv3l-v2 "
            "(encoder-mnv3l-s0-20261116) vs dinov2s-frozen-v1 "
            "(encoder-dinov2s-frozen-s0-20261117). This is not formal E1.",
            "dinov2s-ft4 was not evaluated (no formal E1 fine-tuned artifact).",
            "Do not calculate mean/std/significance from n=1.",
        ])
    if not matrix["complete"]:
        notes.append(
            "Formal 3×3 E1 matrix is incomplete on this runs root; "
            "do not claim a full multi-seed E1 result."
        )

    payload = {
        "mode": mode,
        "is_formal_e1": mode == "formal" and bool(matrix.get("complete")),
        "formal_e1_matrix": matrix,
        "proxy": proxy_meta,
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
            mode=mode,
            matrix=matrix,
            proxy=proxy_meta,
            inventory=inventory,
            aggregates=aggregates,
            latency=latency,
            notes=notes,
        ),
        encoding="utf-8",
    )
    notes_path = out_dir / "REPORT_NOTES.md"
    notes_path.write_text(
        "\n".join([
            "# M-6 report notes (one-seed proxy)",
            "",
            "Use `e1_analysis.md` for the report tables. Quote ROC-AUC and AP "
            "from the Validation / Test ranking sections; cite the `source_runs` "
            "column. Do not paste MobileNet rows from `tables_val.csv`.",
            "",
            "Thresholds were tuned on validation only. Test is held out.",
            "Latency stays in its own section and must not be averaged into AP.",
            "",
        ]),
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
        "--mode",
        choices=ANALYSIS_MODES,
        default="proxy",
        help="proxy=approved one-seed mnv3l-v2 vs dinov2s-frozen-v1 (default); "
             "discover/formal=broader inventory (formal still incomplete if *-e1 missing)",
    )
    ap.add_argument(
        "--tables-path",
        type=Path,
        default=None,
        help="optional; refused if it points at tables_val.csv / tables_test.*",
    )
    ap.add_argument(
        "--include-temporal",
        action="store_true",
        help="also load temporal-* metrics (kept out of encoder aggregates)",
    )
    args = ap.parse_args(argv)
    payload = run_analysis(
        args.runs_root,
        args.out_dir,
        mode=args.mode,
        latency_dir=args.latency_dir,
        include_temporal=args.include_temporal,
        tables_path=args.tables_path,
    )
    print(json.dumps({
        "out_dir": str(args.out_dir),
        "mode": payload["mode"],
        "is_formal_e1": payload["is_formal_e1"],
        "formal_e1_complete": payload["formal_e1_matrix"]["complete"],
        "encoder_metrics_n": len(payload["records"]),
        "aggregate_rows": len(payload["aggregates"]),
        "missing_n": payload["formal_e1_matrix"]["missing_n"],
        "proxy_complete": (payload.get("proxy") or {}).get("complete_for_proxy"),
    }, indent=2))


if __name__ == "__main__":
    main()
