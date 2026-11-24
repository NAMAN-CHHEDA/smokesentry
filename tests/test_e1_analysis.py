"""Focused tests for smokesentry.encoder.e1_analysis (synthetic metrics only)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from smokesentry.encoder import e1_analysis as e1


def _write_metrics(run_dir: Path, *, run_id: str, split: str, **fields) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "split": split,
        "n_fires": 2,
        "n_frames": 10,
        "threshold": 0.5,
        "accuracy": 0.5,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "ttd_smokeynet_min": 1.0,
        "n_fires_missed": 0,
        "alarm": {
            "theta": 0.5,
            "k": 1,
            "ttd_mean_min": 1.0,
            "ttd_median_min": 1.0,
            "pttd_min": 1.0,
            "detect_rate_2min": 0.5,
            "detect_rate_5min": 0.5,
            "fa_events": 0,
            "camera_hours": 1.0,
            "fa_per_camera_hour": 0.0,
            "fires_detected": 2,
        },
        "cloud_fa_rate": None,
        "diagnostics": {
            "roc_auc": 0.5,
            "average_precision": 0.5,
            "fixed_threshold": 0.5,
            "f1_at_fixed": 0.5,
            "precision_at_fixed": 0.5,
            "recall_at_fixed": 0.5,
            "always_positive_f1": 0.5,
            "p_smoke_mean_pre_ignition": 0.1,
            "p_smoke_mean_post_ignition": 0.2,
            "p_smoke_min": 0.0,
            "p_smoke_median": 0.1,
            "p_smoke_max": 1.0,
        },
        "latency_ms_per_frame": {"cpu": None, "gpu": None},
        "git_commit": "deadbeef",
        "created_utc": "2026-01-01T00:00:00Z",
        "tuned_on": "val" if split == "val" else None,
        "baseline_run": None,
        "fa_cap": None,
        "eval_args": {"tune": split == "val", "threshold": None, "theta": None,
                      "k": None, "baseline_run": None},
    }
    payload.update(fields)
    path = run_dir / f"metrics_{split}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_parse_encoder_run_id():
    assert e1.parse_encoder_run_id("encoder-mnv3l-s0-20261116") == ("mnv3l", 0)
    assert e1.parse_encoder_run_id("encoder-dinov2s-frozen-s2-20261117") == (
        "dinov2s-frozen", 2,
    )
    assert e1.parse_encoder_run_id("temporal-gru-mnv3l-v2-T2-s0-20261123") == (
        None, None,
    )


def test_discover_and_group(tmp_path: Path):
    root = tmp_path / "runs"
    _write_metrics(
        root / "encoder-mnv3l-s0-20260101",
        run_id="encoder-mnv3l-s0-20260101",
        split="val",
        f1=0.4,
        diagnostics={"roc_auc": 0.55, "average_precision": 0.5,
                     "fixed_threshold": 0.5, "f1_at_fixed": 0.4,
                     "precision_at_fixed": 0.4, "recall_at_fixed": 0.4,
                     "always_positive_f1": 0.5,
                     "p_smoke_mean_pre_ignition": 0.1,
                     "p_smoke_mean_post_ignition": 0.2,
                     "p_smoke_min": 0.0, "p_smoke_median": 0.1, "p_smoke_max": 1.0},
    )
    _write_metrics(
        root / "encoder-mnv3l-s1-20260101",
        run_id="encoder-mnv3l-s1-20260101",
        split="val",
        f1=0.6,
        diagnostics={"roc_auc": 0.65, "average_precision": 0.6,
                     "fixed_threshold": 0.5, "f1_at_fixed": 0.6,
                     "precision_at_fixed": 0.6, "recall_at_fixed": 0.6,
                     "always_positive_f1": 0.5,
                     "p_smoke_mean_pre_ignition": 0.1,
                     "p_smoke_mean_post_ignition": 0.2,
                     "p_smoke_min": 0.0, "p_smoke_median": 0.1, "p_smoke_max": 1.0},
    )
    # temporal should be ignored by default kinds=encoder
    _write_metrics(
        root / "temporal-gru-mnv3l-v2-T2-s0-20260101",
        run_id="temporal-gru-mnv3l-v2-T2-s0-20260101",
        split="val",
        f1=0.9,
    )
    records = e1.discover_metrics(root)
    assert len(records) == 2
    assert {r.seed for r in records} == {0, 1}
    cells = { (c.encoder, c.metric): c for c in e1.aggregate(records) }
    f1 = cells[("mnv3l", "f1")]
    assert f1.n == 2
    assert f1.mean == pytest.approx(0.5)
    assert f1.std == pytest.approx(math.sqrt(0.02))  # sample std of 0.4, 0.6
    assert f1.source_runs == (
        "encoder-mnv3l-s0-20260101",
        "encoder-mnv3l-s1-20260101",
    )


def test_std_omitted_for_single_seed(tmp_path: Path):
    root = tmp_path / "runs"
    _write_metrics(
        root / "encoder-mnv3l-s0-20260101",
        run_id="encoder-mnv3l-s0-20260101",
        split="val",
        f1=0.42,
    )
    cells = e1.aggregate(e1.discover_metrics(root))
    f1 = next(c for c in cells if c.metric == "f1")
    assert f1.n == 1
    assert f1.std is None
    assert "n=1" in e1.format_mean_std(f1)


def test_val_test_not_mixed(tmp_path: Path):
    root = tmp_path / "runs"
    run = root / "encoder-mnv3l-s0-20260101"
    _write_metrics(run, run_id="encoder-mnv3l-s0-20260101", split="val", f1=0.2)
    _write_metrics(run, run_id="encoder-mnv3l-s0-20260101", split="test", f1=0.8)
    cells = e1.aggregate(e1.discover_metrics(root))
    by_split = {(c.split, c.metric): c for c in cells if c.metric == "f1"}
    assert by_split[("val", "f1")].mean == pytest.approx(0.2)
    assert by_split[("test", "f1")].mean == pytest.approx(0.8)


def test_duplicate_runs_rejected(tmp_path: Path):
    root = tmp_path / "runs"
    run = root / "encoder-mnv3l-s0-20260101"
    _write_metrics(run, run_id="encoder-mnv3l-s0-20260101", split="val")
    # second file with same run_id/split via another folder name is still duplicate key
    other = root / "encoder-mnv3l-s0-20260101-copy"
    _write_metrics(other, run_id="encoder-mnv3l-s0-20260101", split="val")
    records = e1.discover_metrics(root)
    with pytest.raises(ValueError, match="duplicate"):
        e1.reject_duplicate_runs(records)


def test_missing_metric_stays_unavailable(tmp_path: Path):
    root = tmp_path / "runs"
    path = _write_metrics(
        root / "encoder-mnv3l-s0-20260101",
        run_id="encoder-mnv3l-s0-20260101",
        split="val",
    )
    raw = json.loads(path.read_text())
    del raw["diagnostics"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    rec = e1.load_metric_file(path)
    assert rec.values["diagnostics.average_precision"] is None
    cells = e1.aggregate([rec], metrics=["diagnostics.average_precision"])
    assert cells == []  # no numeric values -> no aggregate row


def test_formal_matrix_incomplete(tmp_path: Path):
    root = tmp_path / "runs"
    _write_metrics(
        root / "encoder-mnv3l-s0-20260101",
        run_id="encoder-mnv3l-s0-20260101",
        split="val",
    )
    status = e1.formal_e1_matrix_status(e1.discover_metrics(root))
    assert status["complete"] is False
    assert status["found_n"] == 1
    assert status["missing_n"] == 8


def test_split_mismatch_raises(tmp_path: Path):
    root = tmp_path / "runs"
    run = root / "encoder-mnv3l-s0-20260101"
    path = _write_metrics(run, run_id="encoder-mnv3l-s0-20260101", split="val")
    raw = json.loads(path.read_text())
    raw["split"] = "test"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="split mismatch"):
        e1.discover_metrics(root)


def test_deterministic_ordering(tmp_path: Path):
    root = tmp_path / "runs"
    for seed, f1 in ((1, 0.3), (0, 0.1), (2, 0.5)):
        _write_metrics(
            root / f"encoder-mnv3l-s{seed}-20260101",
            run_id=f"encoder-mnv3l-s{seed}-20260101",
            split="val",
            f1=f1,
        )
    records = e1.discover_metrics(root)
    assert [r.seed for r in records] == [0, 1, 2]
    cell = next(c for c in e1.aggregate(records) if c.metric == "f1")
    assert cell.source_runs == (
        "encoder-mnv3l-s0-20260101",
        "encoder-mnv3l-s1-20260101",
        "encoder-mnv3l-s2-20260101",
    )


def test_run_analysis_writes_artifacts(tmp_path: Path):
    root = tmp_path / "runs"
    out = tmp_path / "out"
    _write_metrics(
        root / "encoder-dinov2s-frozen-s0-20260101",
        run_id="encoder-dinov2s-frozen-s0-20260101",
        split="val",
        f1=0.7,
    )
    payload = e1.run_analysis(root, out)
    assert (out / "e1_analysis.json").is_file()
    assert (out / "e1_analysis.md").is_file()
    assert (out / "e1_aggregates.csv").is_file()
    assert payload["formal_e1_matrix"]["complete"] is False
    assert payload["aggregates"]
