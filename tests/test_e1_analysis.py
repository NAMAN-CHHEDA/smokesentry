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
            "precision_at_fixed": 0.4,
            "recall_at_fixed": 0.4,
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
        "tuned_on": "val" if split == "val" else "val",
        "baseline_run": None,
        "fa_cap": None,
        "eval_args": {"tune": split == "val", "threshold": None, "theta": None,
                      "k": None, "baseline_run": None},
    }
    payload.update(fields)
    path = run_dir / f"metrics_{split}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _write_proxy_pair(root: Path, *, mnv_ap: float = 0.543, dino_ap: float = 0.876) -> None:
    """Approved proxy run_ids with val+test metrics."""
    mnv = "encoder-mnv3l-s0-20261116"
    dino = "encoder-dinov2s-frozen-s0-20261117"
    for split in ("val", "test"):
        _write_metrics(
            root / mnv,
            run_id=mnv,
            split=split,
            f1=0.67,
            diagnostics={
                "roc_auc": 0.556,
                "average_precision": mnv_ap,
                "fixed_threshold": 0.5,
                "f1_at_fixed": 0.0,
                "precision_at_fixed": 0.0,
                "recall_at_fixed": 0.0,
                "always_positive_f1": 0.67,
                "p_smoke_mean_pre_ignition": 0.1,
                "p_smoke_mean_post_ignition": 0.2,
                "p_smoke_min": 0.0,
                "p_smoke_median": 0.1,
                "p_smoke_max": 0.49,
            },
        )
        _write_metrics(
            root / dino,
            run_id=dino,
            split=split,
            f1=0.76,
            diagnostics={
                "roc_auc": 0.839,
                "average_precision": dino_ap,
                "fixed_threshold": 0.5,
                "f1_at_fixed": 0.76,
                "precision_at_fixed": 0.7,
                "recall_at_fixed": 0.7,
                "always_positive_f1": 0.67,
                "p_smoke_mean_pre_ignition": 0.2,
                "p_smoke_mean_post_ignition": 0.7,
                "p_smoke_min": 0.0,
                "p_smoke_median": 0.4,
                "p_smoke_max": 1.0,
            },
        )
    (root / mnv / "config.yaml").write_text(
        "name: mnv3l\nseed: 0\npretrained: true\nsupervision: mil\n", encoding="utf-8"
    )
    (root / dino / "config.yaml").write_text(
        "name: dinov2s-frozen\nseed: 0\npretrained: true\nsupervision: mil\n",
        encoding="utf-8",
    )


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
    _write_metrics(
        root / "temporal-gru-mnv3l-v2-T2-s0-20260101",
        run_id="temporal-gru-mnv3l-v2-T2-s0-20260101",
        split="val",
        f1=0.9,
    )
    records = e1.discover_metrics(root)
    assert len(records) == 2
    assert {r.seed for r in records} == {0, 1}
    cells = {(c.encoder, c.metric): c for c in e1.aggregate(records)}
    f1 = cells[("mnv3l", "f1")]
    assert f1.n == 2
    assert f1.mean == pytest.approx(0.5)
    assert f1.std == pytest.approx(math.sqrt(0.02))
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
    assert cells == []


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


def test_reject_stale_tables_val_csv(tmp_path: Path):
    bad = tmp_path / "tables_val.csv"
    bad.write_text("group,n_runs\nencoder-mnv3l,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tables_val"):
        e1.reject_stale_tables_path(bad)
    with pytest.raises(ValueError, match="tables_val"):
        e1.run_analysis(tmp_path / "runs", tmp_path / "out", tables_path=bad)


def test_proxy_filters_encoder_ids_and_labels(tmp_path: Path):
    root = tmp_path / "runs"
    _write_proxy_pair(root)
    # Extra non-proxy encoder must be ignored in proxy mode.
    _write_metrics(
        root / "encoder-dinov2s-ft4-s0-20261118",
        run_id="encoder-dinov2s-ft4-s0-20261118",
        split="val",
        f1=0.99,
    )
    out = tmp_path / "out"
    payload = e1.run_analysis(root, out, mode="proxy")
    assert payload["mode"] == "proxy"
    assert payload["is_formal_e1"] is False
    assert payload["proxy"]["is_formal_e1"] is False
    assert payload["proxy"]["dinov2s_ft4_evaluated"] is False
    assert payload["proxy"]["mean_std_allowed"] is False
    run_ids = {r["run_id"] for r in payload["records"]}
    assert run_ids == e1.PROXY_RUN_IDS
    encoders = {row["encoder"] for row in payload["aggregates"]}
    assert encoders == {"mnv3l-v2", "dinov2s-frozen-v1"}
    assert "dinov2s-ft4" not in encoders
    md = (out / "e1_analysis.md").read_text(encoding="utf-8")
    assert "not a formal 3×3 E1 matrix" in md
    assert "one-seed proxy" in md.lower() or "One-seed E1 proxy" in md
    assert "Validation ranking" in md
    assert "Test ranking" in md
    assert "tables_val.csv" in md
    assert "dinov2s-ft4" in md  # noted as not evaluated
    assert "±" not in md.split("## Latency")[0]  # no mean±std in quality tables


def test_proxy_no_mean_std_claims(tmp_path: Path):
    root = tmp_path / "runs"
    _write_proxy_pair(root)
    cells = e1.aggregate_by_mode(e1.filter_proxy_records(e1.discover_metrics(root)),
                                 mode="proxy")
    assert cells
    assert all(c.n == 1 and c.std is None for c in cells)
    assert all("n=1" in e1.format_mean_std(c) for c in cells)
    assert all("±" not in e1.format_mean_std(c) for c in cells)


def test_proxy_val_test_separated_in_report(tmp_path: Path):
    root = tmp_path / "runs"
    _write_proxy_pair(root, mnv_ap=0.11, dino_ap=0.99)
    # Make test AP distinct
    path = root / "encoder-mnv3l-s0-20261116" / "metrics_test.json"
    raw = json.loads(path.read_text())
    raw["diagnostics"]["average_precision"] = 0.22
    path.write_text(json.dumps(raw), encoding="utf-8")
    payload = e1.run_analysis(root, tmp_path / "out", mode="proxy")
    by = {(r["encoder"], r["split"], r["metric"]): r for r in payload["aggregates"]}
    assert by[("mnv3l-v2", "val", "diagnostics.average_precision")]["mean"] == (
        pytest.approx(0.11)
    )
    assert by[("mnv3l-v2", "test", "diagnostics.average_precision")]["mean"] == (
        pytest.approx(0.22)
    )
    assert by[("dinov2s-frozen-v1", "val", "diagnostics.average_precision")][
        "mean"
    ] == pytest.approx(0.99)


def test_proxy_missing_artifact_raises(tmp_path: Path):
    root = tmp_path / "runs"
    _write_metrics(
        root / "encoder-mnv3l-s0-20261116",
        run_id="encoder-mnv3l-s0-20261116",
        split="val",
    )
    with pytest.raises(FileNotFoundError, match="dinov2s-frozen-v1"):
        e1.run_analysis(root, tmp_path / "out", mode="proxy")


def test_proxy_missing_ft4_flagged(tmp_path: Path):
    root = tmp_path / "runs"
    _write_proxy_pair(root)
    payload = e1.run_analysis(root, tmp_path / "out", mode="proxy")
    assert payload["proxy"]["dinov2s_ft4_evaluated"] is False
    assert "fine-tuned" in payload["proxy"]["dinov2s_ft4_note"].lower()


def test_run_analysis_discover_writes_artifacts(tmp_path: Path):
    root = tmp_path / "runs"
    out = tmp_path / "out"
    _write_metrics(
        root / "encoder-dinov2s-frozen-s0-20260101",
        run_id="encoder-dinov2s-frozen-s0-20260101",
        split="val",
        f1=0.7,
    )
    payload = e1.run_analysis(root, out, mode="discover")
    assert (out / "e1_analysis.json").is_file()
    assert (out / "e1_analysis.md").is_file()
    assert (out / "e1_aggregates.csv").is_file()
    assert payload["formal_e1_matrix"]["complete"] is False
    assert payload["aggregates"]


def test_proxy_encoder_id_mapping():
    assert e1.proxy_encoder_id("encoder-mnv3l-s0-20261116") == "mnv3l-v2"
    assert e1.proxy_encoder_id("encoder-dinov2s-frozen-s0-20261117") == "dinov2s-frozen-v1"
    assert e1.proxy_encoder_id("encoder-mnv3l-s0-20261026") is None


def test_latency_pipeline_label_comes_from_the_timed_run(tmp_path: Path):
    """Files written before PR #26 say temporal_config 'none' for a GRU pipeline."""
    from smokesentry.encoder.e1_analysis import load_latency_benchmarks, temporal_kind_from_run

    assert temporal_kind_from_run("runs\\temporal-gru-dinov2s-frozen-v1-T8-s0-20261123") == "gru"
    assert temporal_kind_from_run(None) is None and temporal_kind_from_run("encoder-x") is None
    d = tmp_path / "latency"
    d.mkdir()
    (d / "a.json").write_text(json.dumps({"benchmarks": [{
        "kind": "pipeline", "name": "full_pipeline", "device": "cuda", "mean_ms": 1.0,
        "provenance": {"temporal_config": "none", "production": True,
                       "temporal_run": "runs\\temporal-gru-x-T8-s0-20261123"},
    }, {"kind": "encoder", "name": "enc", "device": "cuda", "mean_ms": 2.0, "provenance": {}}]}),
        encoding="utf-8")
    rows = load_latency_benchmarks(d)
    assert (rows[0]["temporal_config"], rows[0]["temporal_config_in_json"]) == ("gru", "none")
    assert rows[1]["temporal_config"] is None
