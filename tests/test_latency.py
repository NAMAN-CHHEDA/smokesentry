"""M-5 latency benchmark: CLI, schema, timing helpers, smoke provenance (CPU only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from smokesentry.data.tiling import N_TILES, TILE
from smokesentry.encoder import latency as lat
from smokesentry.encoder.models import MobileNetV3Tile, build_encoder
from smokesentry.paths import configs_dir
from smokesentry.temporal.models import build_head
from smokesentry.utils import seed_everything


class _TinyEnc(nn.Module):
    """Deterministic stand-in so tests never need ImageNet or DINOv2 weights."""

    D = 8

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3 * TILE * TILE, self.D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.flatten(1))


def test_parse_args_defaults_and_modes():
    enc = lat.parse_args(["--encoder", "mnv3l"])
    assert enc.encoder == "mnv3l" and enc.device == "cpu" and not enc.smoke_test
    assert enc.warmup is None and enc.timed is None
    pipe = lat.parse_args(["--pipeline", "--device", "cuda", "--smoke-test"])
    assert pipe.pipeline and pipe.device == "cuda" and pipe.smoke_test
    with pytest.raises(SystemExit):
        lat.parse_args([])


def test_latency_config_defaults():
    cfg = lat.load_latency_config()
    assert int(cfg.warmup_iterations) == 50
    assert int(cfg.timed_iterations) == 200
    assert int(cfg.batch_size) == 1
    assert int(cfg.seed) == 0
    assert int(cfg.smoke_test.warmup_iterations) == 2
    assert int(cfg.smoke_test.timed_iterations) == 3


def test_make_tile_batch_uses_tiling_constants():
    x = lat.make_tile_batch(1, torch.device("cpu"))
    assert x.shape == (N_TILES, 3, TILE, TILE)
    x2 = lat.make_tile_batch(2, torch.device("cpu"))
    assert x2.shape == (2 * N_TILES, 3, TILE, TILE)


def test_latency_stats_mean_std_min_max_median_p95():
    s = lat.latency_stats([10.0, 20.0, 30.0])
    assert s["mean_ms"] == pytest.approx(20.0)
    assert s["min_ms"] == 10.0 and s["max_ms"] == 30.0
    assert s["std_ms"] == pytest.approx(statistics_pstdev([10.0, 20.0, 30.0]))
    assert s["median_ms"] == pytest.approx(20.0)
    assert s["p95_ms"] == pytest.approx(lat.percentile_ms([10.0, 20.0, 30.0], 95.0))
    assert s["median_model_forward_ms"] == s["median_ms"]
    assert s["p95_model_forward_ms"] == s["p95_ms"]
    assert s["mean_model_forward_ms"] == s["mean_ms"]


def statistics_pstdev(xs: list[float]) -> float:
    import statistics

    return statistics.pstdev(xs)


def test_percentile_ms_empty_and_single():
    with pytest.raises(ValueError, match="timed_iterations"):
        lat.percentile_ms([], 95.0)
    with pytest.raises(ValueError, match="timed_iterations"):
        lat.latency_stats([])
    assert lat.percentile_ms([7.5], 0.0) == 7.5
    assert lat.percentile_ms([7.5], 95.0) == 7.5
    assert lat.percentile_ms([7.5], 100.0) == 7.5
    single = lat.latency_stats([7.5])
    assert single["median_ms"] == 7.5
    assert single["p95_ms"] == 7.5
    assert single["std_ms"] == 0.0


def test_percentile_ms_deterministic():
    xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    assert lat.percentile_ms(xs, 0.0) == 1.0
    assert lat.percentile_ms(xs, 100.0) == 10.0
    assert lat.percentile_ms(xs, 50.0) == 5.5
    # p95 on 10 samples: rank = 0.95 * 9 = 8.55 → between 9 and 10
    assert lat.percentile_ms(xs, 95.0) == pytest.approx(9.55)
    with pytest.raises(ValueError, match=r"\[0, 100\]"):
        lat.percentile_ms(xs, -1.0)


def test_measure_forward_excludes_setup_and_no_grad():
    device = torch.device("cpu")
    model = _TinyEnc().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    x = torch.randn(N_TILES, 3, TILE, TILE)
    calls = {"n": 0}

    def fwd() -> torch.Tensor:
        calls["n"] += 1
        out = model(x)
        assert not out.requires_grad
        return out

    # Construction already done; only warm-up + timed invoke fwd.
    stats = lat.measure_forward(fwd, device=device, warmup=2, timed=5)
    assert calls["n"] == 7
    assert stats["min_ms"] <= stats["mean_ms"] <= stats["max_ms"]
    assert stats["std_ms"] >= 0.0


def test_sync_device_cuda_path_without_requiring_gpu(monkeypatch):
    """CUDA synchronize is invoked for cuda devices; CI never needs a real GPU."""
    called = {"n": 0}

    def fake_synchronize(device=None):
        called["n"] += 1

    monkeypatch.setattr(torch.cuda, "synchronize", fake_synchronize)
    lat.sync_device(torch.device("cpu"))
    assert called["n"] == 0

    class _CudaDev:
        type = "cuda"

    lat.sync_device(_CudaDev())  # type: ignore[arg-type]
    assert called["n"] == 1


def test_resolve_output_collision_safe(tmp_path: Path):
    day = "20261122"
    p1 = lat.resolve_output_path(tmp_path, "host-a", day)
    assert p1.name == "latency_host-a_20261122.json"
    p1.write_text("{}", encoding="utf-8")
    p2 = lat.resolve_output_path(tmp_path, "host-a", day)
    assert p2.name == "latency_host-a_20261122_1.json"
    p2.write_text("{}", encoding="utf-8")
    p3 = lat.resolve_output_path(tmp_path, "host-a", day, overwrite=True)
    assert p3 == p1


def test_validate_latency_report_schema():
    report = lat.build_report(
        [{
            "name": "mnv3l_encoder",
            "kind": "encoder",
            "architecture": "MobileNetV3-Large",
            "device": "cpu",
            "dtype": "float32",
            "batch_size": 1,
            "tiles": N_TILES,
            "input_shape": [N_TILES, 3, TILE, TILE],
            "warmup_iterations": 2,
            "timed_iterations": 3,
            "mean_ms": 1.0,
            "std_ms": 0.0,
            "min_ms": 1.0,
            "max_ms": 1.0,
            "median_ms": 1.0,
            "p95_ms": 1.0,
            "throughput_fps": 1000.0,
            "provenance": {"production": False, "smoke_test": True},
        }],
        machine={"label": "t", "hostname": "t", "platform": "x", "python": "3",
                 "torch": "2", "cuda": None},
        seed=0,
    )
    assert report["schema_version"] == 2
    assert report["methodology"]["timing_unit"] == "model_forward_ms"
    lat.validate_latency_report(report)
    bad = dict(report)
    bad["benchmarks"] = []
    with pytest.raises(ValueError, match="non-empty"):
        lat.validate_latency_report(bad)


def test_validate_accepts_legacy_schema_v1_without_percentiles():
    """Ayush workstation JSON (schema v1) remains readable."""
    report = {
        "schema_version": 1,
        "project": "smokesentry",
        "commit": "deadbeef",
        "timestamp_utc": "2026-11-24T00:00:00Z",
        "seed": 0,
        "machine": {"label": "ayush-ws-cuda"},
        "methodology": {"included": "forward", "excluded": "load"},
        "benchmarks": [{
            "name": "mnv3l_encoder",
            "kind": "encoder",
            "architecture": "MobileNetV3-Large",
            "device": "cuda",
            "dtype": "float32",
            "batch_size": 1,
            "tiles": N_TILES,
            "input_shape": [N_TILES, 3, TILE, TILE],
            "warmup_iterations": 50,
            "timed_iterations": 200,
            "mean_ms": 9.63,
            "std_ms": 0.99,
            "min_ms": 8.5,
            "max_ms": 11.6,
            "throughput_fps": 100.0,
            "provenance": {"production": True, "smoke_test": False},
        }],
    }
    lat.validate_latency_report(report)


def test_smoke_output_includes_median_p95(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(lat, "today_yyyymmdd", lambda: "20261124")
    out = lat.main([
        "--encoder", "mnv3l", "--smoke-test", "--device", "cpu",
        "--runs-root", str(tmp_path), "--machine", "pct",
        "--warmup", "1", "--timed", "5",
    ])
    row = json.loads(out.read_text(encoding="utf-8"))["benchmarks"][0]
    assert row["provenance"]["production"] is False
    assert row["median_ms"] >= 0.0 and row["p95_ms"] >= 0.0
    assert row["min_ms"] <= row["median_ms"] <= row["max_ms"]
    assert row["median_model_forward_ms"] == row["median_ms"]
    assert row["p95_model_forward_ms"] == row["p95_ms"]


def test_smoke_encoder_marks_non_production(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(lat, "today_yyyymmdd", lambda: "20261122")
    out = lat.main([
        "--encoder", "mnv3l", "--smoke-test", "--device", "cpu",
        "--runs-root", str(tmp_path), "--machine", "testcpu",
        "--warmup", "1", "--timed", "2",
    ])
    report = json.loads(out.read_text(encoding="utf-8"))
    lat.validate_latency_report(report)
    row = report["benchmarks"][0]
    assert row["name"] == "mnv3l_encoder"
    assert row["provenance"]["production"] is False
    assert row["provenance"]["smoke_test"] is True
    assert row["tiles"] == N_TILES
    assert row["warmup_iterations"] == 1
    assert row["timed_iterations"] == 2


def test_dinov2_production_refuses_offline_stub(monkeypatch):
    """Production dinov2s must not silently accept the offline stub."""
    enc = build_encoder("dinov2s-frozen", pretrained=False)
    assert lat._is_offline_dino(enc)

    def fake_build(name, pretrained=True):
        assert name == "dinov2s-frozen"
        # Pretend hub returned the stub (should still be refused).
        return build_encoder(name, pretrained=False)

    monkeypatch.setattr(lat, "build_encoder", fake_build)
    cfg = lat.load_latency_config()
    with pytest.raises(lat.LatencyError, match="offline stub"):
        lat.build_encoder_for_benchmark(
            "dinov2s", cfg=cfg, smoke_test=False, checkpoint=None,
            device=torch.device("cpu"),
        )


def test_dinov2_smoke_allows_offline_stub():
    cfg = lat.load_latency_config()
    enc, prov = lat.build_encoder_for_benchmark(
        "dinov2s", cfg=cfg, smoke_test=True, checkpoint=None,
        device=torch.device("cpu"),
    )
    assert lat._is_offline_dino(enc)
    assert prov["production"] is False
    assert prov["smoke_test"] is True


def test_pipeline_production_requires_temporal_run():
    cfg = lat.load_latency_config()
    with pytest.raises(lat.LatencyError, match="temporal-run"):
        lat.build_pipeline_for_benchmark(
            cfg=cfg, smoke_test=False, encoder_cli="mnv3l",
            encoder_checkpoint=None, temporal_run=None,
            device=torch.device("cpu"),
        )


def test_pipeline_smoke_writes_schema(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(lat, "today_yyyymmdd", lambda: "20261122")
    out = lat.main([
        "--pipeline", "--smoke-test", "--device", "cpu",
        "--runs-root", str(tmp_path), "--machine", "testpipe",
        "--pipeline-encoder", "mnv3l",
    ])
    report = json.loads(out.read_text(encoding="utf-8"))
    lat.validate_latency_report(report)
    row = report["benchmarks"][0]
    assert row["kind"] == "pipeline"
    assert row["provenance"]["production"] is False
    assert "smoke-test" in (row["provenance"].get("note") or "")
    assert row["temporal_T"] == 1
    # Default smoke temporal yaml is none (T=1); label must match the head that ran.
    assert row["provenance"]["temporal_config"] == "none"
    assert "temporal=none" in row["architecture"]


def test_encoder_only_has_no_temporal_head_label(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(lat, "today_yyyymmdd", lambda: "20261122")
    out = lat.main([
        "--encoder", "mnv3l", "--smoke-test", "--device", "cpu",
        "--runs-root", str(tmp_path), "--machine", "enconly",
        "--warmup", "1", "--timed", "2",
    ])
    row = json.loads(out.read_text(encoding="utf-8"))["benchmarks"][0]
    assert row["kind"] == "encoder"
    assert "temporal=" not in row["architecture"]
    assert "temporal_config" not in row["provenance"]


def test_pipeline_gru_temporal_run_label_is_gru_not_none(tmp_path: Path):
    """A timed GRU head must not be serialized as temporal=none (latency.yaml default)."""
    tcfg = OmegaConf.load(configs_dir() / "temporal" / "base.yaml")
    tcfg = OmegaConf.merge(
        tcfg,
        OmegaConf.load(configs_dir() / "temporal" / "gru.yaml"),
        OmegaConf.create({"D": 960, "encoder_id": "fake", "run_id": "t", "seed": 0}),
    )
    assert str(tcfg.temporal) == "gru"
    run = tmp_path / "temporal-gru-mnv3l-T4-s0-20261123"
    run.mkdir()
    OmegaConf.save(tcfg, run / "config.yaml")
    head = build_head(tcfg, 960)
    torch.save({"state_dict": head.state_dict()}, run / "best.pt")

    cfg = lat.load_latency_config()
    assert str(cfg.temporal_config) == "none"  # yaml default must not leak into output
    pipe, prov = lat.build_pipeline_for_benchmark(
        cfg=cfg, smoke_test=True, encoder_cli="mnv3l",
        encoder_checkpoint=None, temporal_run=run,
        device=torch.device("cpu"),
    )
    assert prov["temporal_config"] == "gru"
    assert prov["temporal_config"] != "none"
    row = lat.run_pipeline_benchmark(
        device=torch.device("cpu"), cfg=cfg, smoke_test=True,
        encoder_cli="mnv3l", encoder_checkpoint=None, temporal_run=run,
    )
    assert row["provenance"]["temporal_config"] == "gru"
    assert "temporal=gru" in row["architecture"]
    assert "temporal=none" not in row["architecture"]
    assert pipe.T == int(tcfg.T)


def test_cuda_device_missing_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(lat.LatencyError, match="CUDA"):
        lat.resolve_device("cuda")


def test_seed_is_deterministic_for_inputs():
    seed_everything(0)
    a = lat.make_tile_batch(1, torch.device("cpu"))
    seed_everything(0)
    b = lat.make_tile_batch(1, torch.device("cpu"))
    assert torch.equal(a, b)
    seed_everything(1)
    c = lat.make_tile_batch(1, torch.device("cpu"))
    assert not torch.equal(a, c)


def test_no_gradient_tracking_on_benchmark_encoder():
    cfg = lat.load_latency_config()
    enc, _ = lat.build_encoder_for_benchmark(
        "mnv3l", cfg=cfg, smoke_test=True, checkpoint=None,
        device=torch.device("cpu"),
    )
    assert isinstance(enc, MobileNetV3Tile)
    assert all(not p.requires_grad for p in enc.parameters())
    x = lat.make_tile_batch(1, torch.device("cpu"))
    with torch.no_grad():
        y = enc(x)
    assert not y.requires_grad


def test_machine_info_records_thread_count():
    info = lat.machine_info("lab", torch.device("cpu"))
    assert info["torch_threads"] == torch.get_num_threads() >= 1
