"""scripts/run_e1.py: E1 matrix, command generation, skip/resume, dry-run safety."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from smokesentry import paths
from smokesentry.paths import REPO_ROOT

DATE = "20261122"
E1_CACHE_IDS = ("mnv3l-e1", "dinov2s-frozen-e1", "dinov2s-ft4-e1")
FORBIDDEN_SHARED_IDS = ("mnv3l-v2", "dinov2s-frozen-v1")


@pytest.fixture(scope="module")
def run_e1():
    spec = importlib.util.spec_from_file_location("run_e1", REPO_ROOT / "scripts" / "run_e1.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_e1"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def e1_cfg(run_e1):
    return run_e1.load_e1()


def cli(fake_root, runs, *extra):
    return ["--data-root", str(fake_root), "--runs-root", str(runs), "--date", DATE, *extra]


def test_e1_matrix_is_three_encoders_by_three_seeds(run_e1, e1_cfg):
    jobs = run_e1.e1_jobs(e1_cfg)
    assert len(jobs) == 9
    labels = [j.label for j in jobs]
    assert labels == (
        ["mnv3l-e1"] * 3 + ["dinov2s-frozen-e1"] * 3 + ["dinov2s-ft4-e1"] * 3)
    assert [j.seed for j in jobs] == [0, 1, 2] * 3
    assert [j.encoder.config for j in jobs[0::3]] == ["mnv3l", "dinov2s_frozen", "dinov2s_ft"]
    assert [j.encoder.encoder_id for j in jobs[0::3]] == list(E1_CACHE_IDS)
    assert len(set(E1_CACHE_IDS)) == 3


def test_e1_order_is_deterministic(run_e1, e1_cfg):
    a = [(j.label, j.seed) for j in run_e1.e1_jobs(e1_cfg)]
    b = [(j.label, j.seed) for j in run_e1.e1_jobs(e1_cfg, [0, 1, 2])]
    assert a == b
    assert a[0] == ("mnv3l-e1", 0) and a[-1] == ("dinov2s-ft4-e1", 2)


def test_e1_uses_isolated_cache_ids_not_shared_ayush_caches(run_e1, e1_cfg):
    """E1 must not extract into Ayush's shared A-5 / sweep caches (e.g. mnv3l-v2)."""
    ids = [enc.encoder_id for enc in run_e1.e1_encoders(e1_cfg)]
    assert ids == list(E1_CACHE_IDS)
    for forbidden in FORBIDDEN_SHARED_IDS:
        assert forbidden not in ids
    # Labels match cache ids so dry-run output is unambiguous.
    assert [enc.label for enc in run_e1.e1_encoders(e1_cfg)] == list(E1_CACHE_IDS)


def test_run_ids_follow_encoder_name_seed_date(run_e1, e1_cfg):
    job = run_e1.Job(run_e1.e1_encoders(e1_cfg)[0], 1)
    cfg = run_e1.job_config(job, e1_cfg, smoke=False)
    assert run_e1.make_run_id(cfg, DATE) == f"encoder-{cfg.name}-s1-{DATE}"
    assert run_e1.run_prefix(cfg) == f"encoder-{cfg.name}-s1-"
    assert re.fullmatch(r"encoder-[a-z0-9-]+-s\d+-\d{8}", run_e1.make_run_id(cfg, DATE))


def test_seeds_change_run_ids_and_overrides(run_e1, e1_cfg):
    enc = run_e1.e1_encoders(e1_cfg)[1]
    ids = {run_e1.make_run_id(run_e1.job_config(run_e1.Job(enc, s), e1_cfg, False), DATE)
           for s in (0, 1, 2)}
    assert len(ids) == 3
    ov0 = run_e1.train_overrides(run_e1.Job(enc, 0), e1_cfg)
    ov2 = run_e1.train_overrides(run_e1.Job(enc, 2), e1_cfg)
    assert "seed=0" in ov0 and "seed=2" in ov2 and "supervision=mil" in ov0


def test_commands_use_real_modules_and_val_only(run_e1, e1_cfg, tmp_path):
    job = run_e1.Job(run_e1.e1_encoders(e1_cfg)[0], 0)
    cfg = run_e1.job_config(job, e1_cfg, smoke=False)
    run = tmp_path / "runs" / run_e1.make_run_id(cfg, DATE)
    steps = run_e1.job_steps(job, e1_cfg, run, tmp_path / "data", tmp_path / "runs", False)
    assert [s.module for s in steps] == [
        "smokesentry.encoder.train",
        "smokesentry.encoder.extract_features",
        "smokesentry.eval.run_eval",
    ]
    train, extract, evaluate = (s.line() for s in steps)
    assert "--config mnv3l" in train and "seed=0" in train and "supervision=mil" in train
    assert "--smoke-test" not in train and "pretrained=false" not in train
    # Match Step.line(): list2cmdline quotes paths that contain spaces (Windows CI).
    assert "--run " + subprocess.list2cmdline([str(run)]) in extract
    assert "--encoder-id mnv3l-e1" in extract
    assert "mnv3l-v2" not in extract
    assert "--baseline-splits val" in extract
    assert "--split val" in evaluate and "--tune-on-val" in evaluate
    assert "--split test" not in evaluate and "tune-on-test" not in evaluate


def test_command_line_quotes_paths_with_spaces(run_e1, e1_cfg, tmp_path):
    """Regression: repo paths like '.../NAMAN CHHEDA/...' must round-trip via list2cmdline."""
    spaced = tmp_path / "NAMAN CHHEDA" / "SmokeSentry"
    job = run_e1.Job(run_e1.e1_encoders(e1_cfg)[0], 0)
    cfg = run_e1.job_config(job, e1_cfg, smoke=False)
    run = spaced / "runs" / run_e1.make_run_id(cfg, DATE)
    data = spaced / "data"
    steps = run_e1.job_steps(job, e1_cfg, run, data, spaced / "runs", False)
    extract = steps[1].line()
    expected_run = "--run " + subprocess.list2cmdline([str(run)])
    expected_data = "--data-root " + subprocess.list2cmdline([str(data)])
    assert expected_run in extract
    assert expected_data in extract
    assert "--encoder-id mnv3l-e1" in extract
    assert steps[1].line() == (
        "python -m smokesentry.encoder.extract_features "
        + subprocess.list2cmdline(list(steps[1].argv))
    )


def test_smoke_adds_pretrained_false(run_e1, e1_cfg, tmp_path):
    job = run_e1.Job(run_e1.e1_encoders(e1_cfg)[2], 1)
    cfg = run_e1.job_config(job, e1_cfg, smoke=True)
    run = tmp_path / run_e1.make_run_id(cfg, DATE)
    steps = run_e1.job_steps(job, e1_cfg, run, None, None, True)
    assert "--smoke-test" in steps[0].argv and "pretrained=false" in steps[0].argv
    assert steps[0].argv[steps[0].argv.index("--config") + 1] == "dinov2s_ft"


def test_dry_run_lists_nine_jobs_without_writing(run_e1, fake_root, tmp_path, capsys):
    runs = tmp_path / "runs"
    run_e1.main(cli(fake_root, runs, "--dry-run"))
    out = capsys.readouterr().out
    assert "e1: 9 jobs, 9 to run, 0 finished" in out
    assert out.count("python -m smokesentry.encoder.train") == 9
    assert out.count("python -m smokesentry.encoder.extract_features") == 9
    assert out.count("python -m smokesentry.eval.run_eval") == 9
    assert out.count("--tune-on-val") == 9
    assert re.findall(r"--split (\S+)", out) == ["val"] * 9
    assert "encoder-mnv3l-s0-" + DATE in out
    assert "encoder-dinov2s-frozen-s1-" + DATE in out
    assert "encoder-dinov2s-ft4-s2-" + DATE in out
    for eid in E1_CACHE_IDS:
        assert f"encoder_id={eid}" in out
        assert f"--encoder-id {eid}" in out
    for forbidden in FORBIDDEN_SHARED_IDS:
        assert forbidden not in out
    assert not runs.exists()


def test_dry_run_does_not_call_train(run_e1, fake_root, tmp_path, monkeypatch):
    called = []

    def boom(*_a, **_k):
        called.append(True)
        raise AssertionError("train must not run under --dry-run")

    monkeypatch.setattr("smokesentry.encoder.train.main", boom)
    run_e1.main(cli(fake_root, tmp_path / "runs", "--dry-run", "--seeds", "0"))
    assert called == []


def _write_finished(run_e1, e1_cfg, runs_root: Path, data_root: Path, job, date: str,
                    smoke: bool = False, with_cache: bool = True, with_metrics: bool = True,
                    tune: bool = True) -> Path:
    """Minimal artifacts that is_finished accepts (or partially, for negative tests)."""
    cfg = run_e1.job_config(job, e1_cfg, smoke)
    run = runs_root / run_e1.make_run_id(cfg, date)
    run.mkdir(parents=True, exist_ok=True)
    saved = OmegaConf.to_container(cfg, resolve=True)
    saved.update(run_e1.train_identity(cfg))
    saved["smoke_test"] = smoke
    OmegaConf.save(OmegaConf.create(saved), run / "config.yaml")
    (run / "best.pt").write_bytes(b"ckpt")
    if not smoke:
        (run / "DONE").write_text("ok\n", encoding="utf-8")
    if with_cache:
        meta_dir = paths.features_dir(job.encoder.encoder_id, data_root)
        meta_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "encoder_id": job.encoder.encoder_id, "arch": "test", "D": 8,
            "checkpoint": str(run / "best.pt"), "input_size": 224,
            "normalization": "imagenet", "preprocess_version": "test",
            "git_commit": "test", "created_utc": "2026-01-01T00:00:00Z",
        }
        paths.feature_meta_path(job.encoder.encoder_id, data_root).write_text(
            json.dumps(meta), encoding="utf-8")
    if with_metrics:
        paths.preds_path(run, "val").write_text("x", encoding="utf-8")  # existence only
        # is_finished checks metrics JSON eval_args; preds existence is enough for the gate
        metrics = {
            "run_id": run.name, "split": "val",
            "eval_args": {"tune": tune, "threshold": None, "theta": None, "k": None,
                          "baseline_run": None},
        }
        paths.metrics_path(run, "val").write_text(json.dumps(metrics), encoding="utf-8")
    return run


def test_finished_run_is_skipped(run_e1, e1_cfg, tmp_path, capsys):
    data, runs = tmp_path / "data", tmp_path / "runs"
    job = run_e1.Job(run_e1.e1_encoders(e1_cfg)[0], 0)
    _write_finished(run_e1, e1_cfg, runs, data, job, DATE)
    # Unrelated incomplete folder must not count as finished for another seed.
    stray = runs / "encoder-mnv3l-s1-19990101"
    stray.mkdir()
    (stray / "best.pt").write_bytes(b"x")
    run_e1.main(["--data-root", str(data), "--runs-root", str(runs), "--date", DATE,
                 "--seeds", "0", "1", "--dry-run"])
    out = capsys.readouterr().out
    # 3 encoders × seeds {0,1} = 6 jobs; only mnv3l-e1 seed 0 is finished.
    assert "e1: 6 jobs, 5 to run, 1 finished" in out
    assert "mnv3l-e1 seed 0" in out and "finished, skipped" in out
    assert "mnv3l-v2" not in out
    assert out.count("python -m smokesentry.encoder.train") == 5
    assert f"encoder-mnv3l-s1-{DATE}" in out
    assert "--encoder-id mnv3l-e1" in out


def test_incomplete_artifacts_are_not_skipped(run_e1, e1_cfg, tmp_path):
    data, runs = tmp_path / "data", tmp_path / "runs"
    job = run_e1.Job(run_e1.e1_encoders(e1_cfg)[1], 0)
    # Train DONE but no cache / metrics → not finished.
    run = _write_finished(run_e1, e1_cfg, runs, data, job, DATE, with_cache=False,
                          with_metrics=False)
    cfg = run_e1.job_config(job, e1_cfg, False)
    assert run_e1.find_run(runs, cfg, False) == run
    assert not run_e1.is_finished(run, job.encoder.encoder_id, data, False)
    # Cache present but metrics tuned=false → not finished.
    _write_finished(run_e1, e1_cfg, runs, data, job, DATE, with_cache=True, with_metrics=True,
                    tune=False)
    run2 = run_e1.find_run(runs, cfg, False)
    assert not run_e1.is_finished(run2, job.encoder.encoder_id, data, False)


def test_empty_directory_is_not_finished(run_e1, e1_cfg, tmp_path):
    job = run_e1.Job(run_e1.e1_encoders(e1_cfg)[0], 0)
    cfg = run_e1.job_config(job, e1_cfg, False)
    empty = tmp_path / "runs" / run_e1.make_run_id(cfg, DATE)
    empty.mkdir(parents=True)
    assert run_e1.find_run(tmp_path / "runs", cfg, False) is None
    assert not run_e1.is_finished(empty, job.encoder.encoder_id, tmp_path, False)


def test_identity_ignores_unrelated_encoder_folders(run_e1, e1_cfg, tmp_path):
    data, runs = tmp_path / "data", tmp_path / "runs"
    job = run_e1.Job(run_e1.e1_encoders(e1_cfg)[2], 0)  # dinov2s-ft4-e1
    other = run_e1.Job(run_e1.e1_encoders(e1_cfg)[0], 0)  # mnv3l-e1
    _write_finished(run_e1, e1_cfg, runs, data, other, DATE)
    cfg = run_e1.job_config(job, e1_cfg, False)
    assert run_e1.find_run(runs, cfg, False) is None


def test_finished_detection_uses_e1_cache_identity(run_e1, e1_cfg, tmp_path):
    """A finished E1 job is tied to its isolated encoder_id, not a shared cache name."""
    data, runs = tmp_path / "data", tmp_path / "runs"
    job = run_e1.Job(run_e1.e1_encoders(e1_cfg)[0], 0)
    run = _write_finished(run_e1, e1_cfg, runs, data, job, DATE)
    assert job.encoder.encoder_id == "mnv3l-e1"
    assert run_e1.is_finished(run, "mnv3l-e1", data, False)
    # Shared Ayush cache id must not satisfy E1 finished detection for this job.
    assert not run_e1.is_finished(run, "mnv3l-v2", data, False)
    assert paths.feature_meta_path("mnv3l-e1", data).is_file()
    assert not paths.feature_meta_path("mnv3l-v2", data).is_file()
