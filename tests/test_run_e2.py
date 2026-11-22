"""scripts/run_e2.py: job lists, command generation, skip/resume, failure isolation, manifest."""

import importlib.util
import json
import re
import sys

import pandas as pd
import pytest
from omegaconf import OmegaConf

from smokesentry import paths
from smokesentry.paths import REPO_ROOT
from smokesentry.temporal.train import load_config, make_run_id

DATE = "20261121"


@pytest.fixture(scope="module")
def run_e2():
    spec = importlib.util.spec_from_file_location("run_e2", REPO_ROOT / "scripts" / "run_e2.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_e2"] = module  # dataclasses look the defining module up here
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sweep():
    return OmegaConf.load(paths.configs_dir() / "sweep.yaml")


@pytest.fixture
def baseline(fake_root, fake_module):
    return fake_root / "runs" / fake_module.FAKE_BASELINE_RUN_ID


def cli(fake_root, runs, *extra, encoder="fake-mnv3l", experiment="e2"):
    return ["--encoder-id", encoder, "--experiment", experiment, "--data-root", str(fake_root),
            "--runs-root", str(runs), "--date", DATE, *extra]


# --- job lists (no data needed) --------------------------------------------------------------
def test_e2_grid_is_none_plus_three_kinds_by_three_windows(run_e2, sweep):
    jobs = run_e2.e2_jobs(sweep, [0, 1, 2])
    per_seed = [j for j in jobs if j.seed == 0]
    assert len(per_seed) == 10 and len(jobs) == 30
    assert per_seed[0] == run_e2.Job("e2", "none", 1, 0)
    assert {(j.kind, j.T) for j in per_seed} == {("none", 1)} | {
        (k, T) for k in ("lstm", "gru", "cfc") for T in (2, 4, 8)}
    # seed 0 covers every configuration before seed 1 starts
    assert [j.seed for j in jobs] == [0] * 10 + [1] * 10 + [2] * 10


def test_e2_filters(run_e2, sweep):
    jobs = run_e2.e2_jobs(sweep, [0], kinds=["cfc"], windows=[4])
    assert [(j.kind, j.T) for j in jobs] == [("none", 1), ("cfc", 4)]


def test_e3_and_e4_jobs(run_e2, sweep):
    e3 = run_e2.e3_jobs(sweep, 4, [0])
    assert [(j.experiment, j.kind, j.tag) for j in e3] == [
        ("e2", "cfc", None), ("e3", "cfc", "nots"), ("e2", "lstm", None), ("e3", "lstm", "nodt")]
    assert e3[1].overrides == ("cfc_timespans=false",) and e3[3].overrides == (
        "use_dt_feature=false",)
    e4 = run_e2.e4_jobs(sweep, "gru", 2, [0])
    assert [(j.experiment, j.tag, j.overrides) for j in e4] == [
        ("e2", None, ()), ("e4", "mean", ("aggregator=mean",)), ("e4", "max", ("aggregator=max",))]
    assert e3[1].config == "e3 cfc T4 nots" and e4[0].config == "e2 gru T2"


def test_overrides_and_run_ids_match_the_trainer(run_e2, sweep):
    job = run_e2.Job("e3", "cfc", 4, 2, "nots", ("cfc_timespans=false",))
    ov = run_e2.job_overrides(job, "mnv3l-v2", sweep)
    assert ov == ["encoder_id=mnv3l-v2", "temporal=cfc", "T=4", "seed=2", "temporal_input=both",
                  "run_tag=nots", "cfc_timespans=false"]
    cfg = load_config(ov)
    assert make_run_id(cfg, DATE) == "temporal-cfc-mnv3l-v2-T4-nots-s2-20261121"
    assert run_e2.run_prefix(cfg) == "temporal-cfc-mnv3l-v2-T4-nots-s2-"
    one = run_e2.job_overrides(run_e2.Job("e2", "none", 1, 0), "mnv3l-v2", sweep)
    assert not any(o.startswith("temporal_input") for o in one)  # T = 1 keeps the default


def test_best_e2_picks_highest_mean_val_ap_for_the_encoder(run_e2):
    def row(run_id, config, ap):
        return {"run_id": run_id, "config": config, "seed": 0, "val_ap": ap,
                "val_roc_auc": "", "status": "ok"}

    rows = [row("temporal-cfc-enc-T4-s0-d", "e2 cfc T4", "0.60"),
            row("temporal-cfc-enc-T4-s1-d", "e2 cfc T4", "0.70"),     # mean 0.65
            row("temporal-gru-enc-T2-s0-d", "e2 gru T2", "0.66"),     # best single run, mean 0.66
            row("temporal-none-enc-T1-s0-d", "e2 none T1", "0.99"),   # "none" is not a candidate
            row("temporal-lstm-other-T2-s0-d", "e2 lstm T2", "0.99"),  # a different encoder
            row("temporal-lstm-enc-T8-s0-d", "e3 lstm T8 nodt", "0.99"),  # not an e2 row
            row("temporal-lstm-enc-T8-s0-x", "e2 lstm T8", "")]       # no AP yet
    assert run_e2.best_e2(rows, "enc") == ("gru", 2)
    with pytest.raises(SystemExit, match="run --experiment e2 first"):
        run_e2.best_e2([], "enc")


def test_manifest_upsert_replaces_by_run_id(run_e2, tmp_path):
    path = tmp_path / "runs" / "sweep_manifest.csv"
    base = {"run_id": "r1", "config": "e2 gru T2", "seed": 0, "val_ap": "0.5",
            "val_roc_auc": "0.6", "status": "ok"}
    run_e2.upsert_manifest(path, base)
    run_e2.upsert_manifest(path, {**base, "run_id": "r2"})
    run_e2.upsert_manifest(path, {**base, "status": "failed: boom, with a comma"})
    df = pd.read_csv(path, dtype=str)
    assert list(df.columns) == ["run_id", "config", "seed", "val_ap", "val_roc_auc", "status"]
    assert df["run_id"].tolist() == ["r2", "r1"] and df.loc[1, "status"].startswith("failed: boom")


# --- dry run on the fake data (both encoder sizes) -------------------------------------------
@pytest.mark.parametrize("encoder", ["fake-mnv3l", "fake-dinov2s"])
def test_dry_run_lists_the_whole_e2_plan_without_running(run_e2, fake_root, tmp_path, capsys,
                                                         encoder):
    runs = tmp_path / "runs"
    run_e2.main(cli(fake_root, runs, "--seeds", "0", "1", "--dry-run", encoder=encoder))
    out = capsys.readouterr().out
    assert "20 jobs, 20 to run, 0 finished" in out
    assert out.count("python -m smokesentry.temporal.train") == 20
    assert out.count("python -m smokesentry.temporal.predict") == 20
    assert out.count("python -m smokesentry.eval.run_eval") == 20
    # predict + eval of every job, and only ever val
    assert re.findall(r"--split (\S+)", out) == ["val"] * 40
    assert out.count("--tune-on-val") == 20
    assert f"temporal-cfc-{encoder}-T8-s1-{DATE}" in out
    assert out.count("temporal_input=both") == 18 and "temporal_input=both" not in out.split(
        "\n# ")[1]                                          # the T = 1 job has no temporal_input
    assert not runs.exists()                               # nothing was written


def test_e3_dry_run_needs_a_best_config_and_accepts_one(run_e2, fake_root, tmp_path, capsys):
    runs = tmp_path / "runs"
    with pytest.raises(SystemExit, match="run --experiment e2 first"):
        run_e2.main(cli(fake_root, runs, "--dry-run", experiment="e3"))
    with pytest.raises(SystemExit, match="together"):
        run_e2.main(cli(fake_root, runs, "--best-kind", "cfc", "--dry-run", experiment="e3"))
    run_e2.main(cli(fake_root, runs, "--best-kind", "cfc", "--best-t", "4", "--seeds", "0",
                    "--dry-run", experiment="e3"))
    out = capsys.readouterr().out
    assert "4 jobs" in out and "cfc_timespans=false" in out and "use_dt_feature=false" in out
    assert f"temporal-cfc-fake-mnv3l-T4-nots-s0-{DATE}" in out


# --- real runs on the fake data (CPU, smoke-sized) -------------------------------------------
def test_e2_e3_e4_run_skip_and_manifest_on_fake_data(run_e2, fake_root, baseline, tmp_path,
                                                     capsys):
    runs = tmp_path / "runs"
    common = ["--smoke-test", "--baseline-run", str(baseline)]
    e2 = cli(fake_root, runs, *common, "--seeds", "0", "1", "--kinds", "cfc", "--windows", "2")
    run_e2.main(e2)
    manifest = pd.read_csv(runs / "sweep_manifest.csv", dtype=str, keep_default_na=False)
    assert len(manifest) == 4 and set(manifest["status"]) == {"ok"}   # (none + cfc T2) x 2 seeds
    assert set(manifest["config"]) == {"e2 none T1", "e2 cfc T2"} and set(manifest["seed"]) == {
        "0", "1"}
    assert all(0.0 <= float(v) <= 1.0 for v in manifest["val_ap"])
    assert all(0.0 <= float(v) <= 1.0 for v in manifest["val_roc_auc"])
    for run_id in manifest["run_id"]:                      # the whole chain ran, on val only
        run = runs / run_id
        assert (run / "best.pt").is_file() and (run / "preds_val.parquet").is_file()
        metrics = json.loads((run / "metrics_val.json").read_text(encoding="utf-8"))
        assert metrics["split"] == "val" and metrics["tuned_on"] == "val"
        assert metrics["baseline_run"] == str(baseline)
        assert not list(run.glob("*test*"))                # nothing was written for test

    # run it again: everything is skipped, nothing duplicated, the files are untouched
    stamp = {p: p.stat().st_mtime_ns for p in runs.glob("*/metrics_val.json")}
    capsys.readouterr()
    run_e2.main(e2)
    assert "0 to run, 4 finished" in capsys.readouterr().out
    again = pd.read_csv(runs / "sweep_manifest.csv", dtype=str, keep_default_na=False)
    assert len(again) == 4 and set(again["status"]) == {"skipped"}
    assert {p: p.stat().st_mtime_ns for p in runs.glob("*/metrics_val.json")} == stamp
    # a different baseline means the val scoring is stale, so the job is not "finished"
    plan = run_e2.plan_job(run_e2.Job("e2", "none", 1, 0), run_e2.argparse.Namespace(
        encoder_id="fake-mnv3l", runs_root=runs, data_root=fake_root, baseline_run=None,
        smoke_test=True, date=DATE), OmegaConf.load(paths.configs_dir() / "sweep.yaml"))
    assert not plan["finished"] and plan["run"] is not None

    # e4 takes the best e2 config from the manifest (cfc T2: "none" is never a candidate)
    capsys.readouterr()
    run_e2.main(cli(fake_root, runs, *common, "--seeds", "0", experiment="e4"))
    out = capsys.readouterr().out
    assert "best e2 configuration for fake-mnv3l (mean val AP over seeds): cfc T=2" in out
    m4 = pd.read_csv(runs / "sweep_manifest.csv", dtype=str, keep_default_na=False)
    e4 = m4[m4["config"].str.startswith("e4")]
    assert sorted(e4["config"]) == ["e4 cfc T2 max", "e4 cfc T2 mean"] and set(e4["status"]) == {
        "ok"}
    assert all("-mean-s0-" in r or "-max-s0-" in r for r in e4["run_id"])
    saved = OmegaConf.load(runs / e4["run_id"].iloc[0] / "config.yaml")
    assert saved.aggregator in ("mean", "max") and saved.temporal_input == "both"

    # e3: the cfc reference is the finished e2 run (skipped); lstm needs its own reference
    run_e2.main(cli(fake_root, runs, *common, "--seeds", "0", "--best-kind", "cfc", "--best-t",
                    "2", experiment="e3"))
    m3 = pd.read_csv(runs / "sweep_manifest.csv", dtype=str, keep_default_na=False)
    assert {"e3 cfc T2 nots", "e3 lstm T2 nodt", "e2 lstm T2"} <= set(m3["config"])
    nots = m3[m3["config"] == "e3 cfc T2 nots"]["run_id"].iloc[0]
    assert OmegaConf.load(runs / nots / "config.yaml").cfc_timespans is False
    cfc_runs = sorted(r.name for r in runs.glob("temporal-cfc-fake-mnv3l-T2*-s0-*"))
    # the e2 reference once (not retrained for e3 or e4), plus the e4 and e3 variants
    # (the date in a real run's name is today's UTC date from temporal.train, not --date)
    expect = [re.compile(rf"temporal-cfc-fake-mnv3l-T2-{tag}s0-\d{{8}}")
              for tag in ("max-", "mean-", "nots-", "")]
    assert len(cfc_runs) == 4 and all(p.fullmatch(n) for p, n in zip(expect, cfc_runs, strict=True))


def test_other_encoder_size_runs_too(run_e2, fake_root, tmp_path):
    runs = tmp_path / "runs"
    run_e2.main(cli(fake_root, runs, "--smoke-test", "--seeds", "0", "--kinds", "gru",
                    "--windows", "2", encoder="fake-dinov2s"))
    manifest = pd.read_csv(runs / "sweep_manifest.csv", dtype=str, keep_default_na=False)
    assert len(manifest) == 2 and set(manifest["status"]) == {"ok"}
    assert all("fake-dinov2s" in r for r in manifest["run_id"])


def test_a_failing_job_is_recorded_and_the_sweep_carries_on(run_e2, fake_root, tmp_path,
                                                            monkeypatch, capsys):
    runs = tmp_path / "runs"
    real = run_e2.run_step

    def flaky(step, quiet=False):
        if step.module.endswith("train") and "temporal=none" in step.argv:
            raise RuntimeError("element 0 of tensors does not require grad\nsecond line")
        real(step, quiet)

    monkeypatch.setattr(run_e2, "run_step", flaky)
    with pytest.raises(SystemExit) as exc:                 # exit code 1 so a queue notices
        run_e2.main(cli(fake_root, runs, "--smoke-test", "--seeds", "0", "--kinds", "gru",
                        "--windows", "2"))
    assert exc.value.code == 1
    manifest = pd.read_csv(runs / "sweep_manifest.csv", dtype=str, keep_default_na=False)
    by_config = manifest.set_index("config")
    assert by_config.loc["e2 none T1", "status"].startswith("failed: RuntimeError: element 0")
    assert "\n" not in by_config.loc["e2 none T1", "status"]
    assert by_config.loc["e2 none T1", "val_ap"] == ""
    assert by_config.loc["e2 gru T2", "status"] == "ok"    # the next job still ran
    out = capsys.readouterr().out
    assert "done: 1 ok or skipped, 1 failed" in out
