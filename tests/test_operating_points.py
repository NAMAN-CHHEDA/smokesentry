"""N-3: val-only operating points for several false-alarm budgets (CPU, synthetic C5)."""

import numpy as np
import pandas as pd
import pytest

from smokesentry import paths
from smokesentry.data.tiling import N_TILES
from smokesentry.eval import operating_points as op

N_FIRES, N_PRE, N_POST = 8, 30, 12


def _preds(run_id: str, seed: int, shift: float = 0.0) -> pd.DataFrame:
    """Noisy scores: pre-ignition around 0.25, post-ignition ramps up; ``shift`` moves them."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(N_FIRES):
        for off in range(-60 * N_PRE, 60 * N_POST, 60):
            base = 0.25 if off < 0 else 0.35 + 0.05 * (off // 60)
            p = float(np.clip(base + shift + rng.normal(0, 0.12), 0, 1))
            rows.append({"fire_id": f"fire{f}", "offset_s": off, "label": int(off >= 0),
                         "p_smoke": np.float32(p), "p_tiles": np.zeros(N_TILES, np.float32),
                         "run_id": run_id, "seed": seed})
    return pd.DataFrame(rows).astype({"p_smoke": np.float32})


def _make_run(root, name: str, seed: int, test_shift: float = 0.0):
    run = root / name
    run.mkdir(parents=True)
    _preds(name, seed).to_parquet(paths.preds_path(run, "val"), index=False)
    _preds(name, seed + 100, test_shift).to_parquet(paths.preds_path(run, "test"), index=False)
    return run


@pytest.fixture()
def runs(tmp_path):
    return [_make_run(tmp_path, f"temporal-gru-x-T8-s{s}-20261123", s) for s in range(2)]


def test_points_respect_budgets_and_get_cheaper_with_budget(runs):
    cfg, n3 = op.load_configs()
    budgets = [("fa<=1", 1.0), ("fa<=3", 3.0)]
    pts = op.points_for_run(runs[0], cfg, n3, budgets)
    assert list(pts["budget"]) == ["fa<=1", "fa<=3"]
    tight, loose = pts.iloc[0], pts.iloc[1]
    for r in (tight, loose):
        assert (not r["within_cap"]) or r["fa_per_camera_hour"] <= r["fa_cap"] + 1e-12
    assert loose["pttd_min"] <= tight["pttd_min"] + 1e-12   # a looser budget never detects later
    assert tight["k"] in list(n3.k) and 0 < tight["theta"] <= 1


def test_chosen_point_ignores_test_and_scores_it_when_asked(tmp_path):
    cfg, n3 = op.load_configs()
    a = _make_run(tmp_path / "a", "temporal-gru-x-T8-s0-20261123", 0, test_shift=0.0)
    b = _make_run(tmp_path / "b", "temporal-gru-x-T8-s0-20261123", 0, test_shift=0.4)
    budgets = [("fa<=2", 2.0)]
    pa = op.points_for_run(a, cfg, n3, budgets, score_test=True)
    pb = op.points_for_run(b, cfg, n3, budgets, score_test=True)
    assert (pa["theta"].iloc[0], pa["k"].iloc[0]) == (pb["theta"].iloc[0], pb["k"].iloc[0])
    assert "test_fa_per_camera_hour" in pa.columns
    assert pa["test_fa_per_camera_hour"].iloc[0] != pb["test_fa_per_camera_hour"].iloc[0]
    assert "test_pttd_min" not in op.points_for_run(a, cfg, n3, budgets).columns


def test_run_n3_writes_csvs_with_baseline_cap_and_seed_summary(runs, tmp_path):
    baseline = _make_run(tmp_path, "encoder-x-s0-20261117", 5)
    pts, summ = op.run_n3(runs, baseline, tmp_path / "n3")
    points, summary = pd.read_csv(pts), pd.read_csv(summ)
    assert set(points["budget"]) == {"fa<=1", "fa<=2", "fa<=3", "baseline-cap"}
    assert len(points) == 2 * 4
    assert (points["group"] == "temporal-gru-x-T8").all()
    assert set(summary["subset"]) == {"all", "healthy"}
    assert (summary.loc[summary["subset"] == "all", "n_runs"] == 2).all()
    assert len(summary) == 8 and "pttd_min_std" in summary.columns


def test_constant_score_run_is_flagged_and_alarms_on_every_frame(tmp_path):
    """The always-alarm degenerate case: one event per fire, pTTD 0, but flagged collapsed."""
    cfg, n3 = op.load_configs()
    run = tmp_path / "temporal-cfc-x-T4-s0-20261123"
    run.mkdir()
    for split in ("val", "test"):
        df = _preds(run.name, 0)
        df["p_smoke"] = np.float32(0.484)
        df.to_parquet(paths.preds_path(run, split), index=False)
    pt = op.points_for_run(run, cfg, n3, [("fa<=3", 3.0)]).iloc[0]
    assert pt["collapsed"] and pt["pttd_min"] == 0.0 and pt["pre_alarm_frac"] == 1.0
    assert pt["fa_per_camera_hour"] == N_FIRES / (N_FIRES * N_PRE / 60)   # one event per fire
    assert pt["within_cap"]                                                # the metric cannot tell
    healthy = op.points_for_run(_make_run(tmp_path, "temporal-gru-x-T8-s0-20261123", 0), cfg, n3,
                                [("fa<=3", 3.0)]).iloc[0]
    assert not healthy["collapsed"] and healthy["pre_alarm_frac"] < 1.0
