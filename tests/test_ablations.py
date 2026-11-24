"""N-4 / N-7: seed-matched pairs, the main table and the fire bootstrap (CPU, synthetic runs)."""

import json

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from smokesentry import paths
from smokesentry.data.tiling import N_TILES
from smokesentry.eval import ablations as ab
from smokesentry.eval.run_eval import compute_metrics

ENC = "dinov2s-frozen-v1"
N_FIRES, N_PRE, N_POST = 10, 20, 15


def _preds(run_id: str, seed: int, signal: float, constant: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(N_FIRES):
        for off in range(-60 * N_PRE, 60 * N_POST, 60):
            p = 0.484 if constant else 0.3 + signal * (off >= 0) + rng.normal(0, 0.1)
            rows.append({"fire_id": f"fire{f}", "offset_s": off, "label": int(off >= 0),
                         "p_smoke": np.float32(np.clip(p, 0, 1)),
                         "p_tiles": np.zeros(N_TILES, np.float32), "run_id": run_id, "seed": seed})
    return pd.DataFrame(rows).astype({"p_smoke": np.float32})


def _make(root, name: str, seed: int, signal: float = 0.3, constant: bool = False):
    run = root / name
    run.mkdir(parents=True)
    for split in ("val", "test"):
        preds = _preds(name, seed + (7 if split == "test" else 0), signal, constant)
        preds.to_parquet(paths.preds_path(run, split), index=False)
        m = compute_metrics(preds, split=split, threshold=0.5, theta=0.5, k=1)
        paths.metrics_path(run, split).write_text(json.dumps(m), encoding="utf-8")
    return run


@pytest.fixture()
def runs_root(tmp_path):
    _make(tmp_path, "encoder-dinov2s-frozen-s0-20261117", 99, signal=0.2)
    for s in range(3):
        _make(tmp_path, f"temporal-gru-{ENC}-T8-s{s}-20261123", s)
        _make(tmp_path, f"temporal-gru-{ENC}-T8-max-s{s}-20261123", s, signal=0.32)
        _make(tmp_path, f"temporal-gru-{ENC}-T8-mean-s{s}-20261123", s, constant=(s != 1))
    return tmp_path


def test_label_of():
    assert ab.label_of(f"temporal-gru-{ENC}-T8-max-s0-20261123", ENC) == "gru-T8-max"
    assert ab.label_of("encoder-dinov2s-frozen-s0-20261117", ENC) == "encoder-dinov2s-frozen"


def test_pairs_count_collapse_and_use_matching_seeds(runs_root):
    t = ab.load_table(runs_root, ENC, 0.70)
    assert t.collapsed.sum() == 2 and set(t[t.collapsed].label) == {"gru-T8-mean"}
    pairs = [OmegaConf.create({"name": "mean", "reference": "gru-T8", "variant": "gru-T8-mean"}),
             OmegaConf.create({"name": "max", "reference": "gru-T8", "variant": "gru-T8-max"})]
    per, summ = ab.pair_tables(t, pairs)
    assert list(per["seed"]) == [0, 1, 2, 0, 1, 2]
    mean, mx = summ.iloc[0], summ.iloc[1]
    assert (mean.seeds, mean.var_collapsed, mean.both_healthy) == (3, 2, 1)
    assert (mx.var_collapsed, mx.both_healthy) == (0, 3)
    assert mx.d_val_ap_both_healthy > -0.05          # max is not worse than the reference here
    assert mean.d_val_ap_all_seeds < mx.d_val_ap_all_seeds


def test_main_table_and_grid_use_healthy_seeds_only(runs_root):
    cfg = OmegaConf.load(paths.configs_dir() / "eval_n4.yaml")
    t = ab.load_table(runs_root, ENC, 0.70)
    main = ab.main_table(t, cfg)
    assert list(main["model"])[0] == "encoder-dinov2s-frozen"
    assert set(main["model"]) == {"encoder-dinov2s-frozen", "gru-T8-max", "gru-T8"}
    grid = ab.e2_grid(t[t.run_id.str.contains(ENC)]).set_index("config")
    assert grid.loc["gru-T8-mean", "collapsed"] == 2 and grid.loc["gru-T8", "collapsed"] == 0


def test_bootstrap_ci_brackets_the_gain_and_excludes_collapsed(runs_root):
    cfg = OmegaConf.load(paths.configs_dir() / "eval_n4.yaml")
    cfg.bootstrap.n = 200
    cfg.vs_single_frame = ["gru-T8-max", "gru-T8-mean"]
    t = ab.load_table(runs_root, ENC, 0.70)
    out = ab.bootstrap_vs_single(runs_root, t, cfg, "test")
    assert list(out["config"]) == ["gru-T8-max", "gru-T8-mean"]
    assert list(out["healthy_seeds"]) == [3, 1]           # collapsed seeds are left out
    row = out.iloc[0]
    assert row.ci_low <= row.d_ap <= row.ci_high and row.d_ap > 0


def test_run_writes_all_tables(runs_root, tmp_path, monkeypatch):
    real = OmegaConf.load(paths.configs_dir() / "eval_n4.yaml")
    real.bootstrap.n = 50
    real.vs_single_frame = ["gru-T8-max"]
    real.main_configs = ["gru-T8-max", "gru-T8"]
    monkeypatch.setattr(ab.OmegaConf, "load", lambda _p: real)
    files = ab.run(runs_root, tmp_path / "out")
    assert {f.name for f in files} == {"n4_pairs.md", "n7_main_table.md", "n7_e2_grid.md",
                                       "n7_bootstrap.md"}
    assert (tmp_path / "out" / "n4_pairs_per_seed.csv").is_file()
    assert "N-4 pairs" in (tmp_path / "out" / "n4_pairs.md").read_text(encoding="utf-8")
