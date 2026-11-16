"""Tests for the always-positive diagnosis (Part 2) and the training fixes D-G (Part 3).

The toy split is the 3-fire example from test_metrics.py (16 frames, 10 positive):
  positives p = 0.3 0.8 0.9 0.4 | 0.2 0.7 0.7 | 0.2 0.3 0.1
  negatives p = 0.1 0.7 0.2 | 0.6 0.6 | 0.1

ROC-AUC = P(score_pos > score_neg) + 0.5 * P(tie) over 10 x 6 = 60 pairs.
  negatives sorted: 0.1 0.1 0.2 0.6 0.6 0.7
  per positive (wins + 0.5 ties): 0.3->3, 0.8->6, 0.9->6, 0.4->3, 0.2->2.5, 0.7->5.5, 0.7->5.5,
  0.2->2.5, 0.3->3, 0.1->1.0  => 38 / 60
AP = sum over distinct scores (descending) of (recall gain) x precision:
  0.9: TP1 FP0 P=1    R=.1 | 0.8: TP2 FP0 P=1   R=.2 | 0.7: TP4 FP1 P=.8  R=.4
  0.6: TP4 FP3 (dR=0)      | 0.4: TP5 FP3 P=5/8 R=.5 | 0.3: TP7 FP3 P=.7  R=.7
  0.2: TP9 FP4 P=9/13 R=.9 | 0.1: TP10 FP6 P=10/16 R=1
  AP = .1 + .1 + .2*.8 + .1*5/8 + .2*.7 + .2*9/13 + .1*10/16 = 0.625 + 9/65
always-positive F1 = 2 * (10/16) / (1 + 10/16) = 10/13
mean p pre-ignition = 2.3 / 6, post-ignition = 4.6 / 10; median of all 16 = (0.3 + 0.4) / 2
"""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from smokesentry import paths
from smokesentry.contracts import validate_metrics
from smokesentry.encoder.train import mil_pool
from smokesentry.encoder.train import select_score as enc_select
from smokesentry.eval.metrics import always_positive_f1, ranking_metrics, score_summary
from smokesentry.eval.plots import p_vs_minutes
from smokesentry.eval.run_eval import diagnostics_block, run_eval, sweep_thetas
from smokesentry.temporal.models import (
    SmokeSentryHead,
    TileTemporal,
    frame_deltas,
    resolve_temporal_input,
)
from smokesentry.temporal.train import compute_loss, load_config, train
from smokesentry.utils import loss_keep_mask

TOY = {
    "A": ([-180, -120, -60, 0, 60, 120, 180], [0.1, 0.7, 0.2, 0.3, 0.8, 0.9, 0.4]),
    "B": ([-120, -60, 0, 120, 180], [0.6, 0.6, 0.2, 0.7, 0.7]),
    "C": ([-60, 0, 60, 120], [0.1, 0.2, 0.3, 0.1]),
}


def preds_from(fires: dict, run_id: str = "toy-s0") -> pd.DataFrame:
    rows = [{"fire_id": f, "offset_s": o, "label": int(o >= 0), "p_smoke": p,
             "p_tiles": np.full(45, p, np.float32), "run_id": run_id, "seed": 0}
            for f, (offs, ps) in fires.items() for o, p in zip(offs, ps, strict=True)]
    df = pd.DataFrame(rows)
    df["p_smoke"] = df["p_smoke"].astype(np.float32)
    return df


# --- A: new C8 diagnostics, hand-computed ------------------------------------------------------

def test_ranking_metrics_hand_computed():
    df = preds_from(TOY)
    m = ranking_metrics(df["label"], df["p_smoke"])
    assert m["roc_auc"] == pytest.approx(38 / 60)
    assert m["average_precision"] == pytest.approx(0.625 + 9 / 65)
    assert ranking_metrics(np.ones(3), np.array([0.1, 0.2, 0.3])) == {
        "roc_auc": None, "average_precision": None}


def test_always_positive_and_score_summary():
    df = preds_from(TOY)
    assert always_positive_f1(df["label"]) == pytest.approx(10 / 13)
    # the real val split: positive share 0.5035183737294762 -> the CfC runs' exact F1
    y = np.r_[np.ones(2576), np.zeros(5116 - 2576)]
    assert always_positive_f1(y) == pytest.approx(0.6697867914716589)
    s = score_summary(df["p_smoke"], df["offset_s"])
    assert s["p_smoke_mean_pre_ignition"] == pytest.approx(2.3 / 6, abs=1e-6)
    assert s["p_smoke_mean_post_ignition"] == pytest.approx(4.6 / 10, abs=1e-6)
    assert s["p_smoke_median"] == pytest.approx(0.35, abs=1e-6)
    assert (s["p_smoke_min"], s["p_smoke_max"]) == (pytest.approx(0.1), pytest.approx(0.9))


def test_diagnostics_block_fixed_threshold():
    d = diagnostics_block(preds_from(TOY), 0.5)
    # at 0.5: TP 4, FP 3, FN 6 (test_metrics.py) -> P 4/7, R 0.4, F1 8/17
    assert d["f1_at_fixed"] == pytest.approx(8 / 17)
    assert d["precision_at_fixed"] == pytest.approx(4 / 7)
    assert d["recall_at_fixed"] == pytest.approx(0.4)
    assert d["always_positive_f1"] == pytest.approx(10 / 13)


def test_run_eval_writes_diagnostics_rescore_and_plots(tmp_path):
    run = tmp_path / "toy-s0"
    run.mkdir()
    df = preds_from(TOY)
    for split in ("val", "test"):
        df.to_parquet(run / f"preds_{split}.parquet", index=False)
    out = run_eval(run, "test", threshold=0.5, theta=0.5, k=2, data_root=tmp_path)
    m = json.loads(out.read_text())
    validate_metrics(m)
    assert m["diagnostics"]["roc_auc"] == pytest.approx(38 / 60)
    assert m["alarm"]["fires_detected"] == 2  # A and B alarm, C never does (test_metrics.py)
    # rescore: tuned file stays tuned, no model needed
    run_eval(run, "val", tune=True, data_root=tmp_path)
    before = json.loads(paths.metrics_path(run, "val").read_text())
    out = run_eval(run, "val", rescore=True, plots=True, data_root=tmp_path)
    after = json.loads(out.read_text())
    assert after["tuned_on"] == "val" and after["threshold"] == before["threshold"]
    assert (run / "plots_val" / "score_hist.png").is_file()
    assert (run / "plots_val" / "p_vs_minutes.png").is_file()


def test_run_eval_skip_only_when_options_match(tmp_path):
    """PR #1's "metrics already current" skip ignored the options, so --tune-on-val after an
    untuned eval silently kept the untuned file."""
    run = tmp_path / "toy-s0"
    run.mkdir()
    preds_from(TOY).to_parquet(run / "preds_val.parquet", index=False)
    run_eval(run, "val", data_root=tmp_path)
    assert json.loads(paths.metrics_path(run, "val").read_text())["tuned_on"] is None
    run_eval(run, "val", tune=True, data_root=tmp_path)
    assert json.loads(paths.metrics_path(run, "val").read_text())["tuned_on"] == "val"
    stamp = paths.metrics_path(run, "val").stat().st_mtime_ns
    run_eval(run, "val", tune=True, data_root=tmp_path)  # same options: skipped
    assert paths.metrics_path(run, "val").stat().st_mtime_ns == stamp


def frozen_val_run(tmp_path):
    run = tmp_path / "frozen-s0"
    run.mkdir()
    df = preds_from(TOY, run.name)
    for split in ("val", "test", "test2", "check"):
        df.to_parquet(run / f"preds_{split}.parquet", index=False)
    run_eval(run, "val", threshold=0.23, theta=0.31, k=3, tune=True,
             baseline_run=run, data_root=tmp_path)
    (run / "preds_val.parquet").unlink()  # held-out scoring must never retune validation
    return run


@pytest.mark.parametrize("split", ["test", "test2", "check"])
def test_heldout_reuses_frozen_val_operating_point_and_rescores(tmp_path, split):
    run = frozen_val_run(tmp_path)
    frozen = (run / "metrics_val.json").read_bytes()
    val = json.loads(frozen)
    for rescore in (False, True):
        out = run_eval(run, split, baseline_run=run, data_root=tmp_path, rescore=rescore)
        m = json.loads(out.read_text())
        assert (m["threshold"], m["alarm"]["theta"], m["alarm"]["k"]) == (0.23, 0.31, 3)
        assert m["tuned_on"] == "val" and m["baseline_run"] == str(run)
        assert m["fa_cap"] == val["fa_cap"]
        assert (run / "metrics_val.json").read_bytes() == frozen


def test_heldout_keeps_explicit_overrides_and_refreshes_changed_val_settings(tmp_path):
    run = frozen_val_run(tmp_path)
    out = run_eval(run, "test", threshold=0.77, data_root=tmp_path)
    m = json.loads(out.read_text())
    assert (m["threshold"], m["alarm"]["theta"], m["alarm"]["k"]) == (0.77, 0.31, 3)
    val_path = run / "metrics_val.json"
    val = json.loads(val_path.read_text())
    val["alarm"]["k"] = 1
    val_path.write_text(json.dumps(val))
    m = json.loads(run_eval(run, "test", threshold=0.77, data_root=tmp_path).read_text())
    assert m["alarm"]["k"] == 1


def test_heldout_requires_saved_val_or_complete_explicit_operating_point(tmp_path):
    run = tmp_path / "missing-val"
    run.mkdir()
    preds_from(TOY).to_parquet(run / "preds_test.parquet", index=False)
    with pytest.raises(ValueError, match="metrics_val.json"):
        run_eval(run, "test", data_root=tmp_path)


def test_heldout_rejects_tuning_after_freeze(tmp_path):
    run = frozen_val_run(tmp_path)
    with pytest.raises(ValueError, match="val"):
        run_eval(run, "test", tune=True, data_root=tmp_path)


def test_p_vs_minutes_averages_within_then_across_fires():
    df = pd.DataFrame({"fire_id": ["a", "a", "b"], "offset_s": [0, 30, 10],
                       "p_smoke": [0.2, 0.4, 0.9], "label": 1})
    c = p_vs_minutes(df)  # minute 0: fire a mean 0.3, fire b 0.9 -> 0.6 over 2 fires
    assert c.loc[c["minute"] == 0, "mean_p"].item() == pytest.approx(0.6)
    assert c.loc[c["minute"] == 0, "n_fires"].item() == 2


# --- B: frame recall 1.0 but the alarm never fired ------------------------------------------

def test_alarm_fires_when_scores_never_reach_the_old_theta_floor(tmp_path):
    """Scores 0.1 before / 0.2 after ignition. Tuned frame threshold = 0.15 (perfect F1) but the
    old sweep (0.30-0.90) could not fire; its tie-break then picked theta 0.90."""
    fires = {f: ([-120, -60, 0, 60, 120], [0.1, 0.1, 0.2, 0.2, 0.2]) for f in ("A", "B")}
    run = tmp_path / "low-s0"
    run.mkdir()
    preds_from(fires).to_parquet(run / "preds_val.parquet", index=False)
    m = json.loads(run_eval(run, "val", tune=True, data_root=tmp_path).read_text())
    assert m["threshold"] == pytest.approx(0.11)  # lowest grid value with F1 = 1
    assert m["recall"] == 1.0
    assert m["alarm"]["theta"] == pytest.approx(0.11) and m["alarm"]["k"] == 1
    assert m["alarm"]["fires_detected"] == 2 and m["alarm"]["ttd_mean_min"] == 0.0
    assert sweep_thetas([0.3, 0.35], 0.11, include=False) == [0.3, 0.35]
    assert sweep_thetas([0.3, 0.35], 0.3, include=True) == [0.3, 0.35]


# --- C: linear probe -------------------------------------------------------------------------

def _load_probe():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "linear_probe", paths.REPO_ROOT / "scripts" / "linear_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_linear_probe_separates_an_easy_cache(tmp_path):
    """Tiny C4-like cache (D=4): positives have +6 on dim 0 of one tile. The max over 45 standard
    normals is ~2.2 +- 0.4, so max-pooling separates almost perfectly (expected AUC ~1.0); the
    mean shifts by 6/45 against a 1/sqrt(45) spread (expected AUC ~0.74).
    (The fake-data cache is too small for a 960-d probe: 36 train frames.)"""
    rng = np.random.default_rng(0)
    rows = []
    feat_dir = paths.features_dir("easy", tmp_path)
    feat_dir.mkdir(parents=True)
    for f, split in [(f"f{i}", s) for i, s in enumerate(["train"] * 6 + ["val"] * 3)]:
        label = np.r_[np.zeros(10), np.ones(10)].astype(np.int8)
        feats = rng.normal(0, 1, (20, 45, 4)).astype(np.float16)
        feats[label == 1, 7, 0] += 6
        np.savez(feat_dir / f"{f}.npz", feats=feats, label=label)
        rows += [{"fire_id": f, "split": split}] * 20
    paths.index_dir(tmp_path).mkdir()
    pd.DataFrame(rows).to_parquet(paths.frame_index_path(tmp_path))
    res = _load_probe().probe("easy", tmp_path)
    assert res["n_train"] == 120 and res["n_val"] == 60
    assert res["val_always_positive_f1"] == pytest.approx(2 / 3)  # share 0.5 -> 2p/(1+p)
    assert res["results"]["max"]["val"]["roc_auc"] > 0.9
    assert res["results"]["mean"]["val"]["roc_auc"] > 0.6


def test_linear_probe_runs_on_fake_cache(fake_root):
    res = _load_probe().probe("fake-mnv3l", fake_root)
    assert set(res["results"]) == {"max", "mean"}
    for r in res["results"].values():
        assert 0 <= r["val"]["roc_auc"] <= 1 and 0 <= r["val"]["average_precision"] <= 1


# --- D: early positives left out of the training loss ----------------------------------------

def test_loss_keep_mask():
    y = torch.tensor([0, 1, 1, 1, 0])
    off = torch.tensor([-60, 0, 120, 180, -600])
    assert loss_keep_mask(y, off, 180).tolist() == [True, False, False, True, True]
    assert loss_keep_mask(y, off, None).all() and loss_keep_mask(y, off, 0).all()


def test_temporal_loss_ignores_early_positives_only_in_training():
    cfg = load_config(["temporal=none"])
    batch = {"y": torch.tensor([1, 1]), "offset_s": torch.tensor([60, 600]),
             "y_tiles": torch.full((2, 45), -1)}
    img = torch.tensor([-20.0, 3.0])  # row 0 (early positive) would cost ~20
    tiles = torch.zeros(2, 45)
    kept_only = compute_loss(img[1:], tiles[1:], {k: v[1:] for k, v in batch.items()}, cfg)
    assert compute_loss(img, tiles, batch, cfg, training=True) == pytest.approx(kept_only.item())
    assert compute_loss(img, tiles, batch, cfg).item() > 5  # validation loss keeps the frame


# --- E: early stopping by val AP -------------------------------------------------------------

def test_select_score_prefers_ap_and_falls_back_to_f1():
    assert enc_select("ap", 0.7, 0.2) == 0.7
    assert enc_select("f1", 0.7, 0.2) == 0.2
    assert enc_select("ap", None, 0.4) == 0.4  # one-class val: AP undefined


def test_temporal_best_checkpoint_is_the_best_val_ap(fake_root, tmp_path):
    cfg = load_config(["temporal=lstm", "T=2", "encoder_id=fake-mnv3l", "epochs=3"])
    cfg.smoke_test.epochs = 3
    run = train(cfg, fake_root, tmp_path, smoke_test=True)
    log = pd.read_csv(run / "train_log.csv")
    best = torch.load(run / "best.pt", weights_only=False)
    assert best["select_metric"] == "ap"
    assert best["epoch"] == int(log.loc[log["val_ap"].idxmax(), "epoch"])


# --- F: defaults -----------------------------------------------------------------------------

def test_new_defaults():
    from smokesentry.encoder.train import load_config as enc_config

    t = load_config([])
    assert t.pos_weight_img == 1.0 and t.select_metric == "ap"
    assert t.labels.min_pos_offset_s == 180
    for name in ("mnv3l", "dinov2s_frozen", "dinov2s_ft"):
        e = enc_config(name)
        assert e.epochs == 20 and e.patience == 6 and e.select_metric == "ap"
        assert e.labels.min_pos_offset_s == 180 and e.mil.r is None


def test_mil_pool_lse_hand_computed():
    x = torch.tensor([[0.0, float(np.log(3.0))]])
    assert mil_pool(x).item() == pytest.approx(np.log(3.0))           # max
    assert mil_pool(x, r=1.0).item() == pytest.approx(np.log(2.0))    # log((1 + 3) / 2)
    assert mil_pool(x, r=200.0).item() == pytest.approx(np.log(3.0), abs=0.01)  # -> max
    assert mil_pool(torch.tensor([[1.0, 1.0, 1.0]]), r=5.0).item() == pytest.approx(1.0)


# --- G: temporal_input -----------------------------------------------------------------------

def test_frame_deltas_and_auto():
    x = torch.arange(3.0).view(1, 3, 1, 1).expand(1, 3, 45, 2)  # frame t has value t
    d = frame_deltas(x)
    assert d[0, :, 0, 0].tolist() == [0.0, 1.0, 1.0]  # zero at the first step
    assert resolve_temporal_input("auto", 1) == "feats"
    assert resolve_temporal_input("auto", 4) == "both"
    assert resolve_temporal_input("delta", 4) == "delta"
    with pytest.raises(ValueError):
        resolve_temporal_input("diff", 4)


@pytest.mark.parametrize("mode", ["feats", "delta", "both"])
def test_temporal_input_shapes(mode):
    torch.manual_seed(0)
    model = SmokeSentryHead(16, "gru", "mean", d=8, temporal_input=mode).eval()
    img, tiles = model(torch.randn(2, 4, 45, 16), torch.ones(2, 4))
    assert img.shape == (2,) and tiles.shape == (2, 45)
    first = model.temporal.proj[0].in_features
    assert first == {"feats": 16, "delta": 16, "both": 32}[mode] + 1  # + dt feature


def test_delta_input_ignores_a_constant_offset_but_feats_do_not():
    torch.manual_seed(0)
    x = torch.randn(1, 3, 45, 8)
    shifted = x + 5.0  # same changes over time, different level
    dt = torch.ones(1, 3)
    delta = TileTemporal(8, 8, "gru", temporal_input="delta").eval()
    feats = TileTemporal(8, 8, "gru", temporal_input="feats").eval()
    assert torch.allclose(delta(x, dt), delta(shifted, dt), atol=1e-6)
    assert not torch.allclose(feats(x, dt), feats(shifted, dt))


def test_auto_resolves_into_saved_config(fake_root, tmp_path):
    cfg = load_config(["temporal=gru", "T=2", "encoder_id=fake-mnv3l"])
    run = train(cfg, fake_root, tmp_path, smoke_test=True)
    from omegaconf import OmegaConf

    assert OmegaConf.load(run / "config.yaml").temporal_input == "both"
