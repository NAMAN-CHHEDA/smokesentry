import json

import numpy as np
import pandas as pd
import pytest

from smokesentry import contracts, paths


@pytest.fixture(scope="module")
def frames(fake_root):
    return pd.read_parquet(paths.frame_index_path(fake_root))


def test_c1_frame_index(frames):
    contracts.validate_frame_index(frames)
    assert frames["fire_id"].nunique() == 6
    assert frames.groupby("split")["fire_id"].nunique().to_dict() == {
        "train": 2, "val": 2, "test": 2}
    assert (frames.groupby("fire_id").size() == 18).all()  # 20 frames minus 2 dropped
    assert (frames.groupby("fire_id")["offset_s"].apply(lambda s: (s == 0).any())).all()
    # irregular gaps exist because frames were dropped
    assert (frames["prev_gap_s"].dropna() > 60).any()
    assert frames.loc[frames["has_mask"], "split"].eq("train").all()
    assert (frames.loc[frames["has_mask"], "label"] == 1).all()


def test_split_csv(fake_root):
    s = pd.read_csv(paths.fake_split_file(fake_root))
    assert list(s.columns) == ["fire_id", "split"] and len(s) == 6


def test_c3_tile_labels(fake_root, frames):
    contracts.validate_tile_labels(paths.tile_labels_path(fake_root), frames)
    with np.load(paths.tile_labels_path(fake_root)) as z:
        labels, source = z["labels"], z["source"]
    train_pos = ((frames["split"] == "train") & (frames["label"] == 1)).to_numpy()
    assert (labels[train_pos][:, [20, 21]] == 1).all()
    assert labels[train_pos].sum() == 2 * train_pos.sum()
    assert (source[train_pos] == 1).all()
    other_pos = (frames["label"] == 1).to_numpy() & ~train_pos
    assert (labels[other_pos] == -1).all() and (source[other_pos] == 3).all()


@pytest.mark.parametrize("encoder_id, D", [("fake-mnv3l", 960), ("fake-dinov2s", 384)])
def test_c4_feature_cache(fake_root, frames, encoder_id, D):
    contracts.validate_feature_meta(paths.feature_meta_path(encoder_id, fake_root), D)
    for fire_id in frames["fire_id"].unique():
        path = paths.feature_file(encoder_id, fire_id, fake_root)
        contracts.validate_feature_file(path, D)
    with np.load(paths.feature_file(encoder_id, frames["fire_id"].iloc[0], fake_root)) as z:
        feats, label = z["feats"].astype(np.float32), z["label"]
    signal = feats[label == 1][:, [20, 21], :16].mean()
    noise = feats[label == 1][:, [0, 44], :16].mean()
    assert signal - noise > 1.0  # the learnable signal is there


def test_c5_baseline(fake_runs, frames, fake_module):
    run = fake_runs / fake_module.FAKE_BASELINE_RUN_ID
    for split in ("val", "test"):
        df = pd.read_parquet(paths.preds_path(run, split))
        contracts.validate_preds(df, frames[frames["split"] == split])


def test_validators_reject_bad_data(fake_root, frames):
    bad = frames.copy()
    bad.loc[0, "label"] = 1
    with pytest.raises(AssertionError, match=r"\[C1\] label rule"):
        contracts.validate_frame_index(bad)
    with pytest.raises(AssertionError, match=r"\[C1\] missing columns"):
        contracts.validate_frame_index(frames.drop(columns=["prev_gap_s"]))
    with pytest.raises(AssertionError, match=r"\[C4\]"):
        contracts.validate_feature_file(
            paths.feature_file("fake-mnv3l", frames["fire_id"].iloc[0], fake_root), 384)
    preds = pd.DataFrame({"fire_id": ["a"], "offset_s": [0], "label": [1],
                          "p_smoke": np.float32([1.5]), "p_tiles": [np.zeros(45, np.float32)],
                          "run_id": ["r"], "seed": [0]})
    with pytest.raises(AssertionError, match=r"\[C5\] p_smoke outside"):
        contracts.validate_preds(preds)
    with pytest.raises(AssertionError, match=r"\[C8\] missing keys"):
        contracts.validate_metrics({"run_id": "x"})


def test_c6_detections_validator():
    good = pd.DataFrame({
        "fire_id": ["f", "f"], "offset_s": [0, 60], "label": [1, 1],
        "boxes": [[np.float32([10, 20, 110, 220, 0.9])], []],
        "max_conf": np.float32([0.9, 0.0]),
    })
    contracts.validate_detections(good)
    bad = good.copy()
    bad.at[0, "boxes"] = [np.float32([10, 20, 2000, 220, 0.9])]
    with pytest.raises(AssertionError, match=r"\[C6\] boxes must lie inside"):
        contracts.validate_detections(bad)


def test_c8_metrics_validator(tmp_path):
    m = {
        "run_id": "r", "split": "test", "n_fires": 2, "n_frames": 10, "threshold": 0.5,
        "accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5,
        "ttd_smokeynet_min": 1.0, "n_fires_missed": 0,
        "alarm": {"theta": 0.5, "k": 2, "ttd_mean_min": 1.0, "ttd_median_min": 1.0,
                  "pttd_min": 1.0, "detect_rate_2min": 1.0, "detect_rate_5min": 1.0,
                  "fa_events": 0, "camera_hours": 0.2, "fa_per_camera_hour": 0.0},
        "cloud_fa_rate": None, "latency_ms_per_frame": {"cpu": None, "gpu": None},
        "git_commit": "abc", "created_utc": "2026-10-25T00:00:00Z",
    }
    p = tmp_path / "metrics_test.json"
    p.write_text(json.dumps(m))
    contracts.validate_metrics(p)
    m["f1"] = float("nan")
    with pytest.raises(AssertionError, match=r"\[C8\]"):
        contracts.validate_metrics(m)
