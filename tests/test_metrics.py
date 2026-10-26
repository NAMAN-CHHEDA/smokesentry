"""Hand-computed 3-fire example for the evaluation harness (design doc 8.1 definition of done).

Fire A: offsets -180 -120  -60    0   60  120  180   labels 0 0 0 1 1 1 1
        p       0.1  0.7  0.2  0.3  0.8  0.9  0.4
Fire B: offsets -120  -60    0  120  180   (frame +60 missing)   labels 0 0 1 1 1
        p       0.6  0.6  0.2  0.7  0.7
Fire C: offsets  -60    0   60  120          labels 0 1 1 1
        p       0.1  0.2  0.3  0.1        (never detected)

Frame metrics at threshold 0.5 (pred = p >= 0.5):
  A: TP {60,120}=2  FP {-120}=1      FN {0,180}=2  TN {-180,-60}=2
  B: TP {120,180}=2 FP {-120,-60}=2  FN {0}=1      TN 0
  C: TP 0           FP 0             FN 3          TN {-60}=1
  total TP=4 FP=3 FN=6 TN=3, N=16
  accuracy = 7/16 = 0.4375, precision = 4/7, recall = 4/10 = 0.4,
  F1 = 2TP / (2TP + FP + FN) = 8/17

SmokeyNet TTD at 0.5: A first hit +60 -> 1.0 min; B first hit +120 -> 2.0 min; C missed.
  mean = 1.5 min over detected fires, n_missed = 1

Alarm theta=0.5, k=2 (run length of consecutive hits must reach 2):
  A hits 0 1 0 0 1 1 0 -> runs 0 1 0 0 1 2 0 -> first alarm at +120 -> TTD 2.0;
                          no pre-ignition alarm
  B hits 1 1 0 1 1     -> runs 1 2 0 1 2     -> alarm at -60 (a false alarm, 1 event), first
                          alarm at/after ignition is +180 -> TTD 3.0
  C never alarms; horizon = last positive - first positive = 120 s = 2.0 min
  alarm TTD mean = median = (2 + 3) / 2 = 2.5
  pTTD = (2 + 3 + 2) / 3 = 7/3
  detect rate @2 min = 1/3 (only A, since 2.0 <= 2), @5 min = 2/3 (A and B)
  camera-hours = (180 + 120 + 60) s / 3600 = 0.1 h; FA events = 1 -> 10.0 per camera-hour
With k=1: A has one run at -120, B one run over -120..-60, C none -> 2 events.
"""

import json

import numpy as np
import pandas as pd
import pytest

from smokesentry.contracts import validate_metrics
from smokesentry.eval.false_alarms import cloud_fa_rate, fa_events, fa_per_camera_hour
from smokesentry.eval.metrics import best_threshold_on_val, binary_metrics, threshold_grid
from smokesentry.eval.report_tables import group_id, summarize, to_markdown, write_tables
from smokesentry.eval.run_eval import alarm_sweep, choose_operating_point, run_eval
from smokesentry.eval.ttd import alarm_ttd_summary, camera_hours, ttd_smokeynet


@pytest.fixture
def toy() -> pd.DataFrame:
    fires = {
        "A": ([-180, -120, -60, 0, 60, 120, 180], [0.1, 0.7, 0.2, 0.3, 0.8, 0.9, 0.4]),
        "B": ([-120, -60, 0, 120, 180], [0.6, 0.6, 0.2, 0.7, 0.7]),
        "C": ([-60, 0, 60, 120], [0.1, 0.2, 0.3, 0.1]),
    }
    rows = [{"fire_id": f, "offset_s": o, "label": int(o >= 0), "p_smoke": np.float32(p),
             "p_tiles": np.full(45, p, np.float32), "run_id": "toy-s0", "seed": 0}
            for f, (offs, ps) in fires.items() for o, p in zip(offs, ps, strict=True)]
    df = pd.DataFrame(rows)
    df["p_smoke"] = df["p_smoke"].astype(np.float32)
    return df.sample(frac=1.0, random_state=0).reset_index(drop=True)  # order must not matter


def test_frame_metrics(toy):
    m = binary_metrics(toy["label"], toy["p_smoke"], 0.5)
    assert m["accuracy"] == pytest.approx(7 / 16)
    assert m["precision"] == pytest.approx(4 / 7)
    assert m["recall"] == pytest.approx(0.4)
    assert m["f1"] == pytest.approx(8 / 17)


def test_smokeynet_ttd(toy):
    assert ttd_smokeynet(toy, 0.5) == (pytest.approx(1.5), 1)


def test_alarm_ttd_and_false_alarms(toy):
    s = alarm_ttd_summary(toy, 0.5, 2)
    assert s["ttd_mean_min"] == pytest.approx(2.5)
    assert s["ttd_median_min"] == pytest.approx(2.5)
    assert s["pttd_min"] == pytest.approx(7 / 3)
    assert s["detect_rate_2min"] == pytest.approx(1 / 3)
    assert s["detect_rate_5min"] == pytest.approx(2 / 3)
    assert camera_hours(toy) == pytest.approx(0.1)
    assert fa_per_camera_hour(toy, 0.5, 2) == (1, pytest.approx(0.1), pytest.approx(10.0))
    assert fa_events(toy, 0.5, 1) == 2


def test_cloud_fa_rate(toy):
    # pre-ignition frames of "cloudy" fire B: p = 0.6, 0.6 -> both false positives at 0.5
    assert cloud_fa_rate(toy, 0.5, {"B"}) == pytest.approx(1.0)
    assert cloud_fa_rate(toy, 0.5, {"A"}) == pytest.approx(1 / 3)
    assert cloud_fa_rate(toy, 0.5, None) is None


def test_best_threshold_on_val():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    thr, f1 = best_threshold_on_val(y, p, threshold_grid(0.05, 0.95, 0.05))
    # thresholds <= 0.10 flag everything (F1 = 2/3); 0.15..0.35 flag 3 of 4 (F1 = 0.8);
    # 0.40 flags 0.4 and 0.8 (F1 = 0.5); 0.45..0.80 flag only 0.8 (F1 = 2/3). Best: 0.15.
    assert thr == pytest.approx(0.15) and f1 == pytest.approx(0.8)


def test_run_eval_writes_c8(tmp_path, toy):
    run = tmp_path / "toy-s0"
    run.mkdir()
    toy.to_parquet(run / "preds_test.parquet", index=False)
    out = run_eval(run, "test", threshold=0.5, theta=0.5, k=2, data_root=tmp_path)
    m = json.loads(out.read_text())
    validate_metrics(m)
    assert m["n_fires"] == 3 and m["n_frames"] == 16
    assert m["f1"] == pytest.approx(8 / 17)
    assert m["ttd_smokeynet_min"] == pytest.approx(1.5) and m["n_fires_missed"] == 1
    assert m["alarm"]["pttd_min"] == pytest.approx(7 / 3)
    assert m["alarm"]["fa_events"] == 1
    assert m["alarm"]["fa_per_camera_hour"] == pytest.approx(10.0)


def test_alarm_sweep_and_operating_point(toy):
    sweep = alarm_sweep(toy, [0.5, 0.65], [1, 2])
    assert len(sweep) == 4
    # theta=0.65 k=1: A hits -120, 60, 120; B hits 120, 180; C none. FA: A 1 event, B 0 -> 1.
    row = sweep[(sweep["theta"] == 0.65) & (sweep["k"] == 1)].iloc[0]
    assert row["fa_events"] == 1
    theta, k = choose_operating_point(sweep, fa_cap=None)
    best = sweep.sort_values("pttd_min").iloc[0]
    assert sweep.loc[(sweep["theta"] == theta) & (sweep["k"] == k), "pttd_min"].iloc[0] == \
        pytest.approx(best["pttd_min"])
    theta, k = choose_operating_point(sweep, fa_cap=0.0)  # nothing meets it -> lowest FA
    fa_min = sweep["fa_per_camera_hour"].min()
    assert sweep.loc[(sweep["theta"] == theta) & (sweep["k"] == k),
                     "fa_per_camera_hour"].iloc[0] == pytest.approx(fa_min)


def test_report_tables(tmp_path, toy):
    assert group_id("temporal-cfc-mnv3l-v1-T4-s0-20261101") == "temporal-cfc-mnv3l-v1-T4"
    assert group_id("temporal-cfc-mnv3l-v1-T4-s12") == "temporal-cfc-mnv3l-v1-T4"
    for seed, f1 in [(0, 0.5), (1, 0.7)]:
        run = tmp_path / f"m-T4-s{seed}-20261101"
        run.mkdir()
        df = toy.assign(run_id=run.name)
        df.to_parquet(run / "preds_test.parquet", index=False)
        out = run_eval(run, "test", threshold=0.5, theta=0.5, k=2, data_root=tmp_path)
        m = json.loads(out.read_text())
        m["f1"] = f1
        out.write_text(json.dumps(m))
    csv_path, md_path = write_tables(tmp_path, "test", tmp_path)
    table = pd.read_csv(csv_path)
    assert table["group"].tolist() == ["m-T4"] and table["n_runs"].tolist() == [2]
    assert table["f1_mean"].iloc[0] == pytest.approx(0.6)
    assert table["f1_std"].iloc[0] == pytest.approx(np.std([0.5, 0.7], ddof=1))
    assert "0.600 ± 0.141" in md_path.read_text(encoding="utf-8")
    assert "m-T4" in to_markdown(summarize(pd.DataFrame({"group": ["m-T4"], "f1": [0.5]})))
