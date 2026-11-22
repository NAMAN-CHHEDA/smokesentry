"""Task S-6: the cloud_tags_v1.csv format written by notebooks/cloud_tagging.ipynb is the one
run_eval reads (fire_id, split, cloudy in {0, 1}, notes)."""

import numpy as np
import pandas as pd
import pytest

from smokesentry.eval.false_alarms import cloud_fa_rate, load_cloud_tags


def test_notebook_format_is_read_by_run_eval(tmp_path):
    path = tmp_path / "cloud_tags_v1.csv"
    pd.DataFrame({"fire_id": ["A", "B", "C"], "split": ["val", "val", "test"],
                  "cloudy": [1, 0, 1], "notes": ["fog bank on ridge", "", "low stratus"]}
                 ).to_csv(path, index=False)
    assert load_cloud_tags(path) == {"A", "C"}


def test_cloud_fa_rate_uses_only_pre_ignition_frames_of_cloudy_fires():
    preds = pd.DataFrame({
        "fire_id": ["A", "A", "A", "B", "B"], "offset_s": [-120, -60, 60, -60, 0],
        "p_smoke": np.float32([0.9, 0.1, 0.9, 0.9, 0.9]),
    })
    assert cloud_fa_rate(preds, 0.5, {"A"}) == pytest.approx(0.5)
    assert cloud_fa_rate(preds, 0.5, set()) is None
    assert load_cloud_tags("does/not/exist.csv") is None
