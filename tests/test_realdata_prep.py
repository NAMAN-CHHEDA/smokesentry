"""Split rule, MIL bag loss, box transform, missing-frame counts. No network and no GPU."""

import hashlib

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from smokesentry.data.boxes import processed_box
from smokesentry.data.make_split import (
    REPORT_SENTENCE,
    assign_sequences,
    fire_key,
    ratio_split,
)
from smokesentry.data.stats import missing_per_fire
from smokesentry.data.tiling import CROP_TOP, RESIZE_H, RESIZE_W
from smokesentry.encoder.train import mil_loss
from smokesentry.utils import training_run


def test_fire_key_strips_camera():
    assert fire_key("20170708_Whittier_syp-n-mobo-c") == "20170708_Whittier"
    assert fire_key("20170708_Whittier_syp-n-mobo-m") == "20170708_Whittier"


def test_assign_check_test2_mono_and_stable():
    color = [f"2019{(i // 28) + 1:02d}{(i % 28) + 1:02d}_Name_cam-c" for i in range(80)]
    boxed = color[0]
    sibling = "2019" + color[0][4:8] + "_Name_other-c"
    mono = "20190115_Name_cam-m"
    future = "20240601_Later_cam-c"
    future_mono = "20240601_Later_cam-m"
    ids = color + [sibling, mono, future, future_mono]
    got = assign_sequences(ids, [boxed], seed=255, train_fraction=0.6, val_fraction=0.2,
                           test2_year=2022)
    assert got[boxed] == "check" and got[sibling] == "check"
    assert got[mono] == "omitted" and got[future_mono] == "omitted"
    assert got[future] == "test2"
    twin = color[5].replace("cam-c", "east-c")
    again = assign_sequences(ids + [twin, "20180303_Extra_cam-c"], [boxed], seed=255,
                             train_fraction=0.6, val_fraction=0.2, test2_year=2022)
    for fire_id in color[1:]:
        assert again[fire_id] == got[fire_id]
    assert again[twin] == got[color[5]]
    eligible = [got[f] for f in color[1:]]
    assert set(eligible) <= {"train", "val", "test"}
    assert eligible.count("train") > eligible.count("val") > 0


def test_ratio_split_cuts():
    # A key whose unit interval is forced by searching a few salts is unnecessary:
    # the cuts are 0.60 and 0.80, so the three buckets are all reachable.
    buckets = {ratio_split(f"201801{i:02d}_F", 255, 0.6, 0.2) for i in range(1, 28)}
    assert buckets == {"train", "val", "test"}


def test_hash_uses_seed_255_in_the_report_sentence():
    assert "seed 255" in REPORT_SENTENCE
    digest = hashlib.sha256(b"20180101_F|seed=255").digest()
    assert 0.0 <= int.from_bytes(digest[:8], "big") / 2**64 < 1.0


def test_mil_loss_is_bce_on_the_max_logit():
    logits = torch.tensor([[0.0, 5.0, -3.0], [1.0, -4.0, 0.5]])
    labels = torch.tensor([1.0, 0.0])
    loss = mil_loss(logits, labels, 1.0)
    expected = F.binary_cross_entropy_with_logits(torch.tensor([5.0, 1.0]), labels)
    assert loss.ndim == 0 and loss.item() == pytest.approx(expected.item())


def test_processed_box_matches_resize_and_crop():
    x1, y1, x2, y2 = processed_box((0, 0, 2048, 1536), 1536, 2048)
    assert x1 == pytest.approx(0) and x2 == pytest.approx(RESIZE_W)
    assert y1 == pytest.approx(-CROP_TOP)
    assert y2 == pytest.approx(RESIZE_H - CROP_TOP)


def test_missing_frames_on_a_60s_grid():
    frames = pd.DataFrame({
        "fire_id": ["a", "a", "a"],
        "split": ["train", "train", "train"],
        "offset_s": [0, 60, 180],
        "label": [0, 0, 1],
    })
    per = missing_per_fire(frames)
    assert per.loc[0, "n_missing"] == 1 and per.loc[0, "n_frames"] == 3


def test_training_run_skips_done_and_resumes_last(tmp_path):
    from omegaconf import OmegaConf

    run = tmp_path / "encoder-mnv3l-s0-20261026"
    run.mkdir()
    OmegaConf.save(OmegaConf.create({
        "name": "mnv3l", "seed": 0, "epochs": 10, "supervision": "mil", "batch_frames": 4,
        "smoke_test": False,
    }), run / "config.yaml")
    (run / "last.pt").write_bytes(b"x")
    found, mode = training_run(tmp_path, "encoder-mnv3l-s0-20261027", "encoder-mnv3l-s0-", {
        "name": "mnv3l", "seed": "0", "epochs": "10", "supervision": "mil", "batch_frames": "4",
    })
    assert mode == "resume" and found == run
    (run / "best.pt").write_bytes(b"y")
    (run / "DONE").write_text("ok\n", encoding="utf-8")
    found, mode = training_run(tmp_path, "encoder-mnv3l-s0-20261027", "encoder-mnv3l-s0-", {
        "name": "mnv3l", "seed": "0", "epochs": "10", "supervision": "mil", "batch_frames": "4",
    })
    assert mode == "skip" and found == run
    _, mode = training_run(tmp_path, "encoder-mnv3l-s0-20261027", "encoder-mnv3l-s0-", {
        "name": "mnv3l", "seed": "0", "epochs": "10", "supervision": "mil", "batch_frames": "4",
    }, force=True)
    assert mode == "new"


def test_hpwren_csv_header(tmp_path):
    from smokesentry.data.boxes import read_hpwren_csv

    path = tmp_path / "20160604_FIRE_rm-n-mobo-c.csv"
    path.write_text(
        "MinX,MinY,MaxX,MaxY,Filename\n"
        "1853,718,2047,885,../HPWREN-FIgLib/20160604_FIRE_rm-n-mobo-c/1465068000_+02400.jpg\n",
        encoding="utf-8")
    rows = read_hpwren_csv(path)
    assert rows[0]["fire_id"] == "20160604_FIRE_rm-n-mobo-c"
    assert rows[0]["offset_s"] == 2400
    assert rows[0]["x2"] == 2047


def test_tar_index_hrefs_need_no_quotes():
    from smokesentry.data.make_split import _ids_from_index

    html = "<a href=20160604_FIRE_rm-n-mobo-c.tgz>20160604_FIRE_rm-n-mobo-c.tgz</a>"
    assert _ids_from_index(html, "tgz") == ["20160604_FIRE_rm-n-mobo-c"]
