import numpy as np
import pandas as pd
import pytest
import torch

from smokesentry import contracts
from smokesentry.data.tiling import IMG_H, IMG_W, TILE, tile_origin
from smokesentry.detector.figlib_to_yolo import (
    raw_box_to_processed,
    raw_box_to_yolo,
    select_frames,
    yolo_label_lines,
)
from smokesentry.detector.predict import (
    boxes_to_c6,
    detections_to_preds,
    tile_probs_from_boxes,
    write_detections,
)
from smokesentry.detector.prepare_dfire import render_data_yaml, split_val
from smokesentry.encoder.models import MobileNetV3Tile, TileClassifier
from smokesentry.explain.gradcam import tile_cams
from smokesentry.explain.pointing import (
    heatmap_peak,
    pointing_hit,
    random_baseline,
    summarize_pointing,
)
from smokesentry.explain.stitch import stitch, write_heatmap
from smokesentry.paths import configs_dir

# --- box conversion: raw 1536x2048 -> scale (1856/2048, 1392/1536) -> y - 352 -> clip ---


def test_box_conversion_inside_frame():
    # x: 1024 * 0.90625 = 928 ; 1228.8... use exact multiples of the scale for clean numbers
    sx, sy = 1856 / 2048, 1392 / 1536
    box = [512, 768, 1024, 1024]
    x1, y1, x2, y2 = raw_box_to_processed(box, 1536, 2048)
    assert (x1, x2) == pytest.approx((512 * sx, 1024 * sx))
    assert (y1, y2) == pytest.approx((768 * sy - 352, 1024 * sy - 352))
    cx, cy, w, h = raw_box_to_yolo(box, 1536, 2048)
    assert cx == pytest.approx((x1 + x2) / 2 / IMG_W) and w == pytest.approx((x2 - x1) / IMG_W)
    assert cy == pytest.approx((y1 + y2) / 2 / IMG_H) and h == pytest.approx((y2 - y1) / IMG_H)


def test_box_conversion_crop_rule():
    # Box spanning processed y -100..100 (before clipping): half its area is cropped -> kept.
    sy = 1392 / 1536
    y_top, y_bot = (352 - 100) / sy, (352 + 100) / sy
    kept = raw_box_to_processed([0, y_top, 100, y_bot], 1536, 2048)
    assert kept is not None and kept[1] == pytest.approx(0.0) and kept[3] == pytest.approx(100)
    # 40% left -> dropped
    y_top, y_bot = (352 - 120) / sy, (352 + 80) / sy
    assert raw_box_to_processed([0, y_top, 100, y_bot], 1536, 2048) is None
    # entirely in the cropped sky band -> dropped
    assert raw_box_to_yolo([0, 0, 100, 100], 1536, 2048) is None
    # 3:2 camera (2048x3072) is squeezed the same way
    x1, _, x2, _ = raw_box_to_processed([0, 1200, 3072, 1400], 2048, 3072)
    assert (x1, x2) == pytest.approx((0, IMG_W))
    lines = yolo_label_lines([[512, 768, 1024, 1024], [0, 0, 10, 10]], 1536, 2048)
    assert len(lines) == 1 and lines[0].startswith("0 ")


def test_select_frames_balances_negatives():
    frames = pd.DataFrame({
        "frame_id": [f"f/{o}" for o in range(-5, 5)], "fire_id": "f", "offset_s": range(-5, 5),
        "label": [0] * 5 + [1] * 5, "split": "train"})
    ann = {"f/0": {"boxes": [[0, 0, 1, 1]]}, "f/1": {"boxes": [[0, 0, 1, 1]]}}
    sel = select_frames(frames, ann, neg_ratio=1.0, seed=255)
    assert (sel["label"] == 1).sum() == 2 and (sel["label"] == 0).sum() == 2


def test_dfire_val_split_is_deterministic(tmp_path):
    imgs = [f"img_{i:03d}.jpg" for i in range(50)]
    tr, va = split_val(imgs, 0.1, 255)
    assert len(va) == 5 and len(tr) == 45 and not set(tr) & set(va)
    assert split_val(list(reversed(imgs)), 0.1, 255) == (tr, va)
    out = render_data_yaml(configs_dir() / "detector" / "dfire_data.yaml", tmp_path / "d.yaml",
                           tmp_path)
    text = out.read_text()
    assert tmp_path.as_posix() in text and "{dataset_dir}" not in text and "0: smoke" in text


def test_boxes_to_c6_and_detector_c5(tmp_path):
    xyxy = np.array([[10, 20, 110, 220], [1800, 1000, 1900, 1100], [5, 5, 50, 50]])
    conf = np.array([0.6, 0.9, 0.03])
    cls = np.array([0, 0, 0])
    boxes, max_conf = boxes_to_c6(xyxy, conf, cls, 0.05)
    assert len(boxes) == 2 and max_conf == pytest.approx(0.9)
    assert boxes[0][2] == IMG_W and boxes[0][3] == IMG_H  # clipped to the frame
    _, none_conf = boxes_to_c6(xyxy, conf, np.array([1, 1, 1]), 0.05)  # class 1 = fire
    assert none_conf == 0.0
    c6 = pd.DataFrame({"fire_id": ["f", "f"], "offset_s": [-60, 0], "label": [0, 1],
                       "boxes": [boxes, []], "max_conf": np.float32([max_conf, 0.0])})
    out = write_detections(c6, tmp_path / "detections_test.parquet")
    back = pd.read_parquet(out)
    contracts.validate_detections(back)
    preds = detections_to_preds(back, "det-x-s0", 0)
    contracts.validate_preds(preds)
    assert preds["p_smoke"].tolist() == pytest.approx([0.9, 0.0])


def test_tile_probs_from_boxes():
    y, x = tile_origin(22)
    p = tile_probs_from_boxes([np.float32([x + 100, y + 100, x + 110, y + 110, 0.7])])
    assert p[22] == pytest.approx(0.7) and p.sum() == pytest.approx(0.7)


# --- stitch ---


def test_stitch_shape_dtype_and_overlap():
    maps = np.zeros((45, TILE, TILE), np.float32)
    maps[0] = 1.0
    maps[1] = 1.0
    probs = np.ones(45, np.float32)
    heat = stitch(maps, probs)
    assert heat.dtype == np.uint8 and heat.shape == (1040, 1856)
    assert heat[10, 10] == 255            # tile 0 only
    assert heat[10, 214] == 255           # tiles 0 and 1 overlap (both 1) -> mean 1
    assert heat[214, 10] == 127           # tiles 0 (1) and 9 (0) overlap -> mean 0.5
    assert heat[214, 214] == 127          # tiles 0, 1 (1) and 9, 10 (0) -> mean 0.5
    assert heat[600, 900] == 0
    probs[1] = 0.0                        # tile probability weights the map
    assert stitch(maps, probs)[10, 214] == 127


def test_stitch_all_zero_maps():
    heat = stitch(np.zeros((45, TILE, TILE), np.float32), np.ones(45))
    assert heat.max() == 0 and heat.dtype == np.uint8


def test_write_heatmap_validates(tmp_path):
    heat = stitch(np.random.default_rng(0).random((45, TILE, TILE)), np.ones(45))
    out = write_heatmap(heat, tmp_path, "f", 60)
    contracts.validate_heatmap(out)


# --- pointing game ---


def test_pointing_hit_on_toy_box():
    heat = np.zeros((IMG_H, IMG_W), np.uint8)
    heat[300, 500] = 255
    assert heatmap_peak(heat) == (300, 500)
    assert pointing_hit(heat, [[450, 250, 550, 350]])
    assert pointing_hit(heat, [[500, 300, 600, 400]])          # edges count as inside
    assert not pointing_hit(heat, [[501, 250, 600, 350]])
    assert pointing_hit(heat, [[0, 0, 10, 10], [490, 290, 510, 310, 0.8]])  # any box


def test_random_baseline_and_summary():
    frac = random_baseline([[0, 0, 9, 9]], shape=(100, 100))
    assert frac == pytest.approx(0.01)
    assert random_baseline([[0, 0, 9, 9], [0, 0, 9, 9]], shape=(100, 100)) == pytest.approx(0.01)
    df = pd.DataFrame({"fire_id": "f", "offset_s": [0, 60, 0, 60],
                       "method": ["gradcam", "gradcam", "gradcampp", "gradcampp"],
                       "hit": [True, False, True, True]})
    s = summarize_pointing(df).set_index("method")
    assert s.loc["gradcam", "hit_rate"] == 0.5 and s.loc["gradcampp", "hit_rate"] == 1.0


def test_tile_cams_shape():
    torch.manual_seed(0)
    clf = TileClassifier(MobileNetV3Tile(pretrained=False))
    cams = tile_cams(clf, torch.randn(2, 3, 224, 224), "gradcam")
    assert cams.shape == (2, 224, 224) and cams.min() >= 0 and cams.max() <= 1 + 1e-6
