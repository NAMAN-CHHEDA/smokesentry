"""Task S-4: detector C6 / C5 tile-overlap rule and the --smoke-test path."""

import numpy as np
import pandas as pd
import pytest

from smokesentry import contracts, paths
from smokesentry.data.build_index import load_frame_index
from smokesentry.data.tiling import IMG_H, IMG_W, N_TILES, STRIDE, TILE, tile_origin
from smokesentry.detector.predict import (
    boxes_to_c6,
    detections_to_preds,
    main,
    tile_probs_from_boxes,
    write_outputs,
)


def _box(x1, y1, x2, y2, c):
    return np.float32([x1, y1, x2, y2, c])


def test_box_inside_one_tile_only_lights_that_tile():
    # Tile 0 covers x 0..224 and tile 1 starts at x = 204, so x 10..150 is in tile 0 only.
    y0, x0 = tile_origin(0)
    p = tile_probs_from_boxes([_box(x0 + 10, y0 + 10, x0 + 150, y0 + 150, 0.6)])
    assert p[0] == pytest.approx(0.6)
    assert np.count_nonzero(p) == 1


def test_box_in_tile_overlap_lights_both_neighbours():
    # x 210..220 lies in the 20-px overlap of tiles 0 and 1 (and rows 0 only: y 10..20).
    _, x1 = tile_origin(1)
    assert x1 == STRIDE
    p = tile_probs_from_boxes([_box(STRIDE + 6, 10, STRIDE + 16, 20, 0.4)])
    assert set(np.flatnonzero(p)) == {0, 1}
    assert p[0] == pytest.approx(0.4) and p[1] == pytest.approx(0.4)


def test_touching_a_tile_edge_is_not_overlap():
    # A box whose left edge is exactly tile 0's right edge (x = 224) does not overlap tile 0.
    p = tile_probs_from_boxes([_box(TILE, 10, TILE + 5, 20, 0.9)])
    assert p[0] == 0.0 and p[1] == pytest.approx(0.9)


def test_tile_takes_highest_confidence_of_overlapping_boxes():
    y, x = tile_origin(22)
    boxes = [_box(x + 100, y + 100, x + 110, y + 110, 0.3),
             _box(x + 120, y + 120, x + 130, y + 130, 0.8)]
    p = tile_probs_from_boxes(boxes)
    assert p[22] == pytest.approx(0.8)
    assert p.dtype == np.float32 and p.shape == (N_TILES,)


def test_full_frame_box_lights_every_tile():
    p = tile_probs_from_boxes([_box(0, 0, IMG_W, IMG_H, 0.5)])
    assert np.allclose(p, 0.5)


def test_boxes_to_c6_filters_class_conf_and_sorts():
    xyxy = np.array([[0, 0, 10, 10], [5, 5, 50, 50], [1, 1, 2, 2], [-20, -5, 30, 2000]])
    conf = np.array([0.30, 0.90, 0.04, 0.50])
    cls = np.array([0, 0, 0, 1])            # last box is the "fire" class
    boxes, max_conf = boxes_to_c6(xyxy, conf, cls, min_conf=0.05)
    assert [round(float(b[4]), 2) for b in boxes] == [0.9, 0.3]
    assert max_conf == pytest.approx(0.9)
    boxes, max_conf = boxes_to_c6(np.zeros((0, 4)), np.zeros(0), np.zeros(0), 0.05)
    assert boxes == [] and max_conf == 0.0


def test_write_outputs_roundtrip(fake_root, tmp_path):
    frames = load_frame_index(fake_root, "val")
    c6 = pd.DataFrame({
        "fire_id": frames["fire_id"], "offset_s": frames["offset_s"].astype(int),
        "label": frames["label"].astype(int),
        "boxes": [[_box(10, 10, 60, 60, 0.7)] if lab else [] for lab in frames["label"]],
        "max_conf": np.where(frames["label"] == 1, 0.7, 0.0).astype(np.float32),
    })
    out6, out5 = write_outputs(c6, frames, tmp_path / "det-x-s0", "val", seed=0)
    contracts.validate_detections(pd.read_parquet(out6))
    preds = pd.read_parquet(out5)
    contracts.validate_preds(preds, frames)
    assert preds["run_id"].unique().tolist() == ["det-x-s0"]
    pos = preds[preds["label"] == 1]
    assert np.allclose(np.stack(pos["p_tiles"].to_numpy())[:, 0], 0.7)
    assert (detections_to_preds(c6, "r", 0)["p_smoke"] == c6["max_conf"]).all()


def test_smoke_test_cli_writes_valid_c6_and_c5(fake_root, tmp_path):
    run = tmp_path / "det-smoke-test"
    main(["--smoke-test", "--data-root", str(fake_root), "--run", str(run)])
    c6 = pd.read_parquet(paths.detections_path(run, "val"))
    contracts.validate_detections(c6)
    assert len(c6) == 20
    contracts.validate_preds(pd.read_parquet(paths.preds_path(run, "val")),
                             load_frame_index(fake_root, "val").iloc[:20])


def test_cli_requires_weights_run_split_without_smoke_test():
    with pytest.raises(SystemExit):
        main([])
