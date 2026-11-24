"""Task S-5: stitching, C7 heatmaps, frame selection and the pointing table."""

from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from smokesentry import contracts
from smokesentry.data.tiling import IMG_H, IMG_W, N_TILES, TILE, tile_origin
from smokesentry.explain.gradcam import select_frames, xai_run_id
from smokesentry.explain.pointing import pointing_hit, write_baseline_csv, write_pointing_csv
from smokesentry.explain.pointing_table import main as table_main
from smokesentry.explain.pointing_table import pointing_table, to_markdown
from smokesentry.explain.stitch import stitch, write_heatmap


def test_stitch_weights_tiles_by_smoke_probability():
    maps = np.ones((N_TILES, TILE, TILE), np.float32)
    probs = np.zeros(N_TILES, np.float32)
    probs[30] = 1.0
    heat = stitch(maps, probs)
    assert heat.shape == (IMG_H, IMG_W) and heat.dtype == np.uint8
    y, x = tile_origin(30)
    # Peak sits inside tile 30 and is the only tile with weight: pointing hits a box on it.
    assert pointing_hit(heat, [[x, y, x + TILE - 1, y + TILE - 1]])
    assert heat[:tile_origin(9)[0], :].max() == 0        # first tile row has no weight


def test_c7_heatmap_written_by_stitch_passes_validator(tmp_path):
    heat = stitch(np.random.default_rng(0).random((N_TILES, TILE, TILE), np.float32),
                  np.full(N_TILES, 0.5, np.float32))
    out = write_heatmap(heat, tmp_path / "xai-x", "F", 120)
    contracts.validate_heatmap(out)
    assert cv2.imread(str(out), cv2.IMREAD_GRAYSCALE).shape == (IMG_H, IMG_W)


def _frames():
    return pd.DataFrame({"fire_id": ["A", "A", "A", "B"], "offset_s": [-60, 0, 60, 0],
                         "label": [0, 1, 1, 1]})


def test_select_frames_check_split_keeps_boxed_frames_only():
    boxes = pd.DataFrame({"fire_id": ["A"], "offset_s": [60]})
    out = select_frames(_frames(), boxes, "check")
    assert list(zip(out["fire_id"], out["offset_s"], strict=True)) == [("A", 60)]
    assert len(select_frames(_frames(), boxes, "check", all_frames=True)) == 4


def test_select_frames_demo_fires_are_not_dropped_by_boxes():
    # Demo fires come from test and have no boxes; the old filter removed all of them.
    boxes = pd.DataFrame({"fire_id": ["CHECKFIRE"], "offset_s": [0]})
    out = select_frames(_frames(), boxes, "test", fires=["A"])
    assert out["offset_s"].tolist() == [-60, 0, 60]
    assert len(select_frames(_frames(), boxes, "test", positives_only=True, limit=2)) == 2


def test_xai_run_id_never_shares_a_folder_between_methods():
    cfg = SimpleNamespace(name="mnv3l-v2", seed=0)
    assert xai_run_id("gradcam", cfg, "xai-demo", 2) == "xai-demo-gradcam"
    assert xai_run_id("gradcampp", cfg, "xai-demo", 2) == "xai-demo-gradcampp"
    assert xai_run_id("gradcam", cfg, "xai-demo", 1) == "xai-demo"
    assert xai_run_id("gradcam", cfg, None, 2).startswith("xai-gradcam-mnv3l-v2-s0-")


def _run(tmp_path, method, hits, shares):
    run = tmp_path / f"xai-{method}"
    frames = [("F1", 0), ("F1", 60), ("F2", 0), ("F2", 60)]
    write_pointing_csv([{"fire_id": f, "offset_s": o, "method": method, "hit": bool(h)}
                        for (f, o), h in zip(frames, hits, strict=True)], run)
    write_baseline_csv([{"fire_id": f, "offset_s": o, "box_share": s}
                        for (f, o), s in zip(frames, shares, strict=True)], run)
    return run


def test_pointing_table_rates_and_random_row(tmp_path):
    shares = [0.01, 0.02, 0.03, 0.02]
    runs = [_run(tmp_path, "gradcam", [1, 0, 0, 1], shares),
            _run(tmp_path, "gradcampp", [0, 0, 0, 1], shares)]
    t = pointing_table(runs).set_index("method")
    assert t.loc["gradcam", "hit_rate"] == pytest.approx(0.5)
    assert t.loc["gradcampp", "hits"] == 1 and t.loc["gradcampp", "frames"] == 4
    assert t.loc["random", "hit_rate"] == pytest.approx(0.02)
    assert t.loc["gradcam", "times_random"] == pytest.approx(25.0)
    md = to_markdown(t.reset_index())
    assert md.startswith("| method |") and "random" in md


def test_pointing_table_rejects_duplicate_frames(tmp_path):
    run = _run(tmp_path, "gradcam", [1, 0, 0, 1], [0.1] * 4)
    with pytest.raises(ValueError):
        pointing_table([run, run])


def test_pointing_table_smoke_test(capsys, tmp_path):
    table_main(["--smoke-test", "--out", str(tmp_path / "t")])
    assert (tmp_path / "t" / "pointing_table.md").is_file()
    assert "gradcampp" in capsys.readouterr().out
