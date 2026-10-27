from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from smokesentry import contracts, paths
from smokesentry.data.build_index import build_index, parse_frame
from smokesentry.data.datasets import FrameDataset
from smokesentry.data.preprocess import preprocess_file, preprocess_image
from smokesentry.data.tile_labels import (
    build_tile_labels,
    mask_to_processed,
    rasterize_boxes,
    tile_labels_from_mask,
    tile_smoke_counts,
)
from smokesentry.data.tiling import IMG_H, IMG_W, tile_origin


def test_parse_frame_doc_example():
    rec = parse_frame(Path("20160604_FIRE_rm-n-mobo-c/1465063980_-01620.jpg"))
    assert rec == {"fire_id": "20160604_FIRE_rm-n-mobo-c", "camera": "rm-n-mobo-c",
                   "epoch_s": 1465063980, "offset_s": -1620}
    assert parse_frame(Path("20170708_Whittier_syp-n-mobo-c/1499546400_+00060.jpg"))[
        "offset_s"] == 60
    with pytest.raises(ValueError, match="Unexpected FIgLib filename"):
        parse_frame(Path("x/clip.mp4"))
    encoded = parse_frame(Path("20250801_BernardoFire_bl-n-mobo-c/1754081774_%%2B02400.jpg"))
    assert encoded["offset_s"] == 2400 and encoded["epoch_s"] == 1754081774


def test_build_index_skips_unreadable_jpeg(tmp_path):
    fire = tmp_path / "raw" / "figlib" / "20160604_FIRE_rm-n-mobo-c"
    fire.mkdir(parents=True)
    img = np.zeros((48, 64, 3), np.uint8)
    cv2.imwrite(str(fire / "1465063980_+00000.jpg"), img)
    (fire / "1465064040_+00060.jpg").write_bytes(b"not a jpeg")
    split_csv = tmp_path / "split.csv"
    split_csv.write_text("fire_id,split\n20160604_FIRE_rm-n-mobo-c,train\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="skipped 1"):
        df = build_index(tmp_path / "raw" / "figlib", split_csv)
    assert list(df["offset_s"]) == [0]


def test_build_index_keeps_plain_name_when_offset_is_duplicated(tmp_path):
    fire = tmp_path / "raw" / "figlib" / "20250801_BernardoFire_bl-n-mobo-c"
    fire.mkdir(parents=True)
    img = np.zeros((8, 8, 3), np.uint8)
    cv2.imwrite(str(fire / "1754084234_+00060.jpg"), img)
    cv2.imwrite(str(fire / "1754084114_%%2B00060.jpg"), img)
    split_csv = tmp_path / "split.csv"
    split_csv.write_text(
        "fire_id,split\n20250801_BernardoFire_bl-n-mobo-c,test2\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="duplicate"):
        df = build_index(tmp_path / "raw" / "figlib", split_csv)
    assert len(df) == 1
    assert df.iloc[0]["raw_path"].endswith("_+00060.jpg")


def test_build_index_on_tiny_raw_tree(tmp_path):
    fire = tmp_path / "raw" / "figlib" / "20160604_FIRE_rm-n-mobo-c"
    fire.mkdir(parents=True)
    img = np.zeros((48, 64, 3), np.uint8)
    for off in (-120, -60, 60, 0):  # written out of order on purpose
        cv2.imwrite(str(fire / f"{1465063980 + off}_{off:+06d}.jpg"), img)
    split_csv = tmp_path / "split.csv"
    split_csv.write_text("fire_id,split\n20160604_FIRE_rm-n-mobo-c,train\n")
    df = build_index(tmp_path / "raw" / "figlib", split_csv)
    contracts.validate_frame_index(df)
    assert df["offset_s"].tolist() == [-120, -60, 0, 60]
    assert df["label"].tolist() == [0, 0, 1, 1]
    assert (df["orig_h"] == 48).all() and (df["orig_w"] == 64).all()
    assert df["raw_path"].iloc[0] == "raw/figlib/20160604_FIRE_rm-n-mobo-c/1465063860_-00120.jpg"
    assert df["proc_path"].iloc[0] == "processed/frames/20160604_FIRE_rm-n-mobo-c/-120.jpg"


def test_preprocess_resizes_and_crops(tmp_path):
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 255, (1536, 2048, 3), dtype=np.uint8)
    raw[:400] = 255  # sky band: mostly cropped away
    out = preprocess_image(raw)
    assert out.shape == (IMG_H, IMG_W, 3)
    full = cv2.resize(raw, (1856, 1392), interpolation=cv2.INTER_AREA)
    assert np.array_equal(out, full[352:])
    src, dst = tmp_path / "raw.jpg", tmp_path / "proc" / "0.jpg"
    cv2.imwrite(str(src), raw)
    assert preprocess_file((str(src), str(dst), False)) == "done"
    assert cv2.imread(str(dst)).shape == (IMG_H, IMG_W, 3)
    assert preprocess_file((str(src), str(dst), False)) == "skipped"


def test_tile_smoke_counts_and_threshold():
    mask = np.zeros((IMG_H, IMG_W), np.uint8)
    y, x = tile_origin(22)
    mask[y + 50:y + 70, x + 50:x + 63] = 1  # 260 px, only in tile 22
    y, x = tile_origin(0)
    mask[y:y + 10, x:x + 25] = 1           # 250 px: not > 250
    counts = tile_smoke_counts(mask)
    assert counts[22] == 260 and counts[0] == 250 and counts.sum() == 510
    labels = tile_labels_from_mask(mask)
    assert labels.dtype == np.int8 and labels[22] == 1 and labels.sum() == 1
    # a blob in the 20-px overlap between tiles 0 and 1 counts for both
    mask[:] = 0
    mask[100:120, 204:224] = 1  # 400 px
    counts = tile_smoke_counts(mask)
    assert counts[0] == 400 and counts[1] == 400


def test_mask_resize_crop_and_box_fallback():
    raw = rasterize_boxes([[0, 1536 - 300, 400, 1535]], 1536, 2048)  # bottom-left box
    proc = mask_to_processed(raw)
    assert proc.shape == (IMG_H, IMG_W)
    assert proc[-1, 0] == 1 and proc[0, 0] == 0
    frames = pd.DataFrame({"frame_id": ["f/-60", "f/0", "f/60"], "label": [0, 1, 1],
                           "orig_h": 1536, "orig_w": 2048})
    c3 = build_tile_labels(frames, {"f/0": {"boxes": [[0, 1236, 400, 1535]]}})
    assert c3["source"].tolist() == [0, 2, 3]
    assert (c3["labels"][0] == 0).all() and (c3["labels"][2] == -1).all()
    assert c3["labels"][1][36] == 1  # bottom-left tile (row 4, col 0)


def test_frame_dataset(fake_root):
    ds = FrameDataset(fake_root, split="train", known_tiles_only=True)
    assert len(ds) == 36
    item = ds[len(ds) - 1]  # last frame of a train fire is positive
    assert item["tiles"].shape == (45, 3, 224, 224)
    assert item["tile_labels"].shape == (45,) and item["label"] == 1
    assert item["tile_labels"][[20, 21]].tolist() == [1, 1]
    aug = {"hflip_p": 0.5, "color_jitter": [0.2, 0.2, 0.2, 0.02], "blur_kernel": 3, "blur_p": 0.2}
    ds_aug = FrameDataset(fake_root, split="train", augment=aug, max_frames=1)
    assert ds_aug[0]["tiles"].shape == (45, 3, 224, 224)
    val_known = FrameDataset(fake_root, split="val", known_tiles_only=True)
    assert len(val_known) > 0 and (val_known.frames["label"] == 0).all()  # only negatives


def test_c1_from_fake_paths_resolve(fake_root):
    frames = pd.read_parquet(paths.frame_index_path(fake_root))
    assert paths.resolve(frames["proc_path"].iloc[0], fake_root).is_file()
