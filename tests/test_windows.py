import numpy as np
import pytest
import torch

from smokesentry import paths
from smokesentry.temporal.windows import TemporalWindowDataset, fire_files_for_split

OFFSETS = [-120, -60, 60, 120, 180]  # frame 0 s is missing -> a 2-minute gap before +60


@pytest.fixture
def fire_file(tmp_path):
    n, D = len(OFFSETS), 8
    feats = np.zeros((n, 45, D), np.float16)
    feats[:, :, 0] = np.arange(n)[:, None]  # feature 0 encodes the frame index
    path = tmp_path / "20200101_TOY_aa-n-mobo-c.npz"
    off = np.array(OFFSETS, np.int32)
    np.savez(path, feats=feats, offset_s=off, label=(off >= 0).astype(np.int8),
             tile_labels=np.zeros((n, 45), np.int8),
             tile_logits=np.zeros((n, 45), np.float16),
             frame_ids=np.array([f"{path.stem}/{o}" for o in OFFSETS]))
    return path


def test_padding(fire_file):
    ds = TemporalWindowDataset([fire_file], T=3)
    item = ds[0]
    assert item["x"].shape == (3, 45, 8)
    assert item["pad"].tolist() == [True, True, False]
    assert torch.all(item["x"][:, :, 0] == 0)  # first frame repeated at the front
    assert item["dt"].tolist() == [1.0, 1.0, 1.0]
    item = ds[1]
    assert item["pad"].tolist() == [True, False, False]
    assert item["dt"].tolist() == [1.0, 1.0, 1.0]  # 60 s gap = 1 minute


def test_dt_with_dropped_frame(fire_file):
    ds = TemporalWindowDataset([fire_file], T=3)
    item = ds[2]  # window offsets -120, -60, +60
    assert item["offset_s"] == 60 and item["y"] == 1
    assert item["pad"].tolist() == [False, False, False]
    assert item["dt"].tolist() == pytest.approx([1.0, 1.0, 2.0])


def test_dt_clip(fire_file):
    ds = TemporalWindowDataset([fire_file], T=3, dt_clip=1.5)
    assert ds[2]["dt"].max().item() == pytest.approx(1.5)


@pytest.mark.parametrize("T", [1, 2, 4, 8])
def test_causality(fire_file, T):
    ds = TemporalWindowDataset([fire_file], T=T)
    for i in range(len(ds)):
        item = ds[i]
        frame_idx = item["x"][:, 0, 0].numpy().astype(int)
        window_offsets = np.array(OFFSETS)[frame_idx]
        assert window_offsets.max() == item["offset_s"]       # never a later frame
        assert (np.diff(window_offsets) >= 0).all()           # time order
        assert frame_idx[-1] == i                             # ends at the current frame


def test_windows_on_fake_cache(fake_root):
    files = fire_files_for_split("fake-mnv3l", "train", fake_root)
    assert [f.parent for f in files] == [paths.features_dir("fake-mnv3l", fake_root)] * 2
    ds = TemporalWindowDataset(files, T=4)
    assert len(ds) == 36 and ds.feature_dim == 960
    item = ds[17]
    assert item["x"].shape == (4, 45, 960) and item["y_tiles"].shape == (45,)
