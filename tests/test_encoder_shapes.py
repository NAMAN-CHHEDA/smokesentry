import time

import numpy as np
import pandas as pd
import pytest
import torch

from smokesentry import contracts, paths
from smokesentry.encoder.extract_features import extract, write_baseline_preds
from smokesentry.encoder.init_backbone import init_backbone
from smokesentry.encoder.models import MobileNetV3Tile, TileClassifier, build_encoder
from smokesentry.encoder.train import load_config, train, warmup_cosine


def test_mobilenet_shapes():
    enc = MobileNetV3Tile(pretrained=False).eval()
    with torch.no_grad():
        emb = enc(torch.randn(2, 3, 224, 224))
        f, logit = TileClassifier(enc).eval()(torch.randn(3, 3, 224, 224))
    assert emb.shape == (2, 960) and f.shape == (3, 960) and logit.shape == (3,)


def test_build_encoder_unknown():
    with pytest.raises(ValueError, match="Unknown encoder"):
        build_encoder("resnet34")


def test_warmup_cosine():
    assert warmup_cosine(0, 4, 20) == pytest.approx(0.25)
    assert warmup_cosine(3, 4, 20) == pytest.approx(1.0)
    assert warmup_cosine(4, 4, 20) == pytest.approx(1.0)
    assert warmup_cosine(20, 4, 20) == pytest.approx(0.0)


@pytest.fixture(scope="module")
def encoder_run(fake_root, tmp_path_factory):
    cfg = load_config("mnv3l", ["pretrained=false"])
    t = time.perf_counter()
    run = train(cfg, fake_root, tmp_path_factory.mktemp("runs"), smoke_test=True)
    return run, time.perf_counter() - t


def test_encoder_smoke_train_under_60s(encoder_run):
    run, seconds = encoder_run
    assert seconds < 60, f"smoke-test train took {seconds:.1f}s"
    assert (run / "best.pt").is_file() and (run / "config.yaml").is_file()
    log = pd.read_csv(run / "train_log.csv")
    assert len(log) == 1 and {"train_loss", "val_f1"} <= set(log.columns)


def test_extract_features_writes_valid_c4(encoder_run, fake_root, tmp_path):
    run, _ = encoder_run
    # a separate encoder_id, so the shared fake caches are untouched
    files = extract(run, "test-mnv3l", ["test"], fake_root, max_fires=1, batch_frames=6)
    assert len(files) == 1
    contracts.validate_feature_file(files[0], 960)
    contracts.validate_feature_meta(paths.feature_meta_path("test-mnv3l", fake_root), 960)


def test_baseline_preds_from_fake_cache(fake_root, tmp_path):
    out = write_baseline_preds(tmp_path / "base", "fake-dinov2s", "val", "encoder-x-s0", 0,
                               fake_root)
    frames = pd.read_parquet(paths.frame_index_path(fake_root))
    contracts.validate_preds(pd.read_parquet(out), frames[frames["split"] == "val"])


def test_dinov2_init_and_extract_c4(fake_root, tmp_path):
    """Offline DINOv2 init + extract: valid [N, 45, 384] float16 C4 + meta (no hub download)."""
    cfg = load_config("dinov2s_frozen", ["pretrained=false", "seed=0"])
    run = init_backbone(cfg, tmp_path / "runs", smoke_test=True)
    files = extract(run, "test-dinov2s-frozen", ["test"], fake_root, max_fires=1, batch_frames=2)
    assert len(files) == 1
    contracts.validate_feature_file(files[0], 384)
    meta = contracts.validate_feature_meta(
        paths.feature_meta_path("test-dinov2s-frozen", fake_root), 384)
    assert meta["D"] == 384 and meta["input_size"] == 224
    assert meta["normalization"] == "imagenet"
    assert meta["encoder_id"] == "test-dinov2s-frozen"
    assert meta["arch"] == "dinov2_vits14"
    assert "git_commit" in meta
    with np.load(files[0]) as z:
        assert z["feats"].dtype == np.float16 and z["feats"].shape[1:] == (45, 384)
