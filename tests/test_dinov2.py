"""DINOv2 encoder shapes, freeze map, reshape transform, C4 meta, and cache-head smoke (M-3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from smokesentry import contracts, paths
from smokesentry.encoder.init_backbone import init_backbone
from smokesentry.encoder.models import (
    DINO_DEPTH,
    DinoV2Tile,
    TileClassifier,
    build_encoder,
    dino_reshape_transform,
    trainable_param_names,
)
from smokesentry.encoder.train import load_config, param_groups
from smokesentry.encoder.train_head_on_cache import train_head_on_cache
from smokesentry.explain.gradcam import target_layer_and_transform


def test_dinov2_output_shape_offline():
    enc = DinoV2Tile(unfreeze_last=0, pretrained=False).eval()
    with torch.no_grad():
        emb = enc(torch.randn(2, 3, 224, 224))
        f, logit = TileClassifier(enc).eval()(torch.randn(3, 3, 224, 224))
    assert emb.shape == (2, 384) and f.shape == (3, 384) and logit.shape == (3,)
    assert DinoV2Tile.D == 384


def test_build_encoder_dinov2_names():
    frozen = build_encoder("dinov2s-frozen", pretrained=False)
    ft = build_encoder("dinov2s-ft4", pretrained=False)
    assert isinstance(frozen, DinoV2Tile) and isinstance(ft, DinoV2Tile)
    assert len(frozen.backbone.blocks) == DINO_DEPTH == len(ft.backbone.blocks)


def test_dinov2_frozen_mode_param_requires_grad():
    clf = TileClassifier(build_encoder("dinov2s-frozen", pretrained=False))
    trainable = trainable_param_names(clf)
    assert trainable, "head must be trainable"
    assert all(n.startswith("head.") for n in trainable)
    for name, p in clf.encoder.named_parameters():
        assert not p.requires_grad, f"backbone {name} should be frozen"


def test_dinov2_ft4_unfreezes_last_four_blocks_and_norm():
    clf = TileClassifier(build_encoder("dinov2s-ft4", pretrained=False))
    # Parameter-name map (offline stub mirrors hub dinov2_vits14):
    #   encoder.backbone.blocks.{0..11}.*  — transformer blocks
    #   encoder.backbone.norm.*            — final LayerNorm
    trainable = trainable_param_names(clf)
    head = [n for n in trainable if n.startswith("head.")]
    backbone = [n for n in trainable if n.startswith("encoder.")]
    assert head, "head must be trainable"
    assert backbone, "last blocks + norm must be trainable"

    for i in range(DINO_DEPTH - 4):
        for name, p in clf.encoder.backbone.blocks[i].named_parameters():
            assert not p.requires_grad, f"early block {i}.{name} must stay frozen"
    for i in range(DINO_DEPTH - 4, DINO_DEPTH):
        for name, p in clf.encoder.backbone.blocks[i].named_parameters():
            assert p.requires_grad, f"block {i}.{name} must be trainable"
    for name, p in clf.encoder.backbone.norm.named_parameters():
        assert p.requires_grad, f"final norm.{name} must be trainable"
    # Patch embed / cls stay frozen
    assert not clf.encoder.backbone.cls_token.requires_grad
    for p in clf.encoder.backbone.patch_embed.parameters():
        assert not p.requires_grad


def test_dinov2_ft_config_drives_param_groups():
    cfg = load_config("dinov2s_ft", ["pretrained=false"])
    clf = TileClassifier(build_encoder(cfg.name, pretrained=False))
    groups = param_groups(clf, cfg)
    names = {g["name"] for g in groups}
    assert names == {"head", "backbone"}
    assert groups[0]["lr"] == pytest.approx(1e-3)
    assert groups[1]["lr"] == pytest.approx(1e-5)


def test_dinov2_frozen_config_skips_backbone_group():
    cfg = load_config("dinov2s_frozen", ["pretrained=false"])
    assert cfg.lr_backbone is None
    clf = TileClassifier(build_encoder(cfg.name, pretrained=False))
    groups = param_groups(clf, cfg)
    assert [g["name"] for g in groups] == ["head"]
    assert all(not p.requires_grad for p in clf.encoder.parameters())


def test_dino_reshape_transform_16x16():
    b, c, side = 2, 384, 16
    tokens = torch.randn(b, 1 + side * side, c)
    tokens[:, 0] = 7.0  # CLS — must be dropped
    out = dino_reshape_transform(tokens)
    assert out.shape == (b, c, side, side)
    # Channel-first: patch (r,c) lands at out[:, :, r, c]
    expected = tokens[:, 1:].reshape(b, side, side, c).permute(0, 3, 1, 2)
    assert torch.equal(out, expected)


def test_dino_reshape_transform_rejects_bad_token_count():
    with pytest.raises(ValueError, match="tokens length"):
        dino_reshape_transform(torch.randn(1, 100, 384))
    with pytest.raises(ValueError, match=r"\[B, T, C\]"):
        dino_reshape_transform(torch.randn(1, 384))


def test_gradcam_target_layer_uses_dino_reshape():
    clf = TileClassifier(build_encoder("dinov2s-frozen", pretrained=False))
    layer, transform = target_layer_and_transform(clf)
    assert layer is clf.encoder.backbone.blocks[-1].norm1
    assert transform is dino_reshape_transform


def test_fake_dinov2s_cache_shape_dtype_meta(fake_root):
    encoder_id = "fake-dinov2s"
    meta_path = paths.feature_meta_path(encoder_id, fake_root)
    meta = contracts.validate_feature_meta(meta_path, 384)
    assert meta["D"] == 384
    assert meta["input_size"] == 224
    assert meta["normalization"] == "imagenet"
    assert meta["encoder_id"] == encoder_id
    assert "git_commit" in meta and "arch" in meta
    fire = next(paths.features_dir(encoder_id, fake_root).glob("*.npz"))
    contracts.validate_feature_file(fire, 384)
    with np.load(fire) as z:
        assert z["feats"].shape[1:] == (45, 384)
        assert z["feats"].dtype == np.float16


def test_init_backbone_smoke_writes_checkpoint(tmp_path):
    cfg = load_config("dinov2s_frozen", ["pretrained=false", "seed=0"])
    run = init_backbone(cfg, tmp_path, smoke_test=True)
    assert (run / "best.pt").is_file() and (run / "config.yaml").is_file()
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    assert "state_dict" in ckpt and ckpt.get("init_backbone_only") is True


def test_train_head_on_cache_smoke(fake_root, tmp_path):
    cfg = load_config("dinov2s_frozen", ["pretrained=false", "seed=0"])
    run = train_head_on_cache(cfg, "fake-dinov2s", fake_root, tmp_path, smoke_test=True)
    assert (run / "best.pt").is_file()
    assert (run / "config.yaml").is_file()
    assert (run / "train_log.csv").is_file()
    assert (run / "preds_val.parquet").is_file()
    log = pd.read_csv(run / "train_log.csv")
    assert {"train_loss", "val_ap", "val_f1"} <= set(log.columns)
    assert len(log) >= 1
    cfg_saved = OmegaConf.load(run / "config.yaml")
    assert cfg_saved.encoder_id == "fake-dinov2s"
    assert int(cfg_saved.D) == 384
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    assert "head_state_dict" in ckpt and ckpt["D"] == 384
