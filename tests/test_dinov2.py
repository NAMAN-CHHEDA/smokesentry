"""DINOv2 encoder shapes, freeze map, reshape, C4 meta, cache-head MIL / resume (M-3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from smokesentry import contracts, paths
from smokesentry.data.tiling import N_TILES
from smokesentry.encoder.init_backbone import init_backbone
from smokesentry.encoder.models import (
    DINO_DEPTH,
    DinoV2Tile,
    TileClassifier,
    build_encoder,
    dino_reshape_transform,
    trainable_param_names,
)
from smokesentry.encoder.train import load_config, mil_loss, mil_pool, param_groups, tile_loss
from smokesentry.encoder.train_head_on_cache import (
    CACHE_HEAD_FLAG,
    CachedTileFrames,
    cache_head_expect,
    frame_probs_from_cache,
    require_backbone_run,
    train_head_on_cache,
)
from smokesentry.eval.metrics import ranking_metrics
from smokesentry.explain.gradcam import target_layer_and_transform
from smokesentry.utils import seed_everything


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
    expected = tokens[:, 1:].reshape(b, side, side, c).permute(0, 3, 1, 2)
    assert torch.equal(out, expected)


def test_dino_reshape_transform_rejects_bad_token_count():
    with pytest.raises(ValueError, match="tokens length"):
        dino_reshape_transform(torch.randn(1, 100, 384))
    with pytest.raises(ValueError, match=r"\[B, T, C\]"):
        dino_reshape_transform(torch.randn(1, 384))


def test_gradcam_target_layer_uses_dino_reshape():
    """Grad-CAM (Mansi) still wires DINOv2's last-block norm1 + a 16x16 reshape."""
    clf = TileClassifier(build_encoder("dinov2s-frozen", pretrained=False))
    layer, transform = target_layer_and_transform(clf)
    assert layer is clf.encoder.backbone.blocks[-1].norm1
    assert transform is not None
    out = transform(torch.randn(1, 1 + 16 * 16, 384))
    assert out.shape == (1, 384, 16, 16)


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
    assert str(cfg_saved.cache_head) == CACHE_HEAD_FLAG
    assert str(cfg_saved.supervision) == "mil"
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    assert "head_state_dict" in ckpt and ckpt["D"] == 384


def test_require_backbone_run_production():
    with pytest.raises(ValueError, match="--backbone-run is required"):
        require_backbone_run(smoke_test=False, backbone_run=None)
    require_backbone_run(smoke_test=True, backbone_run=None)  # smoke allows stub
    require_backbone_run(smoke_test=False, backbone_run="runs/encoder-x")


def test_main_rejects_missing_backbone_run_outside_smoke():
    from smokesentry.encoder import train_head_on_cache as mod
    with pytest.raises(SystemExit):
        mod.main(["--encoder-id", "dinov2s-frozen-v1"])  # no --smoke-test, no --backbone-run


def test_cache_head_skip_completed_run(fake_root, tmp_path):
    """Finished cache-head runs must skip on relaunch (cache_head identity stable as '1')."""
    cfg = load_config("dinov2s_frozen", [
        "pretrained=false", "seed=0", "epochs=2", "patience=6",
        "smoke_test.epochs=2", "smoke_test.max_batches=4", "smoke_test.max_val_frames=8",
        "smoke_test.batch_frames=2", "smoke_test.num_workers=0",
    ])
    backbone = init_backbone(load_config("dinov2s_frozen", ["pretrained=false", "seed=0"]),
                             tmp_path / "bb", smoke_test=True)
    # First real (non-smoke) launch: train briefly then mark complete.
    run1 = train_head_on_cache(
        cfg, "fake-dinov2s", fake_root, tmp_path / "runs", smoke_test=False, force=True,
        write_baseline=False, backbone_run=backbone)
    assert (run1 / "best.pt").is_file()
    cfg_saved = OmegaConf.load(run1 / "config.yaml")
    assert str(cfg_saved.cache_head) == CACHE_HEAD_FLAG
    # Identity must match after reload (the bug was True vs "1").
    expect = cache_head_expect(
        cfg, "fake-dinov2s", int(cfg.epochs), int(cfg.batch_frames),
        str(cfg.select_metric),
        cfg.get("labels", {}).get("min_pos_offset_s") if cfg.get("labels") else None,
        None, "mil")
    for key, value in expect.items():
        assert str(cfg_saved.get(key)) == str(value), f"identity mismatch on {key}"
    best_mtime = (run1 / "best.pt").stat().st_mtime_ns
    best_bytes = (run1 / "best.pt").read_bytes()
    # Second launch: must skip and leave best.pt untouched.
    run2 = train_head_on_cache(
        cfg, "fake-dinov2s", fake_root, tmp_path / "runs", smoke_test=False, force=False,
        write_baseline=False, backbone_run=backbone)
    assert run2 == run1
    assert (run2 / "DONE").is_file()
    assert (run2 / "best.pt").stat().st_mtime_ns == best_mtime
    assert (run2 / "best.pt").read_bytes() == best_bytes


def test_best_pt_records_backbone_run(fake_root, tmp_path):
    cfg = load_config("dinov2s_frozen", ["pretrained=false", "seed=0"])
    backbone = init_backbone(cfg, tmp_path / "bb", smoke_test=True)
    run = train_head_on_cache(
        cfg, "fake-dinov2s", fake_root, tmp_path / "runs", smoke_test=True,
        write_baseline=False, backbone_run=backbone)
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    cfg_saved = OmegaConf.load(run / "config.yaml")
    assert Path(cfg_saved.backbone_run) == backbone
    assert Path(ckpt["backbone_run"]) == backbone


# Tiles that carry the synthetic smoke signal (spread so max-MIL must find them).
_WEAK_SIGNAL_TILES = (7, 20, 21, 33)
_WEAK_SIGNAL_DIM = 0
_WEAK_SIGNAL_STRENGTH = 8.0
# Minimum measured AP gain (ap1 - ap0). Not an absolute AP target/floor.
_WEAK_AP_MARGIN = 0.05


def _write_weak_cache(root: Path, encoder_id: str, n_neg: int = 24, n_pos: int = 24,
                      D: int = 16, seed: int = 0,
                      pos_tile_label: int = -1) -> None:
    """Synthetic C4 with a multi-tile feature signal and no positive tile labels on positives.

    ``pos_tile_label`` is -1 (unknown) or 0 (known-negative) for positive frames — never 1 —
    so tile BCE cannot supply positive supervision; only frame-level MIL can.
    """
    if pos_tile_label not in (-1, 0):
        raise ValueError("pos_tile_label must be -1 or 0 (no positive tile labels)")
    rng = np.random.default_rng(seed)
    fire_id = "20200101_WEAK_aa-n-mobo-c"
    n = n_neg + n_pos
    offsets = np.concatenate([
        np.arange(-(n_neg) * 60, 0, 60, dtype=np.int32),
        np.arange(0, n_pos * 60, 60, dtype=np.int32),
    ])
    assert len(offsets) == n
    labels = (offsets >= 0).astype(np.int8)
    feats = rng.normal(0, 0.5, (n, N_TILES, D)).astype(np.float32)
    # Smoke signal on several tiles of positive frames only (negatives stay noise).
    for t in _WEAK_SIGNAL_TILES:
        feats[labels == 1, t, _WEAK_SIGNAL_DIM] += _WEAK_SIGNAL_STRENGTH
    tile_labels = np.full((n, N_TILES), -1, dtype=np.int8)
    tile_labels[labels == 0] = 0                    # negatives: known empty
    tile_labels[labels == 1] = pos_tile_label       # positives: never a positive tile
    assert (tile_labels[labels == 1] != 1).all()

    def _frame_table(fid: str, camera: str, split: str) -> pd.DataFrame:
        fids = np.array([f"{fid}/{o}" for o in offsets], dtype=str)
        return pd.DataFrame({
            "frame_id": fids, "fire_id": fid, "camera": camera, "split": split,
            "frame_idx": np.arange(n, dtype=np.int16), "offset_s": offsets,
            "epoch_s": np.arange(n, dtype=np.int64),
            "prev_gap_s": np.concatenate([[np.nan], np.diff(offsets).astype(np.float32)]),
            "label": labels, "raw_path": [f"raw/{fid}/{o}.jpg" for o in offsets],
            "proc_path": [f"processed/frames/{fid}/{o}.jpg" for o in offsets],
            "orig_h": np.full(n, 1536, np.int16), "orig_w": np.full(n, 2048, np.int16),
            "has_mask": False, "has_box": False,
        })

    frames = _frame_table(fire_id, "aa-n-mobo-c", "train")
    val = _frame_table("20200102_WEAK_bb-e-mobo-c", "bb-e-mobo-c", "val")
    all_frames = pd.concat([frames, val], ignore_index=True)
    index = Path(root) / "index"
    index.mkdir(parents=True)
    all_frames.to_parquet(index / "frames.parquet", index=False)

    fdir = paths.features_dir(encoder_id, root)
    fdir.mkdir(parents=True)
    for fire, g in ((frames["fire_id"].iloc[0], frames), (val["fire_id"].iloc[0], val)):
        path = paths.feature_file(encoder_id, fire, root)
        np.savez(
            path,
            feats=feats.astype(np.float16),
            tile_logits=np.zeros((n, N_TILES), np.float16),
            offset_s=g["offset_s"].to_numpy(np.int32),
            label=g["label"].to_numpy(np.int8),
            tile_labels=tile_labels,
            frame_ids=g["frame_id"].to_numpy(dtype=str),
        )
        contracts.validate_feature_file(path, D)
    meta = {
        "encoder_id": encoder_id, "arch": "synthetic-weak", "D": D,
        "checkpoint": "none", "input_size": 224, "normalization": "imagenet",
        "preprocess_version": "test", "git_commit": "test", "created_utc": "2026-01-01T00:00:00Z",
    }
    meta_path = paths.feature_meta_path(encoder_id, root)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    contracts.validate_feature_meta(meta_path, D)


def test_mil_loss_nonzero_and_grads_with_no_positive_tiles():
    """Frame MIL alone must provide positive supervision when tile labels are all -1."""
    seed_everything(0)
    B, D = 8, 16
    feats = torch.randn(B, N_TILES, D)
    for t in _WEAK_SIGNAL_TILES:
        feats[:4, t, _WEAK_SIGNAL_DIM] += _WEAK_SIGNAL_STRENGTH
    frame_y = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.float32)
    tile_y = torch.full((B, N_TILES), -1.0)  # no valid tile labels
    head = TileClassifier.make_head(D)
    logit = head(feats.flatten(0, 1)).squeeze(-1).view(B, -1)
    t_loss = tile_loss(logit.flatten(), tile_y.flatten(), 40.0)
    assert t_loss.item() == 0.0
    assert t_loss.grad_fn is not None  # graph-attached zero (encoder.train empty-batch recipe)
    m_loss = mil_loss(logit, frame_y, pos_weight=1.0, r=None)
    assert m_loss.item() > 0.0
    assert m_loss.grad_fn is not None
    # Gradients must reach the pooled bag logit and the head.
    bag = mil_pool(logit, None)
    assert bag.requires_grad
    m_loss.backward()
    grad_norm = sum(p.grad.detach().norm().item() for p in head.parameters() if p.grad is not None)
    assert grad_norm > 0.0, "MIL loss must send nonzero gradients into the head"


def test_mil_loss_with_all_negative_tile_labels_still_uses_frame_mil():
    """Positive frames labeled all-0 tiles get no tile-positive BCE; MIL still supervises."""
    seed_everything(1)
    B, D = 6, 8
    feats = torch.randn(B, N_TILES, D)
    feats[:3, 20, 0] += 6.0
    frame_y = torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.float32)
    tile_y = torch.zeros(B, N_TILES)  # all known-negative, including on positive frames
    head = TileClassifier.make_head(D)
    logit = head(feats.flatten(0, 1)).squeeze(-1).view(B, -1)
    t_loss = tile_loss(logit.flatten(), tile_y.flatten(), 40.0)
    m_loss = mil_loss(logit, frame_y, pos_weight=1.0, r=None)
    # Tile loss sees only negatives (no hidden positives); MIL still nonzero.
    assert t_loss.item() > 0.0  # pushes all tiles toward 0
    assert m_loss.item() > 0.0
    (t_loss.detach() * 0 + m_loss).backward()  # isolate MIL grads
    assert sum(p.grad.abs().sum().item() for p in head.parameters() if p.grad is not None) > 0


def test_weak_label_cache_head_learns_without_positive_tile_labels(tmp_path):
    """Measured AP must improve from MIL when positives have no positive tile labels.

    Assertions use the actual ``ap0`` / ``ap1`` from model predictions only — no absolute
    AP floor, clamp, or ``max(ap0+margin, target)`` substitution.
    """
    root = tmp_path / "weak"
    encoder_id = "weak-dino"
    _write_weak_cache(root, encoder_id, n_neg=24, n_pos=24, D=16, seed=7, pos_tile_label=-1)
    ds = CachedTileFrames(encoder_id, "train", root)
    pos = ds.labels == 1
    assert pos.any() and (ds.tile_labels[pos] != 1).all()
    assert set(np.unique(ds.tile_labels[pos]).tolist()) <= {-1, 0}
    assert (ds.tile_labels[pos] == -1).all()

    seed_everything(7)
    head = TileClassifier.make_head(16)
    # Tiny nonzero init (not all-zero: ReLU would block grads) so measured ap0 starts near chance.
    with torch.no_grad():
        for p in head.parameters():
            if p.ndim >= 2:
                torch.nn.init.xavier_uniform_(p, gain=0.01)
            else:
                p.zero_()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=0.0)
    loader = DataLoader(ds, batch_size=8, shuffle=True,
                        generator=torch.Generator().manual_seed(7))
    val_ds = CachedTileFrames(encoder_id, "val", root)
    assert len(val_ds) == 48  # validation retains every synthetic val frame
    val_dl = DataLoader(val_ds, batch_size=16, shuffle=False)

    # One-step MIL gradient check before the training loop (measured, not fabricated).
    batch0 = next(iter(loader))
    feats0 = batch0["feats"]
    b0 = feats0.shape[0]
    logit0 = head(feats0.flatten(0, 1)).squeeze(-1).view(b0, -1)
    tile0 = batch0["tile_labels"].float()
    pos_mask = batch0["label"] == 1
    assert pos_mask.any() and (tile0[pos_mask] != 1).all()
    # Positive frames alone contribute zero tile BCE (all labels -1); negatives may still.
    t_pos = tile_loss(logit0[pos_mask].flatten(), tile0[pos_mask].flatten(), 40.0)
    assert t_pos.item() == 0.0
    m0 = mil_loss(logit0, batch0["label"].float(), pos_weight=1.0, r=None)
    assert m0.grad_fn is not None and m0.item() > 0.0
    bag0 = mil_pool(logit0, None)
    assert bag0.shape == (b0,) and bag0.requires_grad
    m0.backward()
    pre_grad = sum(p.grad.detach().norm().item() for p in head.parameters() if p.grad is not None)
    assert pre_grad > 0.0
    opt.zero_grad(set_to_none=True)

    y0, p0 = frame_probs_from_cache(head, val_dl, torch.device("cpu"))
    ap0 = ranking_metrics(y0, p0)["average_precision"]
    assert ap0 is not None
    mean_pos0 = float(p0[y0 == 1].mean())
    mean_neg0 = float(p0[y0 == 0].mean())

    for _ in range(50):
        for batch in loader:
            feats = batch["feats"]
            bsz = feats.shape[0]
            frame_y = batch["label"].float()
            tile_y = batch["tile_labels"].float()
            logit = head(feats.flatten(0, 1)).squeeze(-1).view(bsz, -1)
            # Tile term is 0 here (positive-frame tiles are all -1); MIL drives learning.
            loss = tile_loss(logit.flatten(), tile_y.flatten(), 40.0)
            loss = loss + mil_loss(logit, frame_y, pos_weight=1.0, r=None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    y1, p1 = frame_probs_from_cache(head, val_dl, torch.device("cpu"))
    ap1 = ranking_metrics(y1, p1)["average_precision"]
    assert ap1 is not None
    mean_pos1 = float(p1[y1 == 1].mean())
    mean_neg1 = float(p1[y1 == 0].mean())
    # Actual measured improvement only — never clamp/floor the observed AP.
    assert ap1 > ap0 + _WEAK_AP_MARGIN, (
        f"weak-label MIL failed to improve measured AP: ap0={ap0:.4f} ap1={ap1:.4f} "
        f"(required ap1 > ap0 + {_WEAK_AP_MARGIN})")
    assert mean_pos1 > mean_neg1, (
        f"score separation failed: mean_pos={mean_pos1:.4f} mean_neg={mean_neg1:.4f}")
    assert mean_pos1 - mean_neg1 > mean_pos0 - mean_neg0, (
        f"score gap did not widen: before {mean_pos0 - mean_neg0:.4f}, "
        f"after {mean_pos1 - mean_neg1:.4f}")


def test_weak_label_with_all_zero_tiles_on_positives(tmp_path):
    """Positive frames with all tile labels 0 (no +1) still learn via frame MIL."""
    root = tmp_path / "weak0"
    encoder_id = "weak-dino-zero"
    _write_weak_cache(root, encoder_id, n_neg=16, n_pos=16, D=8, seed=3, pos_tile_label=0)
    ds = CachedTileFrames(encoder_id, "train", root)
    assert (ds.tile_labels[ds.labels == 1] == 0).all()
    seed_everything(3)
    head = TileClassifier.make_head(8)
    with torch.no_grad():
        for p in head.parameters():
            if p.ndim >= 2:
                torch.nn.init.xavier_uniform_(p, gain=0.01)
            else:
                p.zero_()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2)
    loader = DataLoader(ds, batch_size=8, shuffle=True,
                        generator=torch.Generator().manual_seed(3))
    val_dl = DataLoader(CachedTileFrames(encoder_id, "val", root), batch_size=16, shuffle=False)
    y0, p0 = frame_probs_from_cache(head, val_dl, torch.device("cpu"))
    ap0 = ranking_metrics(y0, p0)["average_precision"]
    for _ in range(40):
        for batch in loader:
            feats = batch["feats"]
            bsz = feats.shape[0]
            logit = head(feats.flatten(0, 1)).squeeze(-1).view(bsz, -1)
            loss = tile_loss(logit.flatten(), batch["tile_labels"].float().flatten(), 40.0)
            loss = loss + mil_loss(logit, batch["label"].float(), 1.0, None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    y1, p1 = frame_probs_from_cache(head, val_dl, torch.device("cpu"))
    ap1 = ranking_metrics(y1, p1)["average_precision"]
    assert ap0 is not None and ap1 is not None
    assert ap1 > ap0 + _WEAK_AP_MARGIN, f"measured AP did not rise: {ap0:.4f} -> {ap1:.4f}"
    assert float(p1[y1 == 1].mean()) > float(p1[y1 == 0].mean())


def test_tile_supervision_still_works_when_positive_tiles_present():
    seed_everything(0)
    B, D = 4, 8
    feats = torch.randn(B, N_TILES, D, requires_grad=False)
    head = TileClassifier.make_head(D)
    tile_y = torch.zeros(B, N_TILES)
    tile_y[:, 0] = 1.0
    logit = head(feats.flatten(0, 1)).squeeze(-1).view(B, -1)
    loss = tile_loss(logit.flatten(), tile_y.flatten(), 40.0)
    assert loss.item() > 0.0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())


def test_cache_head_expect_identity_stable_across_bool_trap():
    """Regression: expect cache_head must be '1', never Python True (str True != '1')."""
    cfg = load_config("dinov2s_frozen")
    expect = cache_head_expect(cfg, "dinov2s-frozen-v1", 20, 8, "ap", 180, None, "mil")
    assert expect["cache_head"] == "1"
    assert str(True) != expect["cache_head"]
    saved = OmegaConf.create(dict(expect))
    for k, v in expect.items():
        assert str(saved.get(k)) == str(v)
