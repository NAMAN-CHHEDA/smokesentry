"""Task S-5: Grad-CAM can load a real (hub-format) DINOv2 encoder run via timm."""

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from smokesentry.data.tiling import TILE
from smokesentry.encoder.models import DINO_PATCH, TileClassifier
from smokesentry.explain.gradcam import tile_cams
from smokesentry.explain.load_run import (
    PREFIX,
    adapt_dino_state_dict,
    build_dino_classifier,
    load_explain_run,
    resample_pos_embed,
    timm_dinov2_vits14,
)

GRID = TILE // DINO_PATCH   # 16


def _hub_format_run(tmp_path, seed=0):
    """A run folder whose best.pt looks like a hub-trained DINOv2 TileClassifier: 518 px
    (37 x 37) position grid plus the hub's mask_token, under encoder.backbone.*."""
    torch.manual_seed(seed)
    big = timm_dinov2_vits14(518)
    head = TileClassifier.make_head(384)
    state = {PREFIX + k: v for k, v in big.state_dict().items()}
    state[PREFIX + "mask_token"] = torch.zeros(1, 384)
    state.update({"head." + k: v for k, v in head.state_dict().items()})
    run = tmp_path / "encoder-dinov2s-frozen-s0-20261117"
    run.mkdir()
    torch.save({"state_dict": state, "epoch": 4}, run / "best.pt")
    OmegaConf.save(OmegaConf.create({"name": "dinov2s-frozen", "seed": 0}), run / "config.yaml")
    return run, big, head


def test_resample_matches_dinov2_interpolation():
    pos = torch.randn(1, 1 + 37 * 37, 384)
    out = resample_pos_embed(pos, GRID)
    assert out.shape == (1, 1 + GRID * GRID, 384)
    assert torch.equal(out[:, 0], pos[:, 0])
    ref = F.interpolate(pos[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2), mode="bicubic",
                        antialias=False, scale_factor=((GRID + 0.1) / 37,) * 2)
    assert torch.allclose(out[:, 1:], ref.permute(0, 2, 3, 1).reshape(1, -1, 384))
    assert resample_pos_embed(out, GRID) is out


def test_adapt_drops_mask_token_and_resizes_pos_embed():
    state = {PREFIX + "pos_embed": torch.zeros(1, 1 + 37 * 37, 384),
             PREFIX + "mask_token": torch.zeros(1, 384), "head.0.weight": torch.zeros(256, 384)}
    out = adapt_dino_state_dict(state, GRID)
    assert PREFIX + "mask_token" not in out
    assert out[PREFIX + "pos_embed"].shape == (1, 257, 384)
    assert "head.0.weight" in out


def test_load_explain_run_reproduces_the_hub_model(tmp_path):
    run, big, head = _hub_format_run(tmp_path)
    clf, cfg = load_explain_run(run)
    assert cfg.name == "dinov2s-frozen" and not clf.training
    x = torch.randn(2, 3, TILE, TILE)
    # Reference: the dinov2 forward written out by hand on the 518-px weights, with the
    # position grid resized at run time the way dinov2 interpolate_pos_encoding does.
    head.eval()
    with torch.no_grad():
        tok = big.patch_embed.proj(x).flatten(2).transpose(1, 2)            # [2, 256, 384]
        tok = torch.cat([big.cls_token.expand(2, -1, -1), tok], dim=1)
        tok = tok + resample_pos_embed(big.pos_embed, GRID)
        for blk in big.blocks:
            tok = blk(tok)
        ref = head(big.norm(tok)[:, 0]).squeeze(-1)
        emb, logit = clf(x)
    assert emb.shape == (2, 384)
    assert torch.allclose(logit, ref, atol=1e-5)


def test_gradcam_runs_on_the_frozen_timm_backbone(tmp_path):
    run, _, _ = _hub_format_run(tmp_path)
    clf, _ = load_explain_run(run)
    cams = tile_cams(clf, torch.randn(3, 3, TILE, TILE), "gradcam")
    assert cams.shape == (3, TILE, TILE) and np.isfinite(cams).all()


def test_build_dino_classifier_freezes_backbone_like_the_encoder():
    clf = build_dino_classifier()
    assert not any(p.requires_grad for p in clf.encoder.backbone.parameters())
    assert len(clf.encoder.backbone.blocks) == 12

