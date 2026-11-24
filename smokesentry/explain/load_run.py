"""Load an encoder run for Grad-CAM, including real DINOv2 runs (task S-5).

`encoder.extract_features.load_encoder_run` rebuilds DINOv2 as the offline stub, which cannot
load a real checkpoint (CONTEXT.md Known issues, 2026-11-23). Until that is fixed in encoder/,
Grad-CAM builds the same ViT-S/14 from timm (already in requirements.txt, no weight download,
no torch.hub code) and copies the run's own weights into it:

- facebookresearch/dinov2 `dinov2_vits14` and timm `vit_small_patch14_dinov2` share the state
  dict names (cls_token, pos_embed, patch_embed.proj, blocks.{i}.norm1/attn.qkv/attn.proj/ls1/
  norm2/mlp.fc1/mlp.fc2/ls2, norm); the hub model also has an unused `mask_token`.
- The hub model keeps a 37 x 37 position grid (518 px) and resizes it on every 224 px forward.
  We resize it once with the same call (bicubic, scale (16 + 0.1) / 37, no antialias), so the
  224 px timm model computes the same CLS embedding.
MobileNetV3 runs still go through `load_encoder_run`.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from smokesentry.data.tiling import TILE
from smokesentry.encoder.models import DINO_PATCH, DinoV2Tile, TileClassifier

TIMM_DINO = "vit_small_patch14_dinov2"
DINO_INTERP_OFFSET = 0.1          # facebookresearch/dinov2 interpolate_offset default
PREFIX = "encoder.backbone."


def timm_dinov2_vits14(img_size: int = TILE) -> nn.Module:
    """ViT-S/14 DINOv2 architecture at `img_size` (random init; weights come from the run)."""
    import timm  # only needed for DINOv2 runs

    return timm.create_model(TIMM_DINO, pretrained=False, num_classes=0, img_size=img_size)


def resample_pos_embed(pos: torch.Tensor, grid: int) -> torch.Tensor:
    """[1, 1 + M*M, D] -> [1, 1 + grid*grid, D], exactly as dinov2 interpolate_pos_encoding."""
    cls, patch = pos[:, :1], pos[:, 1:]
    m = int(round(patch.shape[1] ** 0.5))
    if m * m != patch.shape[1]:
        raise ValueError(f"pos_embed has {patch.shape[1]} patch tokens, not a square grid")
    if m == grid:
        return pos
    dim = patch.shape[-1]
    scale = (grid + DINO_INTERP_OFFSET) / m
    patch = F.interpolate(patch.float().reshape(1, m, m, dim).permute(0, 3, 1, 2),
                          mode="bicubic", antialias=False, scale_factor=(scale, scale))
    if patch.shape[-2:] != (grid, grid):
        raise ValueError(f"resampled grid {tuple(patch.shape[-2:])} != {(grid, grid)}")
    patch = patch.permute(0, 2, 3, 1).reshape(1, grid * grid, dim).to(pos.dtype)
    return torch.cat([cls, patch], dim=1)


def adapt_dino_state_dict(state: dict[str, torch.Tensor], grid: int) -> dict[str, torch.Tensor]:
    """Hub-trained TileClassifier state dict -> the timm-backed TileClassifier at `grid`."""
    out = {k: v for k, v in state.items() if k != PREFIX + "mask_token"}
    out[PREFIX + "pos_embed"] = resample_pos_embed(state[PREFIX + "pos_embed"], grid)
    return out


def build_dino_classifier(unfreeze_last: int = 0) -> TileClassifier:
    """TileClassifier(DinoV2Tile) whose backbone is the timm ViT-S/14 at 224 px."""
    enc = DinoV2Tile(unfreeze_last=0, pretrained=False)
    enc.backbone = timm_dinov2_vits14(TILE)
    for p in enc.backbone.parameters():
        p.requires_grad = False
    if unfreeze_last > 0:
        for blk in enc.backbone.blocks[-unfreeze_last:]:
            for p in blk.parameters():
                p.requires_grad = True
    return TileClassifier(enc)


def load_explain_run(run: str | Path, device: torch.device | str = "cpu") -> tuple:
    """(TileClassifier in eval mode, config) for any encoder run, real DINOv2 included."""
    run = Path(run)
    cfg = OmegaConf.load(run / "config.yaml")
    if not str(cfg.name).startswith("dinov2"):
        from smokesentry.encoder.extract_features import load_encoder_run

        return load_encoder_run(run, device)
    clf = build_dino_classifier()
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    clf.load_state_dict(adapt_dino_state_dict(state, TILE // DINO_PATCH))
    for p in clf.parameters():      # Grad-CAM needs a graph through the frozen backbone
        p.requires_grad = True
    return clf.to(device).eval(), cfg
