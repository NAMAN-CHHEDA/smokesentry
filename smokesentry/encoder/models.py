"""Tile encoders (design doc section 8.2): MobileNetV3-Large (D=960) and DINOv2 ViT-S/14 (D=384).

``pretrained=False`` never downloads weights: MobileNetV3 uses torchvision's random init, and
DINOv2 uses a tiny offline stub with the same freeze/Grad-CAM surface (``blocks``, ``norm``,
``norm1`` on the last block). Real DINOv2 weights load through torch.hub only when
``pretrained=True``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from smokesentry.data.tiling import TILE

ENCODER_NAMES = ("mnv3l", "dinov2s-frozen", "dinov2s-ft4")
DINO_ENCODER_NAMES = ("dinov2s-frozen", "dinov2s-ft4")
DINO_PATCH = 14
DINO_DEPTH = 12  # ViT-S/14 block count (facebookresearch/dinov2 dinov2_vits14)


class MobileNetV3Tile(nn.Module):
    """ImageNet MobileNetV3-Large; returns a 960-d pooled embedding per tile."""

    D = 960

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        m = mobilenet_v3_large(weights=weights)
        self.features = m.features            # Grad-CAM target layer: self.features[-1]
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, 3, 224, 224] -> [B, 960]."""
        return self.pool(self.features(x)).flatten(1)


class _OfflineDinoBlock(nn.Module):
    """Minimal block matching DINOv2's freeze/Grad-CAM names: ``norm1`` then residual MLP."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class _OfflineDinoBackbone(nn.Module):
    """CPU/test stand-in for ``dinov2_vits14``: 14px patches, 12 blocks, CLS → 384-d."""

    def __init__(self, dim: int = 384, depth: int = DINO_DEPTH, patch: int = DINO_PATCH) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([_OfflineDinoBlock(dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, 3, 224, 224] -> CLS [B, 384]."""
        b = x.shape[0]
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)          # [B, 256, D]
        x = torch.cat([self.cls_token.expand(b, -1, -1), tokens], dim=1)  # [B, 257, D]
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)[:, 0]


class DinoV2Tile(nn.Module):
    """DINOv2 ViT-S/14; 224 px tile = 16 x 16 patches; returns the 384-d CLS embedding.

    Freeze map (matches facebookresearch/dinov2 ``dinov2_vits14`` naming):
    - ``backbone.blocks.{i}.*`` — transformer blocks 0..11
    - ``backbone.norm.*`` — final LayerNorm after the last block
    Fine-tuned mode (``unfreeze_last=4``) sets ``requires_grad=True`` only on
    ``blocks[-4:]`` and ``norm``; everything else in the backbone stays frozen.
    """

    D = 384

    def __init__(self, unfreeze_last: int = 0, pretrained: bool = True) -> None:
        super().__init__()
        if pretrained:
            self.backbone = torch.hub.load(
                "facebookresearch/dinov2", "dinov2_vits14", pretrained=True)
        else:
            # Offline stub: same attribute names as the hub model for freeze + Grad-CAM tests.
            self.backbone = _OfflineDinoBackbone(dim=self.D, depth=DINO_DEPTH, patch=DINO_PATCH)
        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze_last > 0:
            for blk in self.backbone.blocks[-unfreeze_last:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.backbone.norm.parameters():
                p.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, 3, 224, 224] -> [B, 384]."""
        return self.backbone(x)


def build_encoder(name: str, pretrained: bool = True) -> nn.Module:
    """Encoder by name (mnv3l | dinov2s-frozen | dinov2s-ft4); forward: [B, 3, 224, 224] -> [B, D].
    """
    if name == "mnv3l":
        return MobileNetV3Tile(pretrained=pretrained)
    if name == "dinov2s-frozen":
        return DinoV2Tile(unfreeze_last=0, pretrained=pretrained)
    if name == "dinov2s-ft4":
        return DinoV2Tile(unfreeze_last=4, pretrained=pretrained)
    raise ValueError(f"Unknown encoder {name}")


def dino_reshape_transform(tokens: torch.Tensor) -> torch.Tensor:
    """ViT tokens [B, 1 + 16*16, C] -> [B, C, 16, 16] (drops CLS) for Grad-CAM on DINOv2.

    Raises ValueError when the token count is not 1 + side^2 (side = TILE // 14 = 16).
    """
    if tokens.ndim != 3:
        raise ValueError(f"DINOv2 tokens must be [B, T, C], got shape {tuple(tokens.shape)}")
    side = TILE // DINO_PATCH
    expect = 1 + side * side
    if tokens.shape[1] != expect:
        raise ValueError(
            f"DINOv2 tokens length {tokens.shape[1]} != {expect} "
            f"(expected 1 CLS + {side}x{side} patches)")
    x = tokens[:, 1:]
    return x.reshape(x.shape[0], side, side, x.shape[-1]).permute(0, 3, 1, 2)


def trainable_param_names(module: nn.Module) -> list[str]:
    """Sorted names of parameters with ``requires_grad=True`` (for freeze tests)."""
    return sorted(name for name, p in module.named_parameters() if p.requires_grad)


class TileClassifier(nn.Module):
    """Encoder + small head. forward returns (embedding [B, D], logit [B])."""

    @staticmethod
    def make_head(D: int) -> nn.Sequential:
        """Linear(D→256)→ReLU→Dropout(0.1)→Linear(256→1); shared by image/cache-head trainers."""
        return nn.Sequential(nn.Linear(D, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = self.make_head(encoder.D)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encoder(x)
        return f, self.head(f).squeeze(-1)
