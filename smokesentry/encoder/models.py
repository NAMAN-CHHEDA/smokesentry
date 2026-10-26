"""Tile encoders (design doc section 8.2): MobileNetV3-Large (D=960) and DINOv2 ViT-S/14 (D=384).

``pretrained=False`` builds MobileNetV3 with random weights and never downloads anything (tests).
DINOv2 is loaded through torch.hub only when a DinoV2Tile is actually constructed.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

ENCODER_NAMES = ("mnv3l", "dinov2s-frozen", "dinov2s-ft4")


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


class DinoV2Tile(nn.Module):
    """DINOv2 ViT-S/14; 224 px tile = 16 x 16 patches; returns the 384-d CLS embedding."""

    D = 384

    def __init__(self, unfreeze_last: int = 0, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                                       pretrained=pretrained)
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


class TileClassifier(nn.Module):
    """Encoder + small head. forward returns (embedding [B, D], logit [B])."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Linear(encoder.D, 256), nn.ReLU(),
                                  nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encoder(x)
        return f, self.head(f).squeeze(-1)
