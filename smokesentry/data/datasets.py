"""Torch datasets over processed frames (C1 + C3)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

from smokesentry import paths
from smokesentry.data.build_index import load_frame_index
from smokesentry.data.tile_labels import load_tile_labels
from smokesentry.data.tiling import IMAGENET_MEAN, IMAGENET_STD, frame_to_tiles


def build_tile_augment(cfg: Mapping[str, Any]) -> v2.Compose:
    """Per-tile train augmentation (section 8.2) from a config like configs/encoder/*.yaml:

    {hflip_p, color_jitter: [b, c, s, h], blur_kernel, blur_p}. Input/output: [3, 224, 224] float.
    """
    b, c, s, h = cfg["color_jitter"]
    return v2.Compose([
        v2.RandomHorizontalFlip(p=cfg["hflip_p"]),
        v2.ColorJitter(brightness=b, contrast=c, saturation=s, hue=h),
        v2.RandomApply([v2.GaussianBlur(kernel_size=cfg["blur_kernel"])], p=cfg["blur_p"]),
    ])


def load_frame(path: str | Path) -> torch.Tensor:
    """Processed JPEG -> float RGB tensor [3, 1040, 1856] in [0, 1]."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return torch.from_numpy(np.ascontiguousarray(img[..., ::-1])).permute(2, 0, 1).float() / 255.0


def normalize_tiles(tiles: torch.Tensor) -> torch.Tensor:
    """ImageNet normalization. tiles: [N, 3, 224, 224] in [0, 1] -> same shape."""
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (tiles - mean) / std


class FrameDataset(Dataset):
    """Whole frames as tile stacks, so a batch keeps the 45 tiles of a frame together.

    Item: {"tiles": [45, 3, 224, 224] float (normalized), "tile_labels": [45] int64 (-1 unknown),
    "label": int, "frame_id", "fire_id", "offset_s"}.
    """

    def __init__(self, root: str | Path | None = None, split: str | None = "train",
                 augment: Mapping[str, Any] | None = None, known_tiles_only: bool = False,
                 frames: pd.DataFrame | None = None, max_frames: int | None = None) -> None:
        self.root = paths.data_root(root)
        df = frames if frames is not None else load_frame_index(self.root)
        c3 = load_tile_labels(self.root)
        tl = pd.DataFrame({"frame_id": c3["frame_ids"], "source": c3["source"],
                           "row": np.arange(len(c3["frame_ids"]))})
        df = df.merge(tl, on="frame_id", how="left", validate="one_to_one")
        if df["row"].isna().any():
            raise ValueError("some C1 frames are missing from C3")
        if split is not None:
            df = df[df["split"] == split]
        if known_tiles_only:
            df = df[df["source"].isin([0, 1, 2])]
        if max_frames is not None:
            df = df.iloc[:max_frames]
        self.frames = df.reset_index(drop=True)
        self.tile_labels = c3["labels"]
        self.augment = build_tile_augment(augment) if augment else None

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int) -> dict:
        row = self.frames.iloc[i]
        tiles = frame_to_tiles(load_frame(paths.resolve(row["proc_path"], self.root)))
        if self.augment is not None:
            tiles = torch.stack([self.augment(t) for t in tiles]).clamp(0, 1)
        return {
            "tiles": normalize_tiles(tiles),                                     # [45, 3, 224, 224]
            "tile_labels": torch.from_numpy(
                self.tile_labels[int(row["row"])].astype(np.int64)),             # [45]
            "label": int(row["label"]),
            "frame_id": row["frame_id"],
            "fire_id": row["fire_id"],
            "offset_s": int(row["offset_s"]),
        }
