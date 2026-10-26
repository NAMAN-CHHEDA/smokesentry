"""C2 tile grid: the only definition of image and tile geometry (design doc section 4.6).

Import these; never retype the numbers. Changing any of them invalidates every feature cache.
"""

from __future__ import annotations

import numpy as np
import torch

# smokesentry/data/tiling.py  -- import these; never retype the numbers
RESIZE_H, RESIZE_W = 1392, 1856
CROP_TOP = 352
IMG_H, IMG_W = 1040, 1856          # after crop
TILE, STRIDE = 224, 204
ROWS, COLS = 5, 9
N_TILES = ROWS * COLS              # 45
SMOKE_PIXEL_THRESHOLD = 250        # tile is positive if smoke pixels > 250

# Image encoding / normalization constants (section 4.5 and 8.2). Kept here so there is one
# source for every image constant.
JPEG_QUALITY = 95
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def tile_origin(i: int) -> tuple[int, int]:
    """Top-left (y, x) of tile i in the 1040x1856 processed frame."""
    r, c = divmod(i, COLS)
    return r * STRIDE, c * STRIDE


def tiles_to_frame_coords(i: int) -> tuple[int, int, int, int]:
    """Frame-pixel box (y0, x0, y1, x1) of tile i; y1 and x1 are exclusive."""
    y, x = tile_origin(i)
    return y, x, y + TILE, x + TILE


def frame_to_tiles(img: torch.Tensor) -> torch.Tensor:
    """Split a processed frame into tiles.

    img: torch.Tensor [3, 1040, 1856] -> [45, 3, 224, 224], row-major tile order.
    """
    t = img.unfold(1, TILE, STRIDE).unfold(2, TILE, STRIDE)   # [3, 5, 9, 224, 224]
    return t.permute(1, 2, 0, 3, 4).reshape(N_TILES, 3, TILE, TILE)  # [45, 3, 224, 224]


def frame_to_tiles_np(img: np.ndarray) -> np.ndarray:
    """NumPy version of frame_to_tiles for HWC images.

    img: [1040, 1856, C] (or [1040, 1856]) -> [45, 224, 224, C] (or [45, 224, 224]).
    """
    if img.shape[:2] != (IMG_H, IMG_W):
        raise ValueError(f"expected a {IMG_H}x{IMG_W} frame, got {img.shape[:2]}")
    return np.stack(
        [img[y0:y1, x0:x1] for y0, x0, y1, x1 in map(tiles_to_frame_coords, range(N_TILES))]
    )
