import numpy as np
import torch

from smokesentry.data.tiling import (
    COLS,
    CROP_TOP,
    IMG_H,
    IMG_W,
    N_TILES,
    RESIZE_H,
    ROWS,
    STRIDE,
    TILE,
    frame_to_tiles,
    frame_to_tiles_np,
    tile_origin,
    tiles_to_frame_coords,
)


def test_grid_covers_frame_exactly():
    assert (COLS - 1) * STRIDE + TILE == IMG_W == 1856
    assert (ROWS - 1) * STRIDE + TILE == IMG_H == 1040
    assert RESIZE_H - CROP_TOP == IMG_H
    assert N_TILES == 45
    covered = np.zeros((IMG_H, IMG_W), bool)
    for i in range(N_TILES):
        y0, x0, y1, x1 = tiles_to_frame_coords(i)
        covered[y0:y1, x0:x1] = True
    assert covered.all()


def test_tile_origins():
    assert tile_origin(0) == (0, 0)
    assert tile_origin(44) == (816, 1632)
    assert tile_origin(9) == (204, 0)  # row-major: i = row * 9 + col
    assert tiles_to_frame_coords(44) == (816, 1632, 1040, 1856)


def test_frame_to_tiles_shape_and_content():
    img = torch.rand(3, IMG_H, IMG_W)
    tiles = frame_to_tiles(img)
    assert tiles.shape == (45, 3, 224, 224)
    assert torch.equal(tiles[0], img[:, 0:224, 0:224])
    y, x = tile_origin(44)
    assert torch.equal(tiles[44], img[:, y:y + TILE, x:x + TILE])
    y, x = tile_origin(21)
    assert torch.equal(tiles[21], img[:, y:y + TILE, x:x + TILE])


def test_numpy_version_matches_torch():
    img = np.random.default_rng(0).integers(0, 255, (IMG_H, IMG_W, 3), dtype=np.uint8)
    tiles_np = frame_to_tiles_np(img)
    assert tiles_np.shape == (45, 224, 224, 3)
    tiles_t = frame_to_tiles(torch.from_numpy(img).permute(2, 0, 1))
    assert np.array_equal(tiles_t.permute(0, 2, 3, 1).numpy(), tiles_np)
