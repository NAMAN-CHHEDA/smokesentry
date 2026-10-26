"""Causal windows of T frames over cached tile features (design doc section 8.3, contract C4).

For frame t of a fire the window is frames max(0, t-T+1) .. t in C4 order. With fewer than T
frames, the first frame is repeated at the front and marked as padding. dt_k is
(offset_k - offset_{k-1}) / 60 minutes, 1.0 for the first element and padding, clipped.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from smokesentry import paths


class TemporalWindowDataset(Dataset):
    """Causal windows of T frames over cached tile features (contract C4).

    Item: {"x": [T, 45, D] float32, "dt": [T] float32 minutes, "pad": [T] bool, "y": int,
    "y_tiles": [45] int64, "fire_id": str, "offset_s": int}.
    """

    def __init__(self, fire_files: Sequence[str | Path], T: int, dt_clip: float = 10.0) -> None:
        if T < 1:
            raise ValueError("T must be >= 1")
        self.T, self.dt_clip = T, dt_clip
        self.items: list[tuple[int, int]] = []
        self.fires: list[dict] = []
        for path in map(Path, fire_files):
            with np.load(path, allow_pickle=False) as z:
                fire = {k: z[k] for k in ("feats", "offset_s", "label", "tile_labels")}
            fire["fire_id"] = path.stem
            fid = len(self.fires)
            self.fires.append(fire)
            self.items += [(fid, t) for t in range(len(fire["offset_s"]))]

    def __len__(self) -> int:
        return len(self.items)

    @property
    def feature_dim(self) -> int:
        return int(self.fires[0]["feats"].shape[-1])

    def window(self, fid: int, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(frame indices [T], dt [T] minutes, pad [T] bool) of the window ending at frame t."""
        f = self.fires[fid]
        idx = np.arange(t - self.T + 1, t + 1)
        pad = idx < 0
        idx = np.clip(idx, 0, None)
        off = f["offset_s"][idx].astype(np.float32)
        dt = np.diff(off, prepend=off[0]) / 60.0
        dt[0] = 1.0
        dt[pad] = 1.0
        # The fire's first frame has no predecessor: treat it like padding (dt = 1.0), not 0.
        dt[idx == 0] = 1.0
        dt = np.clip(dt, 0.0, self.dt_clip).astype(np.float32)
        return idx, dt, pad

    def __getitem__(self, i: int) -> dict:
        fid, t = self.items[i]
        f = self.fires[fid]
        idx, dt, pad = self.window(fid, t)
        return {
            "x": torch.from_numpy(f["feats"][idx].astype(np.float32)),   # [T, 45, D]
            "dt": torch.from_numpy(dt),                                  # [T]
            "pad": torch.from_numpy(pad),                                # [T] bool
            "y": int(f["label"][t]),
            "y_tiles": torch.from_numpy(f["tile_labels"][t].astype(np.int64)),  # [45]
            "fire_id": f["fire_id"],
            "offset_s": int(f["offset_s"][t]),
        }


def fire_files_for_split(encoder_id: str, split: str,
                         root: str | Path | None = None) -> list[Path]:
    """C4 files of every fire in ``split`` according to C1, sorted by fire_id."""
    frames = pd.read_parquet(paths.frame_index_path(root), columns=["fire_id", "split"])
    fires = sorted(frames.loc[frames["split"] == split, "fire_id"].unique())
    files = [paths.feature_file(encoder_id, f, root) for f in fires]
    missing = [f for f in files if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} C4 files missing, e.g. {missing[0]}")
    return files
