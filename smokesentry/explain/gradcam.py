"""Per-tile Grad-CAM / Grad-CAM++ on the tile encoder, stitched into C7 frame heatmaps
(tasks MV-3, MV-7; design doc section 8.4).

python -m smokesentry.explain.gradcam --encoder-run runs/<encoder-run> --split check
    [--fires F1 F2] [--methods gradcam gradcampp] [--xai-run-id xai-...] [--data-root DIR]

Task S-5. On the check split only the frames that have a public box are explained (that is all
the pointing game needs). On any other split (the 3 demo fires from test) every selected frame
gets a heatmap; pass --all-frames to explain every check frame too. Per frame it writes C7,
pointing.csv (fire_id, offset_s, method, hit) and pointing_baseline.csv (fire_id, offset_s,
box_share = random-point hit chance). Combine runs with smokesentry.explain.pointing_table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from smokesentry import paths
from smokesentry.data.boxes import boxes_for_frame, load_boxes
from smokesentry.data.build_index import load_frame_index
from smokesentry.data.datasets import load_frame, normalize_tiles
from smokesentry.data.tiling import TILE, frame_to_tiles
from smokesentry.encoder.models import DinoV2Tile
from smokesentry.explain.pointing import (
    pointing_hit,
    random_baseline,
    summarize_pointing,
    write_baseline_csv,
    write_pointing_csv,
)
from smokesentry.explain.stitch import stitch, write_heatmap
from smokesentry.utils import today_yyyymmdd

DINO_PATCH = 14


class LogitOnly(nn.Module):
    """Wraps TileClassifier so the model output is [B, 1] for pytorch-grad-cam."""

    def __init__(self, clf: nn.Module) -> None:
        super().__init__()
        self.clf = clf

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.clf(x)[1].unsqueeze(-1)


def dino_reshape_transform(tokens: torch.Tensor) -> torch.Tensor:
    """ViT tokens [B, 1 + 16*16, C] -> [B, C, 16, 16] (drops CLS) for Grad-CAM on DINOv2."""
    side = TILE // DINO_PATCH
    x = tokens[:, 1:1 + side * side]
    return x.reshape(x.shape[0], side, side, x.shape[-1]).permute(0, 3, 1, 2)


def target_layer_and_transform(clf: nn.Module):
    """MobileNetV3: features[-1]; DINOv2: last block's norm1 with the patch-grid reshape."""
    if isinstance(clf.encoder, DinoV2Tile):
        return clf.encoder.backbone.blocks[-1].norm1, dino_reshape_transform
    return clf.encoder.features[-1], None


def tile_cams(clf: nn.Module, tiles: torch.Tensor, method: str = "gradcam") -> np.ndarray:
    """tiles: [N, 3, 224, 224] normalized (N = 45 for a frame). Returns [N, 224, 224] in [0, 1]."""
    tiles = tiles.to(next(clf.parameters()).device)
    cls = GradCAM if method == "gradcam" else GradCAMPlusPlus
    layer, reshape = target_layer_and_transform(clf)
    with cls(model=LogitOnly(clf).eval(), target_layers=[layer],
             reshape_transform=reshape) as cam:
        return cam(input_tensor=tiles, targets=[ClassifierOutputTarget(0)] * len(tiles))


def frame_heatmap(clf: nn.Module, frame: torch.Tensor, method: str = "gradcam") -> np.ndarray:
    """Processed frame [3, 1040, 1856] in [0, 1] -> C7 heatmap uint8 [1040, 1856]."""
    tiles = normalize_tiles(frame_to_tiles(frame)).to(next(clf.parameters()).device)
    with torch.no_grad():
        probs = torch.sigmoid(clf.eval()(tiles)[1]).cpu().numpy()
    return stitch(tile_cams(clf, tiles, method), probs)


def select_frames(frames: pd.DataFrame, boxes: pd.DataFrame, split: str,
                  fires: list[str] | None = None, positives_only: bool = False,
                  all_frames: bool = False, limit: int | None = None) -> pd.DataFrame:
    """C1 rows to explain, sorted by (fire_id, offset_s).

    On the check split only frames with a public box are kept (unless all_frames); other
    splits (the demo fires) keep every selected frame, since they have no boxes at all.
    """
    if fires:
        frames = frames[frames["fire_id"].isin(fires)]
    if positives_only:
        frames = frames[frames["label"] == 1]
    frames = frames.sort_values(["fire_id", "offset_s"])
    if split == "check" and not all_frames and not boxes.empty:
        keys = set(zip(boxes["fire_id"], boxes["offset_s"].astype(int), strict=True))
        keep = [(f, int(o)) in keys for f, o in zip(frames["fire_id"], frames["offset_s"],
                                                    strict=True)]
        frames = frames.loc[np.asarray(keep, dtype=bool)]
    return frames if limit is None else frames.iloc[:limit]


def xai_run_id(method: str, cfg, given: str | None, n_methods: int) -> str:
    """Default xai-{method}-{encoder}-s{seed}-{date}; a given id gets -{method} when several
    methods run, so Grad-CAM and Grad-CAM++ never overwrite each other's pointing.csv."""
    if given is None:
        return f"xai-{method}-{cfg.name}-s{cfg.seed}-{today_yyyymmdd()}"
    return f"{given}-{method}" if n_methods > 1 else given


def main(argv: list[str] | None = None) -> None:
    from smokesentry.encoder.extract_features import load_encoder_run

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder-run", type=Path, required=True)
    ap.add_argument("--split", default="check")
    ap.add_argument("--fires", nargs="*", default=None)
    ap.add_argument("--methods", nargs="+", default=["gradcam", "gradcampp"],
                    choices=["gradcam", "gradcampp"])
    ap.add_argument("--xai-run-id", default=None)
    ap.add_argument("--positives-only", action="store_true")
    ap.add_argument("--all-frames", action="store_true",
                    help="on the check split, also explain frames without a box")
    ap.add_argument("--limit", type=int, default=None, help="cap frames after sorting (smoke runs)")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--runs-root", type=Path, default=None)
    args = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clf, cfg = load_encoder_run(args.encoder_run, device)
    boxes = load_boxes(args.data_root)
    frames = select_frames(load_frame_index(args.data_root, args.split), boxes, args.split,
                           fires=args.fires, positives_only=args.positives_only,
                           all_frames=args.all_frames, limit=args.limit)
    print(f"{len(frames)} frames, {frames['fire_id'].nunique() if len(frames) else 0} fires")
    for method in args.methods:
        run_id = xai_run_id(method, cfg, args.xai_run_id, len(args.methods))
        run = paths.run_dir(run_id, args.runs_root)
        rows, baselines, base_rows = [], [], []
        for row in frames.itertuples(index=False):
            heat_path = paths.heatmap_path(run, row.fire_id, int(row.offset_s))
            if heat_path.is_file():
                heat = cv2.imread(str(heat_path), cv2.IMREAD_GRAYSCALE)
            else:
                heat = frame_heatmap(
                    clf, load_frame(paths.resolve(row.proc_path, args.data_root)), method)
                write_heatmap(heat, run, row.fire_id, int(row.offset_s))
            if boxes.empty or heat is None:
                continue
            proc = boxes_for_frame(boxes, row.fire_id, int(row.offset_s), int(row.orig_h),
                                   int(row.orig_w))
            if proc:
                rows.append({"fire_id": row.fire_id, "offset_s": int(row.offset_s),
                             "method": method, "hit": bool(pointing_hit(heat, proc))})
                baselines.append(random_baseline(proc))
                base_rows.append({"fire_id": row.fire_id, "offset_s": int(row.offset_s),
                                  "box_share": baselines[-1]})
        print(f"{method}: heatmaps in {run / 'heatmaps'}")
        if rows:
            write_pointing_csv(rows, run)
            write_baseline_csv(base_rows, run)
            summary = summarize_pointing(pd.DataFrame(rows)).iloc[0]
            payload = {"method": method, "hit_rate": float(summary["hit_rate"]),
                       "n": int(summary["n"]),
                       "random_baseline": float(np.mean(baselines)) if baselines else None}
            (run / "pointing_summary.json").write_text(json.dumps(payload, indent=2),
                                                       encoding="utf-8")
            print(json.dumps(payload))


if __name__ == "__main__":
    main()
