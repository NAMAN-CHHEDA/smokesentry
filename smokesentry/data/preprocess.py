"""Resize + crop raw FIgLib frames into processed 1040x1856 JPEGs (design doc section 4.5).

python -m smokesentry.data.preprocess [--data-root DIR] [--workers N] [--overwrite]
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from omegaconf import OmegaConf
from tqdm import tqdm

from smokesentry import paths
from smokesentry.data.build_index import load_frame_index
from smokesentry.data.tiling import CROP_TOP, IMG_H, IMG_W, JPEG_QUALITY, RESIZE_H, RESIZE_W


def preprocess_image(img: np.ndarray) -> np.ndarray:
    """[H, W, 3] uint8 raw frame -> [1040, 1856, 3]: INTER_AREA resize to 1392x1856, crop top."""
    out = cv2.resize(img, (RESIZE_W, RESIZE_H), interpolation=cv2.INTER_AREA)[CROP_TOP:]
    assert out.shape[:2] == (IMG_H, IMG_W)
    return out


def preprocess_file(job: tuple[str, str, bool]) -> str:
    """Process one (src, dst, overwrite) job; returns 'done', 'skipped' or an error message.

    cv2 reads BGR and writes BGR; resize and crop are per-channel, so this equals doing the
    work in RGB as the spec says.
    """
    src, dst, overwrite = job
    dst_path = Path(dst)
    if dst_path.exists() and not overwrite:
        return "skipped"
    img = cv2.imread(src, cv2.IMREAD_COLOR)
    if img is None:
        return f"error: cannot read {src}"
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_suffix(".tmp.jpg")
    cv2.imwrite(str(tmp), preprocess_image(img), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    tmp.replace(dst_path)
    return "done"


def preprocess_all(root: str | Path | None = None, workers: int = 4,
                   overwrite: bool = False) -> dict[str, int]:
    """Process every C1 frame (raw_path -> proc_path) with a process pool. Returns counts."""
    frames = load_frame_index(root)
    jobs = [(str(paths.resolve(r, root)), str(paths.resolve(p, root)), overwrite)
            for r, p in zip(frames["raw_path"], frames["proc_path"], strict=True)]
    counts: dict[str, int] = {"done": 0, "skipped": 0, "error": 0}
    errors = []
    with Pool(processes=workers) as pool:
        for res in tqdm(pool.imap_unordered(preprocess_file, jobs, chunksize=16),
                        total=len(jobs), desc="preprocess"):
            key = res if res in counts else "error"
            counts[key] += 1
            if key == "error":
                errors.append(res)
    for e in errors[:20]:
        print(e)
    return counts


def main(argv: list[str] | None = None) -> None:
    cfg = OmegaConf.load(paths.configs_dir() / "data.yaml")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=cfg.preprocess.num_workers)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    print(preprocess_all(args.data_root, args.workers, args.overwrite))


if __name__ == "__main__":
    main()
