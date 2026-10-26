"""Arrange D-Fire for Ultralytics (task MV-1, design doc section 4.7).

python -m smokesentry.detector.prepare_dfire [--data-root DIR]

Reads $SMOKESENTRY_DATA/raw/dfire/{train,test}/{images,labels}/ (official split) and writes
yolo/dfire/{train,val,test}.txt image lists plus yolo/dfire/dfire_data.yaml. Validation is a
fixed 10% of train (seed 255); once val.txt exists it is reused so it never changes.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from smokesentry import paths

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def render_data_yaml(template: Path, out: Path, dataset_dir: Path) -> Path:
    """Fill {dataset_dir} in a configs/detector/*_data.yaml template and write it to ``out``."""
    text = template.read_text(encoding="utf-8").replace("{dataset_dir}", dataset_dir.as_posix())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def split_val(images: Sequence[str], fraction: float, seed: int) -> tuple[list[str], list[str]]:
    """Deterministic (train, val) split of image paths; val = round(fraction * n), sorted."""
    items = sorted(images)
    rng = np.random.default_rng(seed)
    n_val = int(round(fraction * len(items)))
    val_idx = set(rng.permutation(len(items))[:n_val].tolist())
    train = [p for i, p in enumerate(items) if i not in val_idx]
    val = [p for i, p in enumerate(items) if i in val_idx]
    return train, val


def list_images(folder: Path) -> list[str]:
    return sorted(p.as_posix() for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def prepare_dfire(root: str | Path | None = None) -> Path:
    """Write the D-Fire image lists and data yaml. Returns the data yaml path."""
    cfg = OmegaConf.load(paths.configs_dir() / "detector" / "dfire.yaml")
    raw = paths.raw_dfire_dir(root)
    out = paths.yolo_dir("dfire", root)
    out.mkdir(parents=True, exist_ok=True)
    train_imgs = list_images(raw / "train" / "images")
    test_imgs = list_images(raw / "test" / "images")
    val_file = out / "val.txt"
    if val_file.is_file():  # frozen once written
        val = val_file.read_text(encoding="utf-8").split()
        val_set = set(val)
        train = [p for p in train_imgs if p not in val_set]
    else:
        train, val = split_val(train_imgs, float(cfg.val_fraction), int(cfg.val_seed))
        val_file.write_text("\n".join(val) + "\n", encoding="utf-8")
    (out / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (out / "test.txt").write_text("\n".join(test_imgs) + "\n", encoding="utf-8")
    print(f"D-Fire: {len(train)} train, {len(val)} val, {len(test_imgs)} test images")
    return render_data_yaml(paths.configs_dir() / "detector" / "dfire_data.yaml",
                            out / "dfire_data.yaml", out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=None)
    args = ap.parse_args(argv)
    print(f"wrote {prepare_dfire(args.data_root)}")


if __name__ == "__main__":
    main()
