"""All filesystem paths (design doc section 6.2). Everything derives from SMOKESENTRY_DATA.

Every helper takes an optional ``root``; when omitted, ``data_root()`` is used. Fake data from
scripts/make_fake_data.py lives in ``<data-root>/fake`` with the same layout, so passing that
folder as ``root`` makes every helper point at the fake copy.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_VAR = "SMOKESENTRY_DATA"

_dotenv_loaded = False


def load_dotenv(path: Path | None = None, override: bool = False) -> dict[str, str]:
    """Minimal .env loader: KEY=VALUE lines, '#' comments, optional quotes.

    Existing environment variables win unless ``override`` is True. Returns the parsed pairs.
    """
    path = path or REPO_ROOT / ".env"
    pairs: dict[str, str] = {}
    if not path.is_file():
        return pairs
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        pairs[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return pairs


def data_root(root: str | Path | None = None) -> Path:
    """The data root: ``root`` if given, else $SMOKESENTRY_DATA (loaded from .env if needed)."""
    global _dotenv_loaded
    if root is not None:
        return Path(root)
    if not _dotenv_loaded:
        load_dotenv()
        _dotenv_loaded = True
    value = os.environ.get(ENV_VAR)
    if not value:
        raise RuntimeError(
            f"{ENV_VAR} is not set. Copy .env.example to .env and set it, or pass --data-root."
        )
    return Path(value)


def fake_root(root: str | Path | None = None) -> Path:
    """<data-root>/fake: synthetic data written by scripts/make_fake_data.py."""
    return data_root(root) / "fake"


# --- raw -------------------------------------------------------------------------------------
def raw_figlib_dir(root: str | Path | None = None) -> Path:
    return data_root(root) / "raw" / "figlib"


def raw_dfire_dir(root: str | Path | None = None) -> Path:
    return data_root(root) / "raw" / "dfire"


def raw_frame_relpath(fire_id: str, filename: str) -> str:
    """C1 raw_path: relative to the data root, POSIX separators."""
    return f"raw/figlib/{fire_id}/{filename}"


# --- processed -------------------------------------------------------------------------------
def processed_frames_dir(root: str | Path | None = None) -> Path:
    return data_root(root) / "processed" / "frames"


def processed_frame_relpath(fire_id: str, offset_s: int) -> str:
    """C1 proc_path: relative to the data root, POSIX separators."""
    return f"processed/frames/{fire_id}/{int(offset_s)}.jpg"


def processed_frame_path(fire_id: str, offset_s: int, root: str | Path | None = None) -> Path:
    return data_root(root) / processed_frame_relpath(fire_id, offset_s)


def resolve(relpath: str, root: str | Path | None = None) -> Path:
    """Turn a C1 relative path (raw_path / proc_path) into an absolute Path."""
    return data_root(root) / Path(relpath)


# --- index -----------------------------------------------------------------------------------
def index_dir(root: str | Path | None = None) -> Path:
    return data_root(root) / "index"


def frame_index_path(root: str | Path | None = None) -> Path:
    """C1: index/frames.parquet."""
    return index_dir(root) / "frames.parquet"


def tile_labels_path(root: str | Path | None = None) -> Path:
    """C3: index/tile_labels.npz."""
    return index_dir(root) / "tile_labels.npz"


# --- features --------------------------------------------------------------------------------
def features_dir(encoder_id: str, root: str | Path | None = None) -> Path:
    return data_root(root) / "features" / encoder_id


def feature_file(encoder_id: str, fire_id: str, root: str | Path | None = None) -> Path:
    """C4: features/{encoder_id}/{fire_id}.npz."""
    return features_dir(encoder_id, root) / f"{fire_id}.npz"


def feature_meta_path(encoder_id: str, root: str | Path | None = None) -> Path:
    """C4: features/{encoder_id}/meta.json."""
    return features_dir(encoder_id, root) / "meta.json"


# --- yolo ------------------------------------------------------------------------------------
def yolo_dir(name: str, root: str | Path | None = None) -> Path:
    """yolo/{dfire,figlib}/ YOLO-format copies."""
    return data_root(root) / "yolo" / name


# --- runs ------------------------------------------------------------------------------------
def runs_dir(root: str | Path | None = None) -> Path:
    """runs/: in the repo folder (git-ignored) unless ``root`` is given."""
    return Path(root) if root is not None else REPO_ROOT / "runs"


def run_dir(run_id: str, root: str | Path | None = None) -> Path:
    return runs_dir(root) / run_id


def preds_path(run: str | Path, split: str) -> Path:
    """C5: runs/{run_id}/preds_{split}.parquet."""
    return Path(run) / f"preds_{split}.parquet"


def detections_path(run: str | Path, split: str) -> Path:
    """C6: runs/{det_run_id}/detections_{split}.parquet."""
    return Path(run) / f"detections_{split}.parquet"


def heatmap_path(run: str | Path, fire_id: str, offset_s: int) -> Path:
    """C7: runs/{xai_run_id}/heatmaps/{fire_id}/{offset_s}.png."""
    return Path(run) / "heatmaps" / fire_id / f"{int(offset_s)}.png"


def metrics_path(run: str | Path, split: str) -> Path:
    """C8: runs/{run_id}/metrics_{split}.json."""
    return Path(run) / f"metrics_{split}.json"


# --- repo files ------------------------------------------------------------------------------
def configs_dir() -> Path:
    return REPO_ROOT / "configs"


def splits_dir() -> Path:
    return REPO_ROOT / "data" / "splits"


def figlib_split_file(version: str = "v1") -> Path:
    return splits_dir() / f"figlib_split_{version}.csv"


def cloud_tags_file(version: str = "v1") -> Path:
    return splits_dir() / f"cloud_tags_{version}.csv"


def fake_split_file(root: str | Path | None = None) -> Path:
    """splits.csv inside a fake data root (pass the fake folder itself as ``root``)."""
    return data_root(root) / "splits.csv"
