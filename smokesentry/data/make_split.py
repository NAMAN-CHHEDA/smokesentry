"""Fire-level FIgLib split (design doc 4.4, with the 2026-10-26 decisions).

python -m smokesentry.data.make_split [--split-csv PATH] [--force]

The SmokeyNet list is unreachable. Sequences are folders named
``{date}_{name}_{camera}``. The fire key is ``{date}_{name}`` (camera removed) so two
cameras of one fire cannot land in different splits.

Order, first match wins:
  1. camera name ends with ``-m`` -> omitted (monochrome)
  2. fire key is one of the public HPWREN-BB boxed fires -> check
  3. year >= test2_year (configs/data.yaml, 2022) -> test2
  4. otherwise SHA-256(f"{fire_key}|seed={seed}") maps the key onto
     [0, train_fraction) train, [train_fraction, train_fraction+val_fraction) val, else test

The hash is per fire, so appending a newly published fire cannot move the others.
An existing non-empty split file is left untouched unless --force.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import requests
from omegaconf import OmegaConf

from smokesentry import paths
from smokesentry.data.download_figlib import get_with_retries

# The tar index uses unquoted href=name.tgz; Apache listings use quoted hrefs. Accept both.
HREF_ANY = re.compile(r"href=[\"']?([^\"'>\s]+)", re.IGNORECASE)

REPORT_SENTENCE = (
    "We split by fire, not by frame: the camera suffix is stripped so every view of one fire "
    "shares a split, monochrome cameras (name ending in -m) are omitted, the fires that have "
    "public HPWREN-BB boxes (and their other cameras) are the check set and are never trained "
    "on, sequences from 2022 onward are test2 and are never trained or tuned on, and each "
    "remaining 2016-2021 fire is assigned by SHA-256 of its fire key with seed 255 into train, "
    "val, or test at 60/20/20."
)


def fire_key(fire_id: str) -> str:
    """``{date}_{name}``, the camera after the last underscore removed."""
    return fire_id.rsplit("_", 1)[0]


def camera_name(fire_id: str) -> str:
    return fire_id.rsplit("_", 1)[-1]


def is_mono(fire_id: str) -> bool:
    return camera_name(fire_id).endswith("-m")


def fire_year(fire_id: str) -> int | None:
    head = fire_id[:4]
    return int(head) if len(fire_id) >= 8 and fire_id[:8].isdigit() else None


def _unit(key: str, seed: int) -> float:
    digest = hashlib.sha256(f"{key}|seed={seed}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def ratio_split(key: str, seed: int, train_fraction: float, val_fraction: float) -> str:
    """Map one fire key onto train / val / test. Cuts are train_fraction and + val_fraction."""
    if train_fraction <= 0 or val_fraction <= 0 or train_fraction + val_fraction >= 1:
        raise ValueError("need 0 < train_fraction, val_fraction and train+val < 1")
    unit = _unit(key, seed)
    if unit < train_fraction:
        return "train"
    if unit < train_fraction + val_fraction:
        return "val"
    return "test"


def assign_sequences(fire_ids: list[str], check_ids: list[str], *, seed: int,
                     train_fraction: float, val_fraction: float, test2_year: int
                     ) -> dict[str, str]:
    """fire_id -> split. See the module docstring for the rule. check_ids are boxed sequences."""
    check_keys = {fire_key(f) for f in check_ids}
    pending: dict[str, str] = {}
    assigned: dict[str, str] = {}
    for fire_id in fire_ids:
        if fire_year(fire_id) is None or is_mono(fire_id):
            assigned[fire_id] = "omitted"
        elif fire_key(fire_id) in check_keys:
            assigned[fire_id] = "check"
        elif fire_year(fire_id) >= test2_year:
            assigned[fire_id] = "test2"
        else:
            pending.setdefault(fire_key(fire_id), ratio_split(
                fire_key(fire_id), seed, train_fraction, val_fraction))
            assigned[fire_id] = pending[fire_key(fire_id)]
    return assigned


def _ids_from_index(html: str, kind: str) -> list[str]:
    """Basenames on an index page whose names end with .{kind} and start with a date."""
    suffix = "." + kind.lower()
    found = []
    for href in HREF_ANY.findall(html):
        name = href.split("/")[-1].split("?")[0]
        if name.lower().endswith(suffix) and name[:8].isdigit():
            found.append(name[: -len(suffix)])
    if not found:
        raise RuntimeError(f"no {kind} links in the index page")
    return sorted(set(found))


def fetch_ids(session: requests.Session, url: str, kind: str, cfg) -> list[str]:
    page = get_with_retries(session, url, cfg.retries, cfg.backoff_s, cfg.timeout_s)
    return _ids_from_index(page.text, kind)


def render_csv(assigned: dict[str, str]) -> str:
    lines = ["fire_id,split"]
    lines.extend(f"{fire_id},{split}" for fire_id, split in sorted(assigned.items()))
    return "\n".join(lines) + "\n"


def write_split(assigned: dict[str, str], dest: Path, force: bool = False) -> Path:
    """Write dest. Refuse to replace a different non-empty file unless force."""
    text = render_csv(assigned)
    existing = dest.read_text(encoding="utf-8") if dest.is_file() else ""
    body = [ln for ln in existing.splitlines() if ln and not ln.startswith("fire_id,")]
    if existing == text:
        print(f"split unchanged: {dest}")
        return dest
    if body and not force:
        raise SystemExit(
            f"{dest} already has {len(body)} fires and differs; pass --force to replace")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    print(f"wrote {dest}: {len(assigned)} fires")
    return dest


def split_counts(assigned: dict[str, str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split in assigned.values():
        counts[split] = counts.get(split, 0) + 1
    return dict(sorted(counts.items()))


def make_split(dest: Path | None = None, force: bool = False) -> Path:
    """Download the tar and label indexes, assign every fire, write the csv."""
    cfg_all = OmegaConf.load(paths.configs_dir() / "data.yaml")
    cfg, split_cfg = cfg_all.download, cfg_all.split
    dest = dest or paths.figlib_split_file()
    session = requests.Session()
    session.headers["User-Agent"] = "SmokeSentry-DATA255 (coursework; low concurrency)"
    fire_ids = fetch_ids(session, cfg.tar_index_url, "tgz", cfg)
    check_ids = fetch_ids(session, cfg.labels_csv_index, "csv", cfg)
    missing = sorted(set(check_ids) - set(fire_ids))
    if missing:
        raise SystemExit(f"boxed fires missing from the tar index: {missing}")
    assigned = assign_sequences(
        fire_ids, check_ids, seed=int(split_cfg.seed),
        train_fraction=float(split_cfg.train_fraction),
        val_fraction=float(split_cfg.val_fraction),
        test2_year=int(split_cfg.test2_year))
    print(REPORT_SENTENCE)
    print(f"counts {split_counts(assigned)}")
    return write_split(assigned, dest, force)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-csv", type=Path, default=paths.figlib_split_file())
    ap.add_argument("--force", action="store_true", help="replace an existing split file")
    args = ap.parse_args(argv)
    make_split(args.split_csv, args.force)


if __name__ == "__main__":
    main()
