"""Resumable FIgLib downloader (task AG-2). JPEGs only, at most 4 parallel requests.

python -m smokesentry.data.download_figlib [--data-root DIR] [--fires F1 F2 ...] [--dry-run]

HPWREN is a research network: keep concurrency low, cache everything, and never re-download a
file that already exists with a matching size. Credit "http://hpwren.ucsd.edu/" when publishing.
"""

from __future__ import annotations

import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin

import requests
from omegaconf import OmegaConf
from tqdm import tqdm

from smokesentry import paths

HREF_RE = re.compile(r'href="([^"?#]+)"', re.IGNORECASE)
FIRE_DIR_RE = re.compile(r"^\d{8}_[^/]+/$")


@dataclass(frozen=True)
class Job:
    url: str
    dest: Path


def get_with_retries(session: requests.Session, url: str, retries: int, backoff_s: float,
                     timeout_s: float, **kw) -> requests.Response:
    """GET with exponential backoff (backoff_s * 2**attempt) on errors and 5xx/429."""
    for attempt in range(retries + 1):
        try:
            r = session.get(url, timeout=timeout_s, **kw)
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r
        except requests.RequestException:
            if attempt == retries:
                raise
        time.sleep(backoff_s * 2**attempt)
    raise RuntimeError(f"giving up on {url}")


def list_links(session: requests.Session, url: str, cfg) -> list[str]:
    """Hrefs on an Apache-style directory listing page."""
    r = get_with_retries(session, url, cfg.retries, cfg.backoff_s, cfg.timeout_s)
    return [h for h in HREF_RE.findall(r.text) if not h.startswith(("/", "..", "http"))]


def plan_jobs(session: requests.Session, out_dir: Path, cfg,
              fires: list[str] | None = None) -> list[Job]:
    """Crawl the sequence folders and list every JPEG (MP4 and other files are skipped)."""
    fire_dirs = [h for h in list_links(session, cfg.base_url, cfg) if FIRE_DIR_RE.match(h)]
    if fires:
        wanted = {f.rstrip("/") for f in fires}
        fire_dirs = [d for d in fire_dirs if d.rstrip("/") in wanted]
    jobs = []
    for d in tqdm(fire_dirs, desc="listing fires"):
        fire_url = urljoin(cfg.base_url, d)
        for h in list_links(session, fire_url, cfg):
            if h.lower().endswith(".jpg"):
                jobs.append(Job(urljoin(fire_url, h), out_dir / d.rstrip("/") / Path(h).name))
    return jobs


def download_one(session: requests.Session, job: Job, cfg) -> str:
    """Download one file to a .part file, then rename. Skips files with a matching size."""
    head = session.head(job.url, timeout=cfg.timeout_s, allow_redirects=True)
    size = int(head.headers.get("Content-Length", -1)) if head.ok else -1
    if job.dest.exists() and (size < 0 or job.dest.stat().st_size == size):
        return "skipped"
    job.dest.parent.mkdir(parents=True, exist_ok=True)
    part = job.dest.with_suffix(job.dest.suffix + ".part")
    r = get_with_retries(session, job.url, cfg.retries, cfg.backoff_s, cfg.timeout_s,
                         stream=True)
    with open(part, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 16):
            f.write(chunk)
    if size >= 0 and part.stat().st_size != size:
        part.unlink()
        return f"error: size mismatch {job.url}"
    part.replace(job.dest)
    return "done"


def download(root: str | Path | None = None, fires: list[str] | None = None,
             dry_run: bool = False) -> dict[str, int]:
    """Download FIgLib JPEGs into <root>/raw/figlib/{fire_id}/. Returns counts."""
    cfg = OmegaConf.load(paths.configs_dir() / "data.yaml").download
    out_dir = paths.raw_figlib_dir(root)
    session = requests.Session()
    session.headers["User-Agent"] = "SmokeSentry-DATA255 (coursework; low concurrency)"
    jobs = plan_jobs(session, out_dir, cfg, fires)
    print(f"{len(jobs)} JPEGs listed")
    counts = {"done": 0, "skipped": 0, "error": 0}
    if dry_run:
        return counts
    with ThreadPoolExecutor(max_workers=min(int(cfg.max_workers), 4)) as pool:
        futures = [pool.submit(download_one, session, j, cfg) for j in jobs]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="download"):
            try:
                res = fut.result()
            except Exception as e:  # keep going; errors are reported at the end
                res = f"error: {e}"
            counts[res if res in counts else "error"] += 1
            if res.startswith("error"):
                print(res)
    return counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--fires", nargs="*", default=None, help="only these fire folders")
    ap.add_argument("--dry-run", action="store_true", help="list files without downloading")
    args = ap.parse_args(argv)
    print(download(args.data_root, args.fires, args.dry_run))


if __name__ == "__main__":
    main()
