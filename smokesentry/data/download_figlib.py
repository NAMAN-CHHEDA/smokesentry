"""Resumable FIgLib downloader (task AG-2). JPEGs only, at most 4 parallel requests.

python -m smokesentry.data.download_figlib [--data-root DIR] [--fires F1 F2 ...] [--dry-run]
    [--source tar|crawl]

Default source is ``tar`` (configs/data.yaml): one .tgz per fire from the HPWREN Tar index,
plus the HPWREN-BB CSV and VOC label files. A fire directory with a ``.extracted`` stamp is
not downloaded again. The tarball is deleted after its JPEGs are on disk.

``crawl`` keeps the older per-folder HTML listing. HPWREN is a research network: keep
concurrency low, cache everything, and never re-download a file that already exists with a
matching size. Credit "http://hpwren.ucsd.edu/" when publishing.
"""

from __future__ import annotations

import argparse
import re
import shutil
import tarfile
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
        except requests.RequestException:
            if attempt == retries:
                raise
        else:
            if r.ok:
                return r
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
            if attempt == retries:
                r.raise_for_status()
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


def _new_session() -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = "SmokeSentry-DATA255 (coursework; low concurrency)"
    return session


def list_tar_fires(session: requests.Session, cfg) -> list[tuple[str, str]]:
    """(fire_id, tarball url) from the Tar index. hrefs may be quoted or not."""
    page = get_with_retries(session, cfg.tar_index_url, cfg.retries, cfg.backoff_s, cfg.timeout_s)
    found = []
    for href in re.findall(r"href=[\"']?([^\"'>\s]+)", page.text, flags=re.IGNORECASE):
        name = href.split("/")[-1]
        if name.lower().endswith(".tgz") and name[:8].isdigit():
            found.append((name[:-4], urljoin(cfg.tar_index_url, href)))
    if not found:
        raise RuntimeError(f"no tarballs listed at {cfg.tar_index_url}")
    return sorted(set(found))


def extract_jpegs(tgz: Path, fire_dir: Path) -> int:
    """Write JPEGs from a tarball into fire_dir. Names already on disk are skipped."""
    fire_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    with tarfile.open(tgz, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.lower().endswith(".jpg"):
                continue
            dest = fire_dir / Path(member.name).name
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            src = tar.extractfile(member)
            if src is None:
                continue
            part = dest.with_suffix(dest.suffix + ".part")
            with part.open("wb") as handle:
                shutil.copyfileobj(src, handle)
            part.replace(dest)
            written += 1
    return written


def fetch_fire(url: str, tgz: Path, fire_dir: Path, cfg) -> str:
    """Download one tarball if needed, extract JPEGs, stamp the folder, delete the tarball."""
    if (fire_dir / ".extracted").is_file() and any(fire_dir.glob("*.jpg")):
        return "skipped"
    session = _new_session()
    result = download_one(session, Job(url, tgz), cfg)
    if result.startswith("error"):
        return result
    try:
        extract_jpegs(tgz, fire_dir)
    except (tarfile.TarError, OSError) as exc:
        return f"error: {fire_dir.name}: {exc}"
    if not any(fire_dir.glob("*.jpg")):
        return f"error: no jpegs in {tgz.name}"
    (fire_dir / ".extracted").write_text("ok\n", encoding="utf-8")
    tgz.unlink(missing_ok=True)
    return "skipped" if result == "skipped" else "done"


def _download_hrefs(session: requests.Session, page_url: str, dest: Path, cfg,
                    suffixes: tuple[str, ...]) -> dict[str, int]:
    """Download files linked from one HTML page whose names end with one of suffixes."""
    dest.mkdir(parents=True, exist_ok=True)
    page = get_with_retries(session, page_url, cfg.retries, cfg.backoff_s, cfg.timeout_s)
    counts = {"done": 0, "skipped": 0, "error": 0}
    hrefs = re.findall(r"href=[\"']?([^\"'>\s]+)", page.text, flags=re.IGNORECASE)
    jobs = []
    for href in hrefs:
        name = href.split("/")[-1]
        if name.lower().endswith(suffixes):
            jobs.append(Job(urljoin(page_url, href), dest / name))
    for job in jobs:
        try:
            result = download_one(session, job, cfg)
        except (requests.RequestException, OSError) as exc:
            result = f"error: {exc}"
        counts[result if result in counts else "error"] += 1
        if str(result).startswith("error"):
            print(result)
    return counts


def download_labels(root: Path, cfg) -> None:
    """CSV files, then each fire's VOC xmls. Existing files with the right size are skipped."""
    session = _new_session()
    csv_dir = root / "raw" / "figlib_labels" / "csv"
    print("labels csv", _download_hrefs(session, cfg.labels_csv_index, csv_dir, cfg, (".csv",)))
    voc_root = root / "raw" / "figlib_labels" / "voc"
    page = get_with_retries(session, cfg.labels_voc_index, cfg.retries, cfg.backoff_s,
                            cfg.timeout_s)
    folders = re.findall(r"href=[\"']?([^\"'>\s]+/index\.html)", page.text, flags=re.IGNORECASE)
    if not folders:
        folders = [h for h in re.findall(r"href=[\"']?([^\"'>\s]+)", page.text, flags=re.I)
                   if h.endswith("/")]
    total = {"done": 0, "skipped": 0, "error": 0}
    for href in folders:
        fire = href.split("/")[0]
        counts = _download_hrefs(session, urljoin(cfg.labels_voc_index, href), voc_root / fire,
                                 cfg, (".xml",))
        for key in total:
            total[key] += counts[key]
        if counts["done"] == 0 and counts["skipped"] == 0 and counts["error"]:
            print("labels voc: xml files are not publicly readable; keeping the CSV boxes")
            break
    print("labels voc", total)


def download_tars(root: Path, cfg, fires: list[str] | None, dry_run: bool) -> dict[str, int]:
    """One tarball per fire into <root>/raw/figlib/{fire_id}/."""
    session = _new_session()
    listed = list_tar_fires(session, cfg)
    if fires:
        wanted = set(fires)
        listed = [item for item in listed if item[0] in wanted]
    print(f"{len(listed)} tarballs listed")
    counts = {"done": 0, "skipped": 0, "error": 0}
    if dry_run:
        return counts
    tgz_dir = root / "raw" / "figlib_tarballs"
    tgz_dir.mkdir(parents=True, exist_ok=True)
    out_dir = paths.raw_figlib_dir(root)
    workers = min(int(cfg.max_workers), 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_fire, url, tgz_dir / f"{fire_id}.tgz", out_dir / fire_id, cfg)
                   for fire_id, url in listed]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="figlib"):
            try:
                result = fut.result()
            except Exception as exc:  # keep going; errors are reported at the end
                result = f"error: {exc}"
            counts[result if result in counts else "error"] += 1
            if str(result).startswith("error"):
                print(result)
    download_labels(root, cfg)
    return counts


def download_crawl(root: Path, cfg, fires: list[str] | None, dry_run: bool) -> dict[str, int]:
    """Legacy crawler: one HTML directory per fire, JPEGs only."""
    session = _new_session()
    jobs = plan_jobs(session, paths.raw_figlib_dir(root), cfg, fires)
    print(f"{len(jobs)} JPEGs listed")
    counts = {"done": 0, "skipped": 0, "error": 0}
    if dry_run:
        return counts
    with ThreadPoolExecutor(max_workers=min(int(cfg.max_workers), 4)) as pool:
        futures = [pool.submit(download_one, session, job, cfg) for job in jobs]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="download"):
            try:
                result = fut.result()
            except Exception as exc:
                result = f"error: {exc}"
            counts[result if result in counts else "error"] += 1
            if str(result).startswith("error"):
                print(result)
    return counts


def download(root: str | Path | None = None, fires: list[str] | None = None,
             dry_run: bool = False, source: str | None = None) -> dict[str, int]:
    """Download FIgLib into <root>/raw/figlib/{fire_id}/. Returns counts."""
    cfg = OmegaConf.load(paths.configs_dir() / "data.yaml").download
    root_path = paths.data_root(root)
    which = source or str(cfg.get("source", "tar"))
    if which == "tar":
        return download_tars(root_path, cfg, fires, dry_run)
    if which == "crawl":
        return download_crawl(root_path, cfg, fires, dry_run)
    raise ValueError(f"unknown download source {which!r} (tar or crawl)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--fires", nargs="*", default=None, help="only these fire folders")
    ap.add_argument("--dry-run", action="store_true", help="list files without downloading")
    ap.add_argument("--source", choices=["tar", "crawl"], default=None)
    args = ap.parse_args(argv)
    counts = download(args.data_root, args.fires, args.dry_run, args.source)
    print(counts)
    if counts["error"] and counts["done"] + counts["skipped"] == 0:
        raise SystemExit(f"{counts['error']} downloads failed")
    if counts["error"]:
        print(f"{counts['error']} downloads failed; continuing with the fires on disk")


if __name__ == "__main__":
    main()
