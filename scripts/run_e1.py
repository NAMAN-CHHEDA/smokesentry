"""E1 encoder comparison launcher (sprint plan M-4; design doc section 9, experiment E1).

python scripts/run_e1.py --dry-run
python scripts/run_e1.py --dry-run --seeds 0
python scripts/run_e1.py --smoke-test --dry-run          # fake-data sized plan

Prints (or runs) the exact commands for the three E1 encoders × seeds 0/1/2 from
configs/sweep.yaml ``e1``. Order is deterministic: encoder order in the yaml, then seed.
E1 ``encoder_id`` values are isolated (``*-e1``) so extraction cannot overwrite Ayush's
shared ``mnv3l-v2`` / cache-head caches.

Per job, in order (val only — nothing here ever scores or tunes on test):

    python -m smokesentry.encoder.train --config <cfg> seed=<s> supervision=mil ...
    python -m smokesentry.encoder.extract_features --run <run> --encoder-id <id> \\
        --baseline-splits val ...
    python -m smokesentry.eval.run_eval --run <run> --split val --tune-on-val ...

run_id = encoder-{name}-s{seed}-{yyyymmdd} (name from the encoder yaml). A finished job
(matching train identity with DONE+best.pt, C4 meta for the encoder_id, preds_val, and
tuned metrics_val) is skipped. --dry-run never trains or writes. Without --dry-run, jobs
run one at a time and the launcher stops on the first failure.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from smokesentry import paths
from smokesentry.contracts import validate_feature_meta
from smokesentry.encoder.train import _mil_r, load_config
from smokesentry.utils import today_yyyymmdd


@dataclass(frozen=True)
class EncoderSpec:
    """One E1 encoder variant: train config file stem, C4 encoder_id, display label."""

    label: str
    config: str
    encoder_id: str


@dataclass(frozen=True)
class Job:
    """One E1 row: encoder variant × seed."""

    encoder: EncoderSpec
    seed: int

    @property
    def label(self) -> str:
        return self.encoder.label


@dataclass(frozen=True)
class Step:
    """One command: ``python -m <module> <argv>``."""

    module: str
    argv: tuple[str, ...]

    def line(self) -> str:
        return "python -m " + self.module + " " + subprocess.list2cmdline(list(self.argv))


def load_e1(sweep: DictConfig | None = None) -> DictConfig:
    """configs/sweep.yaml ``e1`` block."""
    sweep = sweep or OmegaConf.load(paths.configs_dir() / "sweep.yaml")
    if sweep.get("e1") is None:
        raise SystemExit("configs/sweep.yaml is missing the e1 block")
    return sweep.e1


def e1_encoders(e1: DictConfig) -> list[EncoderSpec]:
    return [EncoderSpec(str(row.label), str(row.config), str(row.encoder_id))
            for row in e1.encoders]


def e1_jobs(e1: DictConfig, seeds: list[int] | None = None) -> list[Job]:
    """Encoder-major order: for each encoder in yaml order, every seed."""
    seeds = [int(s) for s in (seeds if seeds is not None else e1.seeds)]
    return [Job(enc, seed) for enc in e1_encoders(e1) for seed in seeds]


def train_overrides(job: Job, e1: DictConfig) -> list[str]:
    """key=value overrides for encoder.train (seed + e1.train_overrides)."""
    return [f"seed={job.seed}", *[str(o) for o in (e1.train_overrides or [])]]


def job_config(job: Job, e1: DictConfig, smoke: bool) -> DictConfig:
    """Config encoder.train would resolve (smoke epochs applied like train())."""
    cfg = load_config(job.encoder.config, train_overrides(job, e1))
    if cfg.get("supervision") is None:
        cfg.supervision = "tiles"
    if smoke:
        cfg.epochs = cfg.smoke_test.epochs
        cfg.batch_frames = cfg.smoke_test.batch_frames
    return cfg


def make_run_id(cfg: DictConfig, date: str) -> str:
    """encoder-{name}-s{seed}-{yyyymmdd}."""
    return f"encoder-{cfg.name}-s{cfg.seed}-{date}"


def run_prefix(cfg: DictConfig) -> str:
    return f"encoder-{cfg.name}-s{cfg.seed}-"


def train_identity(cfg: DictConfig) -> dict[str, str]:
    """Identity keys matching smokesentry.encoder.train → training_run expect."""
    mil_r = _mil_r(cfg)
    min_pos = cfg.get("labels", {}).get("min_pos_offset_s") if cfg.get("labels") else None
    return {
        "name": str(cfg.name), "seed": str(int(cfg.seed)), "epochs": str(int(cfg.epochs)),
        "supervision": str(cfg.supervision), "batch_frames": str(int(cfg.batch_frames)),
        "select_metric": str(cfg.get("select_metric", "ap")),
        "min_pos_offset_s": str(min_pos), "mil_r": str(mil_r),
    }


def find_run(runs_root: Path, cfg: DictConfig, smoke: bool) -> Path | None:
    """Newest matching encoder run with best.pt (and DONE unless smoke)."""
    if not runs_root.is_dir():
        return None
    want = train_identity(cfg)
    found = []
    for path in sorted(runs_root.iterdir()):
        cfg_path = path / "config.yaml"
        if not (path.is_dir() and path.name.startswith(run_prefix(cfg)) and cfg_path.is_file()
                and (path / "best.pt").is_file()):
            continue
        saved = OmegaConf.load(cfg_path)
        if bool(saved.get("smoke_test")) != smoke:
            continue
        if any(str(saved.get(k)) != v for k, v in want.items()):
            continue
        if not smoke and not (path / "DONE").is_file():
            continue
        found.append(path)
    return found[-1] if found else None


def _eval_args() -> dict:
    return {"tune": True, "threshold": None, "theta": None, "k": None, "baseline_run": None}


def cache_ready(encoder_id: str, data_root: Path | None) -> bool:
    """C4 meta.json exists and validates (features themselves may be many fires)."""
    meta = paths.feature_meta_path(encoder_id, data_root)
    if not meta.is_file():
        return False
    try:
        validate_feature_meta(meta)
    except (AssertionError, OSError, ValueError, KeyError, json.JSONDecodeError):
        return False
    return True


def is_finished(run: Path | None, encoder_id: str, data_root: Path | None, smoke: bool) -> bool:
    """Trained, extracted C4 meta, predicted on val, and scored on val with --tune-on-val."""
    if run is None:
        return False
    if not smoke and not (run / "DONE").is_file():
        return False
    if not (run / "best.pt").is_file():
        return False
    if not cache_ready(encoder_id, data_root):
        return False
    metrics = paths.metrics_path(run, "val")
    if not (paths.preds_path(run, "val").is_file() and metrics.is_file()):
        return False
    args = json.loads(metrics.read_text(encoding="utf-8")).get("eval_args") or {}
    return args == _eval_args()


def job_steps(job: Job, e1: DictConfig, run: Path, data_root: Path | None,
              runs_root: Path | None, smoke: bool) -> list[Step]:
    """train → extract (baseline val) → run_eval (val, tuned)."""
    root = ["--data-root", str(data_root)] if data_root is not None else []
    runs = ["--runs-root", str(runs_root)] if runs_root is not None else []
    train_argv = ["--config", job.encoder.config, *root, *runs,
                  *(["--smoke-test"] if smoke else []), *train_overrides(job, e1)]
    if smoke:
        train_argv.append("pretrained=false")
    extract_argv = ["--run", str(run), "--encoder-id", job.encoder.encoder_id,
                    "--baseline-splits", "val", *root]
    eval_argv = ["--run", str(run), "--split", "val", "--tune-on-val", *root]
    return [
        Step("smokesentry.encoder.train", tuple(train_argv)),
        Step("smokesentry.encoder.extract_features", tuple(extract_argv)),
        Step("smokesentry.eval.run_eval", tuple(eval_argv)),
    ]


def plan_job(job: Job, args: argparse.Namespace, e1: DictConfig) -> dict:
    cfg = job_config(job, e1, args.smoke_test)
    runs_root = paths.runs_dir(args.runs_root)
    run = find_run(runs_root, cfg, args.smoke_test)
    done = is_finished(run, job.encoder.encoder_id, args.data_root, args.smoke_test)
    shown = run or runs_root / make_run_id(cfg, args.date)
    steps = job_steps(job, e1, shown, args.data_root, args.runs_root, args.smoke_test)
    return {"job": job, "cfg": cfg, "run": run, "finished": done, "run_id": shown.name,
            "steps": steps}


def run_step(step: Step, quiet: bool = False) -> None:
    main = importlib.import_module(step.module).main
    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            main(list(step.argv))
    else:
        main(list(step.argv))


def execute(plan: dict, args: argparse.Namespace, e1: DictConfig) -> None:
    """Run one unfinished job; raises on failure. Re-resolves the run folder after train."""
    job, cfg = plan["job"], plan["cfg"]
    runs_root = paths.runs_dir(args.runs_root)
    run_step(plan["steps"][0])
    run = find_run(runs_root, cfg, args.smoke_test)
    if run is None:
        # smoke_test writes today's folder without DONE; accept that run_id
        candidate = runs_root / plan["run_id"]
        if not (candidate / "best.pt").is_file():
            raise RuntimeError("training finished but no matching run folder was found")
        run = candidate
    for step in job_steps(job, e1, run, args.data_root, args.runs_root, args.smoke_test)[1:]:
        run_step(step, quiet=step.module.endswith("run_eval"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="default: seeds in configs/sweep.yaml e1")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--runs-root", type=Path, default=None, help="default: <repo>/runs")
    ap.add_argument("--date", default=None,
                    help="yyyymmdd shown in --dry-run for runs that do not exist yet "
                         "(default: today UTC). Real runs are named by encoder.train")
    ap.add_argument("--smoke-test", action="store_true",
                    help="tiny runs + pretrained=false (fake data / CI)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; run nothing")
    args = ap.parse_args(argv)
    args.date = args.date or today_yyyymmdd()
    e1 = load_e1()
    jobs = e1_jobs(e1, args.seeds)
    plans = [plan_job(job, args, e1) for job in jobs]
    todo = [p for p in plans if not p["finished"]]
    print(f"e1: {len(plans)} jobs, {len(todo)} to run, {len(plans) - len(todo)} finished")
    if args.dry_run:
        for p in plans:
            job = p["job"]
            note = "finished, skipped" if p["finished"] else "to run"
            print(f"\n# {job.label} seed {job.seed} -> {p['run_id']} ({note})")
            print(f"# config={job.encoder.config} encoder_id={job.encoder.encoder_id}")
            if not p["finished"]:
                for step in p["steps"]:
                    print(step.line())
        return
    for i, p in enumerate(plans, 1):
        job = p["job"]
        print(f"\n[{i}/{len(plans)}] {job.label} seed {job.seed} -> {p['run_id']}")
        if p["finished"]:
            print("  skipped (finished)")
            continue
        try:
            execute(p, args, e1)
            print("  ok")
        except (Exception, SystemExit) as exc:
            print(f"  failed: {type(exc).__name__}: {exc}")
            sys.exit(1)


if __name__ == "__main__":
    main()
