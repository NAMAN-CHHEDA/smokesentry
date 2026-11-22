"""Sweep launcher for the temporal experiments E2, E3 and E4 (sprint plan N-2). Val only.

python scripts/run_e2.py --encoder-id mnv3l-v2 --experiment e2 --dry-run     # read the plan first
python scripts/run_e2.py --encoder-id mnv3l-v2 --experiment e2 --seeds 0     # seed 0 of everything
python scripts/run_e2.py --encoder-id mnv3l-v2 --experiment e2 --seeds 1 2   # then the other seeds
python scripts/run_e2.py --encoder-id mnv3l-v2 --experiment e3               # best window from e2
python scripts/run_e2.py --encoder-id mnv3l-v2 --experiment e4

Per job it runs, in order: temporal.train, temporal.predict --split val, and
eval.run_eval --split val --tune-on-val [--baseline-run ...]. Nothing here ever scores test.

    e2  "none" (T = 1) plus {lstm, gru, cfc} x T in {2, 4, 8}            (configs/sweep.yaml)
    e3  at the best window: CfC with / without timespans, LSTM with / without the dt feature
    e4  at the best configuration: aggregator transformer vs mean vs max

"Best" is the highest mean val AP over seeds among the e2 rows of runs/sweep_manifest.csv for this
encoder; override with --best-kind and --best-t. A finished job (same settings, with a tuned val
metrics file) is skipped, so re-running a command only does what is left. A job that raises is
recorded as "failed: ..." in the manifest and the sweep carries on. Every finished job upserts
one row into runs/sweep_manifest.csv: run_id, config, seed, val_ap, val_roc_auc, status.
The commands run in this process (main(argv) of each module), so --dry-run shows the equivalent
command lines to copy.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from omegaconf import DictConfig, OmegaConf

from smokesentry import paths
from smokesentry.temporal.models import resolve_temporal_input
from smokesentry.temporal.train import load_config, make_run_id, run_identity
from smokesentry.utils import today_yyyymmdd

MANIFEST_NAME = "sweep_manifest.csv"
MANIFEST_FIELDS = ["run_id", "config", "seed", "val_ap", "val_roc_auc", "status"]
E2_CONFIG = re.compile(r"^e2 (?P<kind>lstm|gru|cfc) T(?P<T>\d+)$")


@dataclass(frozen=True)
class Job:
    """One temporal-head run. Reference runs inside e3 / e4 are labelled e2 (they are E2 runs)."""

    experiment: str
    kind: str
    T: int
    seed: int
    tag: str | None = None
    overrides: tuple[str, ...] = ()

    @property
    def config(self) -> str:
        return f"{self.experiment} {self.kind} T{self.T}" + (f" {self.tag}" if self.tag else "")


@dataclass(frozen=True)
class Step:
    """One command: ``python -m <module> <argv>``, run in-process through module.main(argv)."""

    module: str
    argv: tuple[str, ...]

    def line(self) -> str:
        return "python -m " + self.module + " " + subprocess.list2cmdline(list(self.argv))


# --- the job lists ---------------------------------------------------------------------------
def e2_jobs(sweep: DictConfig, seeds: list[int], kinds: list[str] | None = None,
            windows: list[int] | None = None) -> list[Job]:
    """none (T = 1) plus every kind x window, seeds outermost so seed 0 covers everything first."""
    kinds = list(kinds or sweep.kinds)
    windows = [int(w) for w in (windows or sweep.windows)]
    jobs = []
    for seed in seeds:
        jobs.append(Job("e2", "none", 1, seed))
        jobs += [Job("e2", kind, T, seed) for kind in kinds for T in windows]
    return jobs


def e3_jobs(sweep: DictConfig, best_T: int, seeds: list[int]) -> list[Job]:
    """For each ablation: its reference run (the E2 run of that kind at best_T) and the ablation."""
    jobs = []
    for seed in seeds:
        for abl in sweep.e3:
            jobs.append(Job("e2", str(abl.kind), best_T, seed))
            jobs.append(Job("e3", str(abl.kind), best_T, seed, str(abl.tag), (str(abl.override),)))
    return jobs


def e4_jobs(sweep: DictConfig, best_kind: str, best_T: int, seeds: list[int]) -> list[Job]:
    """The transformer reference (the E2 run) and one run per other aggregator."""
    jobs = []
    for seed in seeds:
        jobs.append(Job("e2", best_kind, best_T, seed))
        jobs += [Job("e4", best_kind, best_T, seed, str(agg), (f"aggregator={agg}",))
                 for agg in sweep.e4_aggregators]
    return jobs


# --- config and commands ---------------------------------------------------------------------
def job_overrides(job: Job, encoder_id: str, sweep: DictConfig) -> list[str]:
    """key=value overrides for temporal.train. Windowed runs get temporal_input explicitly."""
    out = [f"encoder_id={encoder_id}", f"temporal={job.kind}", f"T={job.T}", f"seed={job.seed}"]
    if job.T >= 2:
        out.append(f"temporal_input={sweep.temporal_input_windowed}")
    if job.tag:
        out.append(f"run_tag={job.tag}")
    return out + list(job.overrides)


def job_config(job: Job, encoder_id: str, sweep: DictConfig, smoke: bool) -> DictConfig:
    """The config temporal.train would resolve for this job (smoke epochs applied like train())."""
    cfg = load_config(job_overrides(job, encoder_id, sweep))
    if smoke:
        cfg.epochs = cfg.smoke_test.epochs
    cfg.temporal_input = resolve_temporal_input(cfg.get("temporal_input"), int(cfg.T))
    return cfg


def run_prefix(cfg: DictConfig) -> str:
    """Start of the run folder name: temporal-{kind}-{encoder}-T{T}[-{tag}]-s{seed}-."""
    tag = f"-{cfg.run_tag}" if cfg.get("run_tag") else ""
    return f"temporal-{cfg.temporal}-{cfg.encoder_id}-T{cfg.T}{tag}-s{cfg.seed}-"


def _eval_args(baseline: Path | None) -> dict:
    return {"tune": True, "threshold": None, "theta": None, "k": None,
            "baseline_run": None if baseline is None else str(baseline)}


def find_run(runs_root: Path, cfg: DictConfig, smoke: bool) -> Path | None:
    """Newest run folder with this job's prefix, identity and smoke flag that has a best.pt."""
    want = run_identity(cfg)
    found = []
    if not runs_root.is_dir():
        return None
    for path in sorted(runs_root.iterdir()):
        saved_path = path / "config.yaml"
        if not (path.is_dir() and path.name.startswith(run_prefix(cfg)) and saved_path.is_file()
                and (path / "best.pt").is_file()):
            continue
        saved = OmegaConf.load(saved_path)
        if bool(saved.get("smoke_test")) != smoke:
            continue
        if str(saved.get("run_tag")) != str(cfg.get("run_tag")):
            continue
        if all(str(saved.get(k)) == v for k, v in want.items()):
            found.append(path)
    return found[-1] if found else None


def is_finished(run: Path | None, smoke: bool, baseline: Path | None) -> bool:
    """Trained to the end, predicted on val, and scored on val with tuning and this baseline."""
    if run is None or not (smoke or (run / "DONE").is_file()):
        return False
    metrics = paths.metrics_path(run, "val")
    if not (paths.preds_path(run, "val").is_file() and metrics.is_file()):
        return False
    args = json.loads(metrics.read_text(encoding="utf-8")).get("eval_args") or {}
    return args == _eval_args(baseline)


def job_steps(cfg: DictConfig, run: Path, data_root: Path | None, runs_root: Path | None,
              baseline: Path | None, smoke: bool, overrides: list[str]) -> list[Step]:
    """train -> predict (val) -> run_eval (val, tuned). Val only: the split is fixed here."""
    root = ["--data-root", str(data_root)] if data_root is not None else []
    train_argv = [*root, *(["--runs-root", str(runs_root)] if runs_root is not None else []),
                  *(["--smoke-test"] if smoke else []), *overrides]
    eval_argv = ["--run", str(run), "--split", "val", "--tune-on-val", *root,
                 *(["--baseline-run", str(baseline)] if baseline is not None else [])]
    return [Step("smokesentry.temporal.train", tuple(train_argv)),
            Step("smokesentry.temporal.predict", ("--run", str(run), "--split", "val", *root)),
            Step("smokesentry.eval.run_eval", tuple(eval_argv))]


# --- manifest --------------------------------------------------------------------------------
def read_manifest(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def upsert_manifest(path: Path, row: dict) -> None:
    """Add the row, or replace the one with the same run_id. Written atomically."""
    rows = [r for r in read_manifest(path) if r["run_id"] != row["run_id"]] + [row]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def val_scores(run: Path) -> tuple[str, str]:
    """(val AP, val ROC-AUC) from metrics_val.json's diagnostics block, "" when missing."""
    metrics = paths.metrics_path(run, "val")
    if not metrics.is_file():
        return "", ""
    diag = json.loads(metrics.read_text(encoding="utf-8")).get("diagnostics") or {}

    def cell(key: str) -> str:
        return "" if diag.get(key) is None else repr(float(diag[key]))

    return cell("average_precision"), cell("roc_auc")


def best_e2(rows: list[dict], encoder_id: str) -> tuple[str, int]:
    """(kind, T) of the e2 config with the highest mean val AP over seeds, among lstm/gru/cfc."""
    by_config = defaultdict(list)
    for row in rows:
        m = E2_CONFIG.match(row["config"])
        if m and f"-{encoder_id}-T" in row["run_id"] and row["val_ap"]:
            by_config[(m["kind"], int(m["T"]))].append(float(row["val_ap"]))
    if not by_config:
        raise SystemExit(f"no finished e2 rows for {encoder_id} in the manifest: run "
                         "--experiment e2 first, or pass --best-kind and --best-t")
    return max(sorted(by_config), key=lambda cfg: float(np.mean(by_config[cfg])))


# --- running ---------------------------------------------------------------------------------
def run_step(step: Step, quiet: bool = False) -> None:
    import importlib

    main = importlib.import_module(step.module).main
    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            main(list(step.argv))
    else:
        main(list(step.argv))


def plan_job(job: Job, args: argparse.Namespace, sweep: DictConfig) -> dict:
    """Everything needed to show or run one job."""
    cfg = job_config(job, args.encoder_id, sweep, args.smoke_test)
    runs_root = paths.runs_dir(args.runs_root)
    run = find_run(runs_root, cfg, args.smoke_test)
    done = is_finished(run, args.smoke_test, args.baseline_run)
    shown = run or runs_root / make_run_id(cfg, args.date)
    steps = job_steps(cfg, shown, args.data_root, args.runs_root, args.baseline_run,
                      args.smoke_test, job_overrides(job, args.encoder_id, sweep))
    return {"job": job, "cfg": cfg, "run": run, "finished": done, "run_id": shown.name,
            "steps": steps}


def execute(plan: dict, args: argparse.Namespace, sweep: DictConfig, manifest: Path) -> str:
    """Run one planned job (or note it is finished); returns its status. Upserts the manifest."""
    job, cfg = plan["job"], plan["cfg"]
    runs_root = paths.runs_dir(args.runs_root)
    status, run = "skipped", plan["run"]
    if not plan["finished"]:
        try:
            run_step(plan["steps"][0])
            run = find_run(runs_root, cfg, args.smoke_test)
            if run is None:
                raise RuntimeError("training finished but no matching run folder was found")
            for step in job_steps(cfg, run, args.data_root, args.runs_root, args.baseline_run,
                                  args.smoke_test, [])[1:]:
                run_step(step, quiet=step.module.endswith("run_eval"))
            status = "ok"
        except (Exception, SystemExit) as exc:  # a crashed run must not end the sweep
            status = "failed: " + " ".join(f"{type(exc).__name__}: {exc}".split())[:200]
    ap, auc = val_scores(run) if run is not None and status in ("ok", "skipped") else ("", "")
    upsert_manifest(manifest, {"run_id": run.name if run is not None else plan["run_id"],
                               "config": job.config, "seed": job.seed, "val_ap": ap,
                               "val_roc_auc": auc, "status": status})
    return status


def build_jobs(args: argparse.Namespace, sweep: DictConfig, manifest: Path) -> list[Job]:
    seeds = args.seeds if args.seeds else [int(s) for s in sweep.seeds]
    if args.experiment == "e2":
        return e2_jobs(sweep, seeds, args.kinds, args.windows)
    if bool(args.best_kind) != bool(args.best_t):
        raise SystemExit("pass --best-kind and --best-t together, or neither")
    if args.best_kind:
        kind, T = args.best_kind, args.best_t
    else:
        kind, T = best_e2(read_manifest(manifest), args.encoder_id)
        print(f"best e2 configuration for {args.encoder_id} (mean val AP over seeds): "
              f"{kind} T={T}")
    return e3_jobs(sweep, T, seeds) if args.experiment == "e3" else e4_jobs(sweep, kind, T, seeds)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder-id", required=True, help="feature cache, e.g. mnv3l-v2")
    ap.add_argument("--experiment", required=True, choices=["e2", "e3", "e4"])
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="default: seeds in configs/sweep.yaml")
    ap.add_argument("--kinds", nargs="+", choices=["lstm", "gru", "cfc"], default=None,
                    help="e2 only: restrict the kinds (default: all of configs/sweep.yaml)")
    ap.add_argument("--windows", type=int, nargs="+", default=None,
                    help="e2 only: restrict the windows T (default: all of configs/sweep.yaml)")
    ap.add_argument("--best-kind", choices=["lstm", "gru", "cfc"], default=None,
                    help="e3 / e4: use this instead of the best e2 row of the manifest")
    ap.add_argument("--best-t", type=int, default=None)
    ap.add_argument("--baseline-run", type=Path, default=None,
                    help="single-frame encoder run whose val FA rate caps the alarm sweep")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--runs-root", type=Path, default=None, help="default: <repo>/runs")
    ap.add_argument("--date", default=None,
                    help="yyyymmdd shown in --dry-run for runs that do not exist yet "
                         "(default: today, UTC). Real runs are named by temporal.train "
                         "with today's UTC date, whatever this says")
    ap.add_argument("--smoke-test", action="store_true", help="tiny runs, for fake data")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; run nothing")
    args = ap.parse_args(argv)
    args.date = args.date or today_yyyymmdd()
    sweep = OmegaConf.load(paths.configs_dir() / "sweep.yaml")
    manifest = paths.runs_dir(args.runs_root) / MANIFEST_NAME

    jobs = build_jobs(args, sweep, manifest)
    plans = [plan_job(job, args, sweep) for job in jobs]
    todo = [p for p in plans if not p["finished"]]
    print(f"{args.experiment} on {args.encoder_id}: {len(plans)} jobs, {len(todo)} to run, "
          f"{len(plans) - len(todo)} finished. Manifest: {manifest}")
    if args.dry_run:
        for p in plans:
            note = "finished, skipped" if p["finished"] else "to run"
            print(f"\n# {p['job'].config} seed {p['job'].seed} -> {p['run_id']} ({note})")
            if not p["finished"]:
                for step in p["steps"]:
                    print(step.line())
        return
    failed = []
    for i, p in enumerate(plans, 1):
        print(f"\n[{i}/{len(plans)}] {p['job'].config} seed {p['job'].seed} -> {p['run_id']}")
        status = execute(p, args, sweep, manifest)
        print(f"  {status}")
        if status.startswith("failed"):
            failed.append((p["run_id"], status))
    print(f"\ndone: {len(plans) - len(failed)} ok or skipped, {len(failed)} failed. "
          f"Manifest: {manifest}")
    for run_id, status in failed:
        print(f"  {run_id}: {status}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
