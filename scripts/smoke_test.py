"""End-to-end smoke test on a fresh fake data root (docs/SMOKE_TEST.md, steps a to j).

python scripts/smoke_test.py [--work-dir DIR] [--keep] [--skip-pytest] [--report FILE.md]

Writes everything (fake data, runs, tables) into a new temporary folder, never into
$SMOKESENTRY_DATA or <repo>/runs. CLIs are called in-process through their main(argv) so ~100
commands do not each pay the torch import; ruff, pytest, make_fake_data and the app server run
as real subprocesses.
Exits non-zero if any step fails.
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from smokesentry import contracts, paths
from smokesentry.paths import REPO_ROOT

PY = sys.executable
TEMPORAL_KINDS = ("none", "lstm", "gru", "cfc")
TS = (1, 2, 4)
SPLITS = ("val", "test")


class Ctx:
    """Shared state between steps."""

    def __init__(self, work: Path) -> None:
        self.work = work
        self.fake = work / "fake"
        self.runs = work / "runs"
        self.enc_run: Path | None = None
        self.temporal_runs: dict[str, Path] = {}
        self.det_run: Path | None = None
        self.xai_run: Path | None = None


RESULTS: list[dict] = []


def step(key: str, title: str, command: str) -> Callable:
    """Decorator: run the step, time it, record pass/fail and the returned note."""

    def wrap(fn: Callable[[Ctx], str]) -> Callable[[Ctx], None]:
        def run(ctx: Ctx) -> None:
            print(f"\n=== [{key}] {title} ===", flush=True)
            t = time.perf_counter()
            try:
                note, ok = fn(ctx) or "", True
            except Exception as e:  # report and continue with the next step
                traceback.print_exc()
                note, ok = f"{type(e).__name__}: {e}", False
            secs = time.perf_counter() - t
            RESULTS.append({"step": key, "title": title, "command": command,
                            "result": "PASS" if ok else "FAIL", "seconds": secs, "notes": note})
            print(f"--- [{key}] {'PASS' if ok else 'FAIL'} in {secs:.1f}s {note}", flush=True)

        run.key = key
        return run

    return wrap


def sh(args: list[str], timeout: int = 900, **kw) -> subprocess.CompletedProcess:
    """Run a subprocess in the repo root, echo its tail, raise on non-zero exit."""
    p = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout,
                       **kw)
    out = (p.stdout + p.stderr).strip().splitlines()
    print("\n".join(out[-15:]))
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(args[:4])} exited {p.returncode}")
    return p


def run_main(module_main: Callable[[list[str]], None], argv: list[str]) -> None:
    print("$ " + " ".join(argv))
    module_main(argv)


# --- a ---------------------------------------------------------------------------------------
def make_steps(skip_pytest: bool) -> list[Callable[[Ctx], None]]:
    @step("a1", "ruff", "ruff check .")
    def a1(ctx: Ctx) -> str:
        sh([PY, "-m", "ruff", "check", "."])
        return "clean"

    @step("a2", "pytest", "pytest")
    def a2(ctx: Ctx) -> str:
        if skip_pytest:
            return "skipped (--skip-pytest)"
        p = sh([PY, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider"],
               timeout=1800)
        return [ln for ln in p.stdout.splitlines() if " passed" in ln][-1].strip("= ")

    # --- b -----------------------------------------------------------------------------------
    @step("b", "fake data", "python scripts/make_fake_data.py --data-root <work>")
    def b(ctx: Ctx) -> str:
        t = time.perf_counter()
        sh([PY, "scripts/make_fake_data.py", "--data-root", str(ctx.work)])
        secs = time.perf_counter() - t
        if secs > 30:
            raise RuntimeError(f"make_fake_data took {secs:.1f}s (> 30 s)")
        return f"{secs:.1f}s incl. interpreter start"

    # --- c -----------------------------------------------------------------------------------
    @step("c", "encoder: train --smoke-test, extract_features, validate C4",
          "encoder.train --smoke-test pretrained=false; encoder.extract_features")
    def c(ctx: Ctx) -> str:
        from smokesentry.encoder import extract_features, train

        run_main(train.main, ["--config", "mnv3l", "--data-root", str(ctx.fake), "--runs-root",
                              str(ctx.runs), "--smoke-test", "pretrained=false"])
        ctx.enc_run = sorted(ctx.runs.glob("encoder-mnv3l-s0-*"))[-1]
        run_main(extract_features.main, ["--run", str(ctx.enc_run), "--encoder-id",
                                         "smoke-mnv3l", "--data-root", str(ctx.fake)])
        frames = pd.read_parquet(paths.frame_index_path(ctx.fake))
        for fire in frames["fire_id"].unique():
            contracts.validate_feature_file(paths.feature_file("smoke-mnv3l", fire, ctx.fake), 960)
        contracts.validate_feature_meta(paths.feature_meta_path("smoke-mnv3l", ctx.fake), 960)
        for split in SPLITS:
            sub = frames[frames["split"] == split]
            contracts.validate_preds(pd.read_parquet(paths.preds_path(ctx.enc_run, split)), sub)
        return f"{frames['fire_id'].nunique()} C4 files + meta valid; baseline C5 val/test valid"

    # --- d -----------------------------------------------------------------------------------
    def temporal_run(ctx: Ctx, overrides: list[str], splits=SPLITS, evaluate=True,
                     runs_root: Path | None = None) -> Path:
        from smokesentry.eval import run_eval
        from smokesentry.temporal import predict, train

        root = runs_root or ctx.runs
        run_main(train.main, ["--data-root", str(ctx.fake), "--runs-root", str(root),
                              "--smoke-test", *overrides])
        run = root / train.make_run_id(train.load_config(overrides))
        for split in splits:
            run_main(predict.main, ["--data-root", str(ctx.fake), "--run", str(run),
                                    "--split", split])
            if evaluate:
                run_main(run_eval.main, ["--data-root", str(ctx.fake), "--run", str(run),
                                         "--split", split])
        return run

    @step("d1", "temporal grid: {none,lstm,gru,cfc} x T{1,2,4}: train, predict, run_eval",
          "temporal.train --smoke-test temporal=K T=T; predict/run_eval --split val|test")
    def d1(ctx: Ctx) -> str:
        for kind in TEMPORAL_KINDS:
            for T in TS:
                key = f"{kind}-T{T}"
                ctx.temporal_runs[key] = temporal_run(
                    ctx, ["encoder_id=fake-mnv3l", f"temporal={kind}", f"T={T}"])
                for split in SPLITS:
                    contracts.validate_metrics(paths.metrics_path(ctx.temporal_runs[key], split))
        # the cache written by the smoke encoder is consumable too
        temporal_run(ctx, ["encoder_id=smoke-mnv3l", "temporal=cfc", "T=2"])
        return f"{len(ctx.temporal_runs)} runs x 2 splits, C5 + C8 valid; + cfc T2 on smoke-mnv3l"

    @step("d2", "report_tables over all runs", "eval.report_tables --split val|test")
    def d2(ctx: Ctx) -> str:
        from smokesentry.eval import report_tables

        notes = []
        for split in SPLITS:
            run_main(report_tables.main, ["--runs-root", str(ctx.runs), "--split", split,
                                          "--out-dir", str(ctx.work / "tables")])
            t = pd.read_csv(ctx.work / "tables" / f"tables_{split}.csv")
            notes.append(f"{split}: {len(t)} groups")
        return ", ".join(notes)

    # --- e -----------------------------------------------------------------------------------
    @step("e", "ablations: cfc no timespans, lstm no dt feature, aggregator mean/max",
          "temporal.train ... cfc_timespans=false | use_dt_feature=false | aggregator=mean|max")
    def e(ctx: Ctx) -> str:
        ablations = {
            "nots": ["temporal=cfc", "T=4", "cfc_timespans=false"],
            "nodt": ["temporal=lstm", "T=4", "use_dt_feature=false"],
            "mean": ["temporal=cfc", "T=4", "aggregator=mean"],
            "max": ["temporal=cfc", "T=4", "aggregator=max"],
        }
        for tag, ov in ablations.items():
            run = temporal_run(ctx, ["encoder_id=fake-mnv3l", f"run_tag={tag}", *ov],
                               evaluate=False)
            for split in SPLITS:
                contracts.validate_preds(pd.read_parquet(paths.preds_path(run, split)))
        # the ablations must not overwrite the main cfc-T4 run
        cfg = ctx.temporal_runs["cfc-T4"] / "config.yaml"
        if "cfc_timespans: false" in cfg.read_text() or "aggregator: mean" in cfg.read_text():
            raise RuntimeError("ablation overwrote the main cfc-T4 run")
        return "4 ablations trained + predicted; main cfc-T4 run untouched"

    # --- f -----------------------------------------------------------------------------------
    @step("f", "alarm (theta, k) sweep on val with the encoder baseline FA cap",
          "eval.run_eval --split val --tune-on-val, then --split test with frozen settings")
    def f(ctx: Ctx) -> str:
        from smokesentry.eval import run_eval

        run = ctx.temporal_runs["cfc-T4"]
        out = []
        for split in SPLITS:
            argv = ["--data-root", str(ctx.fake), "--run", str(run), "--split", split,
                    "--baseline-run", str(ctx.enc_run)]
            if split == "val":
                argv.append("--tune-on-val")
            run_main(run_eval.main, argv)
            m = json.loads(paths.metrics_path(run, split).read_text())
            contracts.validate_metrics(m)
            if m["tuned_on"] != "val":
                raise RuntimeError("metrics not marked tuned_on=val")
            out.append(f"{split}: theta={m['alarm']['theta']} k={m['alarm']['k']}")
        sweep = pd.read_csv(run / "alarm_sweep_val.csv")
        if len(sweep) not in (13 * 3, 14 * 3):  # + the tuned frame threshold if off-grid
            raise RuntimeError(f"sweep has {len(sweep)} rows, expected 39 or 42")
        run_main(run_eval.main, ["--data-root", str(ctx.fake), "--run", str(run), "--split",
                                 "val", "--rescore", "--plots"])
        if not (run / "plots_val" / "p_vs_minutes.png").is_file():
            raise RuntimeError("--plots wrote no p_vs_minutes.png")
        diag = json.loads(paths.metrics_path(run, "val").read_text())["diagnostics"]
        return (f"{len(sweep)}-point sweep; {', '.join(out)}; rescore+plots ok, "
                f"val ROC-AUC {diag['roc_auc']:.3f}")

    # --- g -----------------------------------------------------------------------------------
    @step("g", "detector: box conversion, figlib_to_yolo toy box, train --smoke-test, predict",
          "detector.figlib_to_yolo (toy); detector.train --smoke-test; detector.predict")
    def g(ctx: Ctx) -> str:
        from smokesentry.detector import predict, train
        from smokesentry.detector.figlib_to_yolo import build_figlib_yolo, raw_box_to_yolo

        cx, cy, w, h = raw_box_to_yolo([512, 768, 1024, 1024], 1536, 2048)
        if not (0 < cx < 1 and 0 < cy < 1 and 0 < w < 1 and 0 < h < 1):
            raise RuntimeError("box conversion out of range")
        if raw_box_to_yolo([0, 0, 100, 100], 1536, 2048) is not None:
            raise RuntimeError("a box in the cropped sky band must be dropped")
        frames = pd.read_parquet(paths.frame_index_path(ctx.fake))
        pos = frames[(frames["split"] == "train") & (frames["label"] == 1)].head(2)
        toy = {f: {"boxes": [[450, 900, 1000, 1150]]} for f in pos["frame_id"]}
        data_yaml = build_figlib_yolo(ctx.fake, toy)
        labels = list((data_yaml.parent / "labels" / "train").glob("*.txt"))
        n_box = sum(1 for p in labels if p.read_text().strip())
        if n_box != 2:
            raise RuntimeError(f"expected 2 labelled frames, got {n_box}")
        run_main(train.main, ["--config", "dfire", "--data-root", str(ctx.fake), "--runs-root",
                              str(ctx.runs), "--smoke-test"])
        ctx.det_run = ctx.runs / "det-yolo11s-dfire-s0-smoke"
        run_main(predict.main, ["--weights", str(ctx.det_run / "weights" / "best.pt"), "--run",
                                str(ctx.det_run), "--split", "test", "--data-root",
                                str(ctx.fake), "--imgsz", "320"])
        contracts.validate_detections(pd.read_parquet(paths.detections_path(ctx.det_run, "test")))
        return f"{len(labels)} figlib YOLO labels ({n_box} with boxes); 1-epoch yolo11n; C6+C5"

    # --- h -----------------------------------------------------------------------------------
    @step("h", "explain: Grad-CAM + Grad-CAM++ on 2 frames, stitch, C7 PNGs, pointing",
          "explain.gradcam frame_heatmap + stitch.write_heatmap; pointing on a toy box")
    def h(ctx: Ctx) -> str:
        from smokesentry.data.datasets import load_frame
        from smokesentry.encoder.extract_features import load_encoder_run
        from smokesentry.explain.gradcam import frame_heatmap
        from smokesentry.explain.pointing import (
            pointing_hit,
            random_baseline,
            summarize_pointing,
            write_pointing_csv,
        )
        from smokesentry.explain.stitch import write_heatmap

        clf, _ = load_encoder_run(ctx.enc_run)
        frames = pd.read_parquet(paths.frame_index_path(ctx.fake))
        two = frames[(frames["split"] == "test") & (frames["label"] == 1)].head(2)
        ctx.xai_run = ctx.runs / "xai-smoke"
        rows = []
        toy_box = [408, 408, 836, 632]  # tiles 20 + 21, where the fake blob is
        for method in ("gradcam", "gradcampp"):
            for r in two.itertuples(index=False):
                heat = frame_heatmap(clf, load_frame(paths.resolve(r.proc_path, ctx.fake)), method)
                out = write_heatmap(heat, ctx.xai_run, r.fire_id, int(r.offset_s))
                contracts.validate_heatmap(out)
                rows.append({"fire_id": r.fire_id, "offset_s": int(r.offset_s), "method": method,
                             "hit": pointing_hit(heat, [toy_box])})
        write_pointing_csv(rows, ctx.xai_run)
        toy = np.zeros((1040, 1856), np.uint8)
        toy[500, 600] = 255
        if not pointing_hit(toy, [toy_box]) or pointing_hit(toy, [[0, 0, 10, 10]]):
            raise RuntimeError("pointing hit logic wrong on the toy box")
        rate = summarize_pointing(pd.DataFrame(rows))["hit_rate"].tolist()
        return (f"4 C7 PNGs valid; toy pointing ok; random baseline "
                f"{random_baseline([toy_box]):.3f}; untrained hit rates {rate}")

    # --- i -----------------------------------------------------------------------------------
    @step("i", "app: uvicorn + health, fires, timeline, overlays, replay WebSocket",
          "python -m smokesentry.app.server --data-root <fake> --runs-root <runs>")
    def i(ctx: Ctx) -> str:
        from websockets.sync.client import connect

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        proc = subprocess.Popen([PY, "-m", "smokesentry.app.server", "--data-root",
                                 str(ctx.fake), "--runs-root", str(ctx.runs), "--port",
                                 str(port)], cwd=REPO_ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        base = f"http://127.0.0.1:{port}"

        def get(path: str):
            with urllib.request.urlopen(base + path, timeout=10) as r:
                body = r.read()
                return json.loads(body) if r.headers.get_content_type() == "application/json" \
                    else body

        try:
            for _ in range(120):
                try:
                    if get("/api/health") == {"ok": True}:
                        break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("server did not become healthy in 60 s")
            fires = get("/api/fires?split=test")
            fire = fires[0]["fire_id"]
            run_id = ctx.temporal_runs["cfc-T4"].name
            t = get(f"/api/fires/{fire}/timeline?run_id={run_id}")
            q = f"run_id={run_id}&det_run={ctx.det_run.name}&xai_run={ctx.xai_run.name}"
            ov = get(f"/api/frames/{fire}/0/overlays?{q}")
            img = get(f"/api/frames/{fire}/0/image")
            msgs = []
            with connect(f"ws://127.0.0.1:{port}/api/replay/{fire}?run_id={run_id}&speed=600") \
                    as ws:
                for _ in range(3):
                    msgs.append(json.loads(ws.recv(timeout=10)))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        if len(t["offsets"]) != len(t["p_smoke"]) or len(ov["p_tiles"]) != 45:
            raise RuntimeError("timeline/overlays shape wrong")
        if not img.startswith(b"\xff\xd8") or [set(m) for m in msgs] != [
                {"offset_s", "p_smoke", "alarm"}] * 3:
            raise RuntimeError("image or replay messages wrong")
        return (f"{len(fires)} test fires; timeline {len(t['offsets'])} frames; overlays "
                f"{len(ov['boxes'])} boxes, heatmap={'yes' if ov['heatmap_url'] else 'no'}; "
                f"3 WS messages")

    # --- j -----------------------------------------------------------------------------------
    @step("j", "determinism: same seed-0 temporal run twice -> identical preds and metrics",
          "temporal.train temporal=cfc T=4 seed=0 (x2); predict; run_eval")
    def j(ctx: Ctx) -> str:
        outs = []
        for rep in (1, 2):
            run = temporal_run(ctx, ["encoder_id=fake-mnv3l", "temporal=cfc", "T=4", "seed=0"],
                               runs_root=ctx.work / f"det{rep}")
            m = json.loads(paths.metrics_path(run, "test").read_text())
            for k in ("created_utc", "git_commit"):
                m.pop(k)
            outs.append((pd.read_parquet(paths.preds_path(run, "test")), m))
        (p1, m1), (p2, m2) = outs
        if m1 != m2:
            raise RuntimeError(f"metrics differ: {m1} vs {m2}")
        if not np.array_equal(p1["p_smoke"].to_numpy(), p2["p_smoke"].to_numpy()):
            raise RuntimeError("p_smoke differs between identical runs")
        return "metrics JSON and p_smoke bit-identical"

    return [a1, a2, b, c, d1, d2, e, f, g, h, i, j]


def markdown_table(results: list[dict]) -> str:
    lines = ["| Step | What | Command | Result | Time (s) | Notes |", "|---|---|---|---|---|---|"]
    for r in results:
        note, cmd = (str(r[k]).replace("|", "/").replace("\n", " ") for k in ("notes", "command"))
        lines.append(f"| {r['step']} | {r['title']} | `{cmd}` | {r['result']} | "
                     f"{r['seconds']:.1f} | {note} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, default=None, help="default: a new temp folder")
    ap.add_argument("--keep", action="store_true", help="keep the work folder afterwards")
    ap.add_argument("--skip-pytest", action="store_true")
    ap.add_argument("--report", type=Path, default=None, help="also write the table here")
    args = ap.parse_args(argv)
    work = args.work_dir or Path(tempfile.mkdtemp(prefix="smokesentry_smoke_"))
    work.mkdir(parents=True, exist_ok=True)
    print(f"work dir: {work}")
    ctx = Ctx(work)
    t0 = time.perf_counter()
    for s in make_steps(args.skip_pytest):
        s(ctx)
    table = markdown_table(RESULTS)
    print("\n" + table)
    if args.report:
        args.report.write_text(table, encoding="utf-8")
    failed = [r["step"] for r in RESULTS if r["result"] == "FAIL"]
    print(f"total {time.perf_counter() - t0:.0f}s; "
          + (f"FAILED: {failed}" if failed else "all steps passed"))
    if args.keep or failed:
        print(f"kept {work}")
    else:
        shutil.rmtree(work, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
