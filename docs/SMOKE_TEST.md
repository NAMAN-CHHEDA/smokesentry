# Clean-room smoke test

Written for: teammates checking that a fresh checkout works before building on it.

**Re-run it yourself:** `python scripts/smoke_test.py` (about 5–10 min on a laptop CPU). It makes a
new temporary fake data root, runs steps a–j below, prints this table, and exits non-zero if any
step fails. It never touches your `SMOKESENTRY_DATA` folder or `<repo>/runs`. Options:
`--keep` (keep the work folder), `--skip-pytest`, `--report FILE.md`.

## M-7 re-check (2026-11-23)

Fresh clone of `main` at `cccaccd` (outside the development checkout), new `.venv`, README setup
typed literally on macOS 27.0.1 with Python 3.12.2 (satisfies `requires-python >=3.11`). Absolute
`SMOKESENTRY_DATA` pointed at a disposable folder. Results (fake data only; not model quality):

| Check | Result |
|---|---|
| `pip install -r requirements.txt` + `pip install -e .` | PASS |
| `import smokesentry` / `fake_root()` | PASS |
| `python scripts/make_fake_data.py` | PASS (6 fires, train/val/test, 45-tile geometry) |
| `ruff check .` | PASS |
| `pytest -q` | PASS — 255 passed |
| `python scripts/smoke_test.py` (steps a–j) | PASS — ~497 s wall; all steps passed |
| Real artifact reproduction (MobileNetV3 `encoder-mnv3l-s0-20261116`, CPU) | PASS — `run_eval` val and test rescore bit-matched Ayush's `metrics_val.json` / `metrics_test.json`; see the M-7 row in CONTEXT.md. DINOv2 not re-run |

Also verified: `scripts/run_e1.py --smoke-test --dry-run` prints nine `*-e1` jobs and writes no
artifacts; `python -m smokesentry.encoder.latency --smoke-test` writes a non-production JSON.
Do not treat smoke timings or fake metrics as real-data results. See README for the DINOv2
`load_encoder_run` / `pretrained=False` caveat (documented, not patched in M-7).

## How this run was done (original, 2026-10-26)

- **Date:** 2026-10-26, on Windows 11, Python 3.11.5, torch 2.14.1+cpu (Intel Core i3 laptop,
  CPU only).
- **Fresh clone:** `git clone` of `main` into a temp folder outside the workspace, a new `.venv`,
  then the README setup steps typed literally.
- **Steps a–j:** run with `scripts/smoke_test.py` inside that clone. It calls each CLI's `main(argv)`
  in-process. ruff, pytest, `make_fake_data` and the app server run as real subprocesses.
- **Final check:** after the fixes were pushed, a second fresh clone ran the script again. The
  table below is from that final run. Both temp clones were deleted afterwards.

## Results (original table from 710db97)

Final run: a fresh clone of `main` at 710db97 from GitHub, with a new `.venv` and the README
setup typed literally. The run took 267 s wall time; `scripts/smoke_test.py` exited 0.

| Step | What | Command | Result | Time (s) | Notes |
|---|---|---|---|---|---|
| setup | README setup steps, literally | `git clone`, `python -m venv .venv`, `activate`, `pip install -r requirements.txt`, `pip install -e .`, `git config core.hooksPath .githooks`, `copy .env.example .env` (absolute path set) | PASS | — | First clone (before fixes): the quickstart's `$FAKE` and the `.env` example were wrong (bugs 2–4) |
| setup | README fake data + tests | `python scripts/make_fake_data.py`; `pytest -q` | PASS | 8.3 / 72.7 | "117 passed in 72.65s"; `-q` now shows the count (bug 5) |
| a1 | ruff | `ruff check .` | PASS | 3.0 | clean |
| a2 | pytest | `pytest` | PASS | 67.7 | 117 passed in 65.42s |
| b | fake data | `python scripts/make_fake_data.py --data-root <work>` | PASS | 13.9 | incl. interpreter start (< 30 s) |
| c | encoder: train --smoke-test, extract_features, validate C4 | `encoder.train --smoke-test pretrained=false; encoder.extract_features` | PASS | 114.8 | 6 C4 files + meta valid; baseline C5 val/test valid |
| d1 | temporal grid {none,lstm,gru,cfc} × T{1,2,4}: train, predict, run_eval | `temporal.train --smoke-test temporal=K T=T; predict / run_eval --split val, test` | PASS | 16.1 | 12 runs × 2 splits, C5 + C8 valid; plus cfc T2 on the smoke encoder's own cache |
| d2 | report_tables over all runs | `eval.report_tables --split val / test` | PASS | 0.1 | val: 12 groups, test: 13 groups |
| e | ablations: cfc no timespans, lstm no dt feature, aggregator mean / max | `temporal.train ... cfc_timespans=false / use_dt_feature=false / aggregator=mean / max` (+ `run_tag`) | PASS | 5.1 | 4 ablations trained + predicted; main cfc-T4 run untouched |
| f | alarm (θ, k) sweep on val with the encoder max-tile baseline FA cap | `eval.run_eval --split val / test --tune-on-val --baseline-run <encoder run>` | PASS | 0.8 | 39-point sweep written; chosen θ=0.5, k=1 |
| g | detector: box conversion, figlib_to_yolo on a toy box, train --smoke-test, predict | `detector.figlib_to_yolo` (toy); `detector.train --smoke-test`; `detector.predict` | PASS | 9.5 | 4 YOLO labels (2 with boxes); 1-epoch yolo11n on fake frames; C6 + C5 valid |
| h | explain: Grad-CAM + Grad-CAM++ on 2 frames, stitch, C7 PNGs, pointing | `explain.gradcam.frame_heatmap` + `stitch.write_heatmap`; pointing on a toy box | PASS | 20.6 | 4 C7 PNGs valid; toy pointing correct; random baseline 0.050 |
| i | app: uvicorn + health, fires, timeline, overlays, replay WebSocket | `python -m smokesentry.app.server --data-root <fake> --runs-root <runs>` | PASS | 5.6 | 2 test fires; 18-frame timeline; overlays with heatmap URL; 3 WS messages |
| j | determinism: same seed-0 temporal run twice | `temporal.train temporal=cfc T=4 seed=0` (×2); predict; run_eval | PASS | 2.7 | metrics JSON and p_smoke bit-identical |
| k | real FIgLib: 2 smallest fires via the HPWREN Tar index, then build_index / preprocess / tile_labels | — | SKIPPED | — | `download_figlib.py` does not support the Tar index yet (see "Not tested") |

Also checked: GitHub Actions on the push of 710db97 was green. `test` passed 117 tests on Linux,
and `context-rule` reported "Rule 11 OK" for 8ac7071..710db97.

## Bugs found and fixed

| # | Where | Bug | Fix | Commit |
|---|---|---|---|---|
| 1 | `smokesentry/temporal/train.py` | `run_id` has no field for `cfc_timespans`, `use_dt_feature` or `aggregator`. So an E3/E4 ablation with the same temporal kind, T, seed and day reused the main run's folder and silently overwrote its `best.pt`, preds and metrics. | Optional `run_tag` config key (default `null`, so normal run ids are unchanged), inserted before the seed so `report_tables` still groups seeds. `train` now warns when it reuses a run folder. Test added. | 8e88933 |
| 2 | README quickstart | `$FAKE="$env:SMOKESENTRY_DATA/fake"`: the variable lives in `.env`, not in the shell, so `$FAKE` became `/fake`. | Get the path from the package: `python -c "from smokesentry.paths import fake_root; print(fake_root())"` (PowerShell and bash forms). | 6270921 |
| 3 | README setup | The `.env` example `../smokesentry_data` is relative, so it resolves against whatever folder a command runs from. | Say "absolute path" and explain why. | 6270921 |
| 4 | README quickstart (bash) | `--data-root $FAKE` unquoted breaks on paths with spaces. | Quote `"$FAKE"`. | 6270921 |
| 5 | `pyproject.toml` | `addopts = "-q"` plus the documented `pytest -q` gives `-qq`, which hides the "N passed" line. | Dropped `-q` from `addopts`. | 6270921 |
| 6 | README | No hook setup, no pointer to CONTEXT.md or the smoke test, no PowerShell execution-policy note. | Added. | 6270921 |
| 7 | `scripts/smoke_test.py` (new) | First clean-clone run: step a1 failed on a 101-character line in the new script itself. The table also broke on `\|` inside commands. | Wrapped the line and escaped `\|`. Fixed before the script was committed. | 710db97 |

No contract (section 7) or tiling constant was changed.

## Not tested

- **Step k (real FIgLib download).** `smokesentry/data/download_figlib.py` crawls the per-fire
  folders under `hpwren.ucsd.edu/FIgLib/HPWREN-FIgLib-Data/`. It does not support the Tar index
  (`cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/Tar/index.html`), so the step was skipped. No real
  frames went through `build_index`, `preprocess` or `tile_labels`. The downloader has never been
  run against the real site.
- **Pretrained weights.** ImageNet MobileNetV3, DINOv2 (torch.hub) and COCO `yolo11s.pt` were not
  tested; everything ran with random init so nothing large was downloaded. The DINOv2 Grad-CAM
  reshape path is untested.
- **Detector on D-Fire.** Not tested: `prepare_dfire` on the real D-Fire layout, stage-2
  FIgLib fine-tuning, and `model.val` on the D-Fire test split. The smoke test trains `yolo11n` from
  its YAML on fake frames. Ultralytics still downloads `Arial.ttf` on first use.
- **GPU paths** (CUDA, mixed precision, `GradScaler`) and **macOS/Linux laptops.** Linux is
  covered only by CI, which runs ruff, `make_fake_data` and pytest; it does not run
  `smoke_test.py`.
- **App in a browser.** The page's JavaScript (grid overlay, timeline, replay button) was not
  exercised. The API and WebSocket were tested over HTTP.
- **Real annotations.** `load_figlib_annotations` is a TODO (task D-0). MIL encoder training (the
  decision in CONTEXT.md) is not implemented yet.
- **Metric values.** The numbers produced here come from 1–2 epoch runs on synthetic data. They
  only prove the plumbing and are not results.
