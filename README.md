# SmokeSentry

Early wildfire smoke detection from HPWREN mountaintop cameras (DATA 255, Group 6).

Each frame is split into 45 tiles. A tile encoder (MobileNetV3-Large or DINOv2 ViT-S/14) embeds
the tiles once, and the features are cached. A temporal model per tile (none, LSTM, GRU or a CfC
liquid network) reads the last T frames together with the real time gaps. A cross-tile
transformer then turns them into p(smoke), and an alarm rule decides when to alert. A YOLO11s
detector and Grad-CAM feed the replay app only; they never decide the alarm.

**Read [CONTEXT.md](CONTEXT.md) first.** It is the team's shared memory: current state, who is
doing what, results, decisions and next steps. Every commit updates it (AGENTS.md rule 11).

**The design is the source of truth: [docs/SYSTEM_DESIGN.html](docs/SYSTEM_DESIGN.html).**
Read sections 1–3 and 7, then your own component in section 8. Rules for AI agents are in
[AGENTS.md](AGENTS.md). Data assumptions and open questions are in
[docs/data_notes.md](docs/data_notes.md).

This README contains no results. Every number comes from a `runs/{run_id}/metrics_{split}.json`
file written by `python -m smokesentry.eval.run_eval`.

## Setup (Python 3.11+, Windows or Mac)

`pyproject.toml` requires Python `>=3.11`. Prefer 3.11 when you have it; 3.12 is also fine
(M-7 fresh-clone check used 3.12.2 on macOS). Always create a **new** venv in a clean clone —
do not reuse another checkout's environment.

```bash
git clone https://github.com/NAMAN-CHHEDA/smokesentry.git
cd smokesentry
python -m venv .venv
# Windows: .venv\Scripts\activate          Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
git config core.hooksPath .githooks        # enables the CONTEXT.md commit check (rule 11)
copy .env.example .env                     # Mac/Linux: cp .env.example .env
# edit .env: SMOKESENTRY_DATA=<ABSOLUTE path to a folder outside the repo>
python scripts/make_fake_data.py           # writes <SMOKESENTRY_DATA>/fake
ruff check .                               # must be clean before you write code
pytest -q                                  # must pass before you write code
```

If PowerShell refuses to run `activate` ("running scripts is disabled"), run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call `.venv\Scripts\python.exe`
directly. Use an absolute path in `.env`: a relative one resolves against whatever folder you run
a command from.

To check everything end to end on a fresh, temporary fake data root (about 5–10 minutes on CPU;
it never touches your data folder or `runs/`):

```bash
python scripts/smoke_test.py               # exits non-zero on any failure; see docs/SMOKE_TEST.md
```

**Fake vs real data.** The commands above and the fake-data quickstart use synthetic frames only.
They are not model-quality results. Real FIgLib runs, feature caches, and checkpoints live on the
GPU machine and the shared Drive folder (ask Ayush). Without those artifacts you cannot reproduce
a real C8 number from a fresh clone.

On Colab use [scripts/colab_setup.ipynb](scripts/colab_setup.ipynb). On SJSU HPC start from
[scripts/hpc/train_temporal.sbatch](scripts/hpc/train_temporal.sbatch).

## Fake-data quickstart (CPU, a few minutes)

Every CLI takes `--data-root` (default: `SMOKESENTRY_DATA` from `.env`). Point it at the fake
folder. `SMOKESENTRY_DATA` lives in `.env`, not in your shell, so ask the package for the path:

```bash
python scripts/make_fake_data.py
# PowerShell: $FAKE = python -c "from smokesentry.paths import fake_root; print(fake_root())"
# bash/zsh:   FAKE="$(python -c 'from smokesentry.paths import fake_root; print(fake_root())')"
# (keep the quotes around "$FAKE" in bash: the path may contain spaces)

# temporal head on cached fake features -> runs/temporal-cfc-fake-mnv3l-T4-s0-<date>/
python -m smokesentry.temporal.train --data-root "$FAKE" encoder_id=fake-mnv3l temporal=cfc T=4 --smoke-test
python -m smokesentry.temporal.predict --data-root "$FAKE" --run runs/<run_id> --split val
python -m smokesentry.eval.run_eval    --data-root "$FAKE" --run runs/<run_id> --split val --tune-on-val
python -m smokesentry.temporal.predict --data-root "$FAKE" --run runs/<run_id> --split test
python -m smokesentry.eval.run_eval    --data-root "$FAKE" --run runs/<run_id> --split test --tune-on-val

# ablations need run_tag=..., or they overwrite the main run with the same temporal/T/seed
python -m smokesentry.temporal.train --data-root "$FAKE" encoder_id=fake-mnv3l temporal=cfc T=4 cfc_timespans=false run_tag=nots --smoke-test

# encoder (random init, no download) and detector smoke tests
python -m smokesentry.encoder.train --data-root "$FAKE" --smoke-test pretrained=false
python -m smokesentry.detector.train --config dfire --data-root "$FAKE" --smoke-test

# E1 plan only (M-4): nine encoder×seed jobs; caches are isolated *-e1 (not mnv3l-v2)
python scripts/run_e1.py --smoke-test --dry-run --data-root "$FAKE"
# Latency smoke only (M-5): writes runs/latency_*.json with provenance.production=false
python -m smokesentry.encoder.latency --encoder mnv3l --smoke-test --device cpu --machine local-smoke
# Production latency / GPU: see scripts/run_latency.md (needs real weights; Ayush on CUDA)

# replay app on the fake data and the fake single-frame baseline
python -m smokesentry.app.server --data-root "$FAKE" --runs-root "$FAKE/runs"   # http://127.0.0.1:8000
```

Report tables (mean ± std over seeds): `python -m smokesentry.eval.report_tables --split test`.

Held-out scoring (`test`): pass `--tune-on-val` so the frame threshold and alarm (theta, k)
are re-derived from `preds_val.parquet` only (never from test). Without it, `run_eval` uses the
`configs/eval.yaml` defaults.

A production DINOv2 run reloads through the real hub backbone (fixed in PR #26), so reloading
it needs the hub weights (network) or a cached copy.

## Real-data pipeline (order of work)

| Step | Command | Writes |
|---|---|---|
| Download FIgLib JPEGs | `python -m smokesentry.data.download_figlib` | `raw/figlib/` |
| Frame index | `python -m smokesentry.data.build_index` | C1 `index/frames.parquet` |
| Resize + crop | `python -m smokesentry.data.preprocess` | `processed/frames/` |
| Tile labels | `python -m smokesentry.data.tile_labels` | C3 `index/tile_labels.npz` |
| Encoder | `python -m smokesentry.encoder.train --config mnv3l` | `runs/encoder-*` |
| Feature cache | `python -m smokesentry.encoder.extract_features --run runs/<enc> --encoder-id mnv3l-v1` | C4 + C5 baseline |
| Temporal head | `python -m smokesentry.temporal.train encoder_id=mnv3l-v1 temporal=cfc T=4` | `runs/temporal-*` |
| Predictions | `python -m smokesentry.temporal.predict --run runs/<id> --split val` | C5 |
| Metrics | `python -m smokesentry.eval.run_eval --run runs/<id> --split val --tune-on-val` | C8 |
| D-Fire / detector | `python -m smokesentry.detector.prepare_dfire`, then `detector.train --config dfire` | `runs/det-*` |
| Heatmaps | `python -m smokesentry.explain.gradcam --encoder-run runs/<enc> --split check` | C7 |

Tile labels and FIgLib boxes are blocked on task D-0. See [docs/data_notes.md](docs/data_notes.md).

## Real-fire replay

Restore the processed frames and `index/frames.parquet` under `SMOKESENTRY_DATA`, and
restore the selected run under `runs/<run_id>/`. The viewer needs `preds_test.parquet`
for a test fire and reads alarm defaults from that run's `metrics_val.json`.
Test-split demo fires (picked by eye before any model output, H14): `20190930_FIRE_om-s-mobo-c`
(developing plume), `20180827_Holyflareup_sp-e-mobo-c` (low cloud before ignition),
`20190716_Riverfire_rm-w-mobo-c` (missing frames / 120 s gaps).

```bash
python -m smokesentry.app.server --port 8000
# open http://127.0.0.1:8000, select test, a run, and a fire, then replay
```

The timeline uses the available timestamps, including missing-frame gaps. The tile grid
uses the 45 scores stored in C5. To show boxes, restore `detections_test.parquet` and
select its detector run; heatmaps need `heatmaps/<fire_id>/<offset_s>.png` in an
explanation run. Missing optional overlays are returned as empty boxes or no heatmap.
Switching prediction runs reloads that run's validation alarm settings. Manual alarm
overrides affect the viewer only. Replay reads saved files and does not require a GPU.

## Folder map

```
smokesentry/
  paths.py  contracts.py  utils.py       shared: paths from SMOKESENTRY_DATA, C1-C8 validators
  data/      Ayush   index (C1), preprocess, tiling (C2), tile labels (C3), datasets, download
  encoder/   Manav   MobileNetV3 / DINOv2 tile encoders, training, feature cache (C4)
  temporal/  Naman   windows, TileTemporal + CrossTileAggregator, train, predict (C5), alarm
  detector/  Mansi   D-Fire / FIgLib to YOLO, two-stage YOLO11s training, detections (C6)
  explain/   Mansi   Grad-CAM, stitching (C7), pointing game
  eval/      Ayush   metrics, TTD, false alarms, run_eval (C8), report tables
  app/       Ayush   FastAPI replay server (C9) + static page
configs/     data, eval, encoder/, temporal/, detector/ (hyperparameters live only here)
data/splits/ figlib_split_v1.csv (the only data file in git)
scripts/     make_fake_data.py, smoke_test.py, colab_setup.ipynb, hpc/*.sbatch
tests/       pytest suite; runs on CPU on fake data
docs/        SYSTEM_DESIGN.html, data_notes.md, SMOKE_TEST.md
.githooks/   pre-commit: blocks commits that skip CONTEXT.md (rule 11); also run by CI
CONTEXT.md   shared team memory; read first, update in every commit
```

## Who owns what

| Area | Owner |
|---|---|
| Data, evaluation, app (`data/`, `eval/`, `app/`, fake data) | Ayush Gawai |
| Tile encoder (`encoder/`, `configs/encoder/`) | Manav Patel |
| Temporal model + alarm (`temporal/`, `configs/temporal/`), repo | Naman Chheda |
| Detector + explanations (`detector/`, `explain/`, `configs/detector/`) | Mansi Verma |
| `contracts.py`, `tiling.py`, `paths.py`, `data/splits/`, `docs/` | All four approve |

Credit "http://hpwren.ucsd.edu/" in anything we publish. Cite de Venâncio et al. (2022) for
D-Fire.
