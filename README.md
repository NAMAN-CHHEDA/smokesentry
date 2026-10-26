# SmokeSentry

Early wildfire smoke detection from HPWREN mountaintop cameras (DATA 255, Group 6).

Each frame is split into 45 tiles. A tile encoder (MobileNetV3-Large or DINOv2 ViT-S/14) embeds
the tiles once, and the features are cached. A temporal model per tile (none, LSTM, GRU or a CfC
liquid network) reads the last T frames together with the real time gaps. A cross-tile
transformer then turns them into p(smoke), and an alarm rule decides when to alert. A YOLO11s
detector and Grad-CAM feed the replay app only; they never decide the alarm.

**The design is the source of truth: [docs/SYSTEM_DESIGN.html](docs/SYSTEM_DESIGN.html).**
Read sections 1–3 and 7, then your own component in section 8. Rules for AI agents are in
[AGENTS.md](AGENTS.md). Data assumptions and open questions are in
[docs/data_notes.md](docs/data_notes.md).

This README contains no results. Every number comes from a `runs/{run_id}/metrics_{split}.json`
file written by `python -m smokesentry.eval.run_eval`.

## Setup (Python 3.11, Windows or Mac)

```bash
git clone https://github.com/NAMAN-CHHEDA/smokesentry.git
cd smokesentry
python -m venv .venv
# Windows: .venv\Scripts\activate          Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
copy .env.example .env                     # Mac/Linux: cp .env.example .env
# edit .env: SMOKESENTRY_DATA=<a folder outside the repo, e.g. ../smokesentry_data>
python scripts/make_fake_data.py           # writes $SMOKESENTRY_DATA/fake
pytest -q                                  # must pass before you write code
```

On Colab use [scripts/colab_setup.ipynb](scripts/colab_setup.ipynb). On SJSU HPC start from
[scripts/hpc/train_temporal.sbatch](scripts/hpc/train_temporal.sbatch).

## Fake-data quickstart (CPU, a few minutes)

Every CLI takes `--data-root` (default `$SMOKESENTRY_DATA`). Point it at the fake folder:

```bash
python scripts/make_fake_data.py
# Windows PowerShell: $FAKE="$env:SMOKESENTRY_DATA/fake"     bash: FAKE=$SMOKESENTRY_DATA/fake

# temporal head on cached fake features -> runs/temporal-cfc-fake-mnv3l-T4-s0-<date>/
python -m smokesentry.temporal.train --data-root $FAKE encoder_id=fake-mnv3l temporal=cfc T=4 --smoke-test
python -m smokesentry.temporal.predict --data-root $FAKE --run runs/<run_id> --split test
python -m smokesentry.eval.run_eval    --data-root $FAKE --run runs/<run_id> --split test

# encoder (random init, no download) and detector smoke tests
python -m smokesentry.encoder.train --data-root $FAKE --smoke-test pretrained=false
python -m smokesentry.detector.train --config dfire --data-root $FAKE --smoke-test

# replay app on the fake data and the fake single-frame baseline
python -m smokesentry.app.server --data-root $FAKE --runs-root $FAKE/runs   # http://127.0.0.1:8000
```

Report tables (mean ± std over seeds): `python -m smokesentry.eval.report_tables --split test`.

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
scripts/     make_fake_data.py, colab_setup.ipynb, hpc/*.sbatch
tests/       pytest suite; runs on CPU on fake data
docs/        SYSTEM_DESIGN.html, data_notes.md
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
