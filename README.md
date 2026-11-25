<p align="center">
  <img src="smokesentry/app/static/logo.png" width="96" alt="SmokeSentry logo">
</p>

<h1 align="center">SmokeSentry</h1>

<p align="center"><strong>AI-powered early wildfire smoke detection from remote cameras.</strong></p>

<p align="center">
  <a href="https://youtu.be/-1KdbJYoFGY?si=o7gQJkvoWPv56ru9"><img src="https://img.shields.io/badge/%E2%96%B6%20Watch%20the%20demo-YouTube-c4302b" alt="Watch the demo on YouTube"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776ab" alt="Python 3.11+">
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/tests-313%20passing-2ea44f" alt="Tests: 313 passing (pytest)"></a>
  <img src="https://img.shields.io/badge/lint-ruff-261230" alt="Linted with ruff">
</p>

SmokeSentry watches the frames of fixed mountaintop wildfire cameras and raises an alert when
smoke appears. Every frame is cut into 45 overlapping tiles, a frozen DINOv2 vision encoder
scores each tile, and a temporal model reads the last eight frames before an alarm rule decides
whether to alert. It is trained and evaluated on real archived fires from the HPWREN camera
network (the FIgLib dataset), using only frame-level labels. A course project for DATA 255
(Group 6).

<p align="center">
  <a href="https://youtu.be/-1KdbJYoFGY?si=o7gQJkvoWPv56ru9"><strong>▶ Watch the demo</strong></a>
  &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a>
  &nbsp;·&nbsp;
  <a href="#verified-results">Results</a>
  &nbsp;·&nbsp;
  <a href="#how-it-works">How it works</a>
</p>

---

## Overview

**The problem.** Remote cameras on mountaintops photograph wide stretches of wildland about
once a minute. The first visible sign of a fire is often a faint plume on a distant ridge: a few
pixels that look a lot like haze, low cloud, dust or glare. A person watching many feeds can miss
it, and a naive detector fires on every cloud.

**What SmokeSentry does.** It turns those ordinary camera frames into a smoke score for every
frame, and turns the sequence of scores into an alert:

1. **See the frame in pieces** — 45 overlapping tiles, so a small plume is not lost in a wide view.
2. **Score every tile** — a vision encoder learns which tiles look like smoke, even though the
   training data only says whether the whole frame contains smoke.
3. **Check over time** — a temporal model reads the last eight frames, because real smoke grows
   and persists while many false triggers flicker.
4. **Decide** — an alarm rule raises an alert when the score stays above a threshold.

A replay dashboard shows each step on archived fires: the camera frame, the per-tile scores, the
score timeline and the moment the alarm fires.

## Why SmokeSentry

```text
Camera monitoring  ──▶  Visual AI  ──▶  Temporal verification  ──▶  Alert
 one frame / min        45 tile scores   last 8 frames + gaps        score ≥ θ for k frames
```

A single frame is noisy: cloud banks, haze and lighting changes can push one frame's score over
the threshold. SmokeSentry treats **time as evidence**. On the 57 held-out test fires, reading
eight frames with a GRU instead of one frame at a time cut false-alarm events from **4.86 to
2.04 ± 0.61 per camera-hour** and raised average precision from **0.762 to 0.795 ± 0.009**
(each model at its validation-chosen operating point; [sources below](#verified-results)).

## Product preview

The replay dashboard and the full camera-to-alert flow are shown in the
[demo video](#watch-the-demo). The figures below are the model-explanation images from the final
report (Grad-CAM heatmaps of the frozen DINOv2 encoder, by Mansi Verma), already in this
repository:

<p align="center">
  <img src="docs/report/figures/s9_fig1.jpg" alt="Grad-CAM heatmaps on the main demo fire at +3 and +10 minutes after ignition" width="900">
  <br><sub>Main demo fire (<code>20190930_FIRE_om-s-mobo-c</code>) at +3 and +10 minutes after ignition: the heatmap sits on a faint wisp behind the ridge, then on the plume.</sub>
</p>

<table>
  <tr>
    <td width="50%"><img src="docs/report/figures/s9_fig2.jpg" alt="Grad-CAM on a cloudy fire four minutes before ignition"></td>
    <td width="50%"><img src="docs/report/figures/s9_fig3.jpg" alt="Grad-CAM miss on a check fire with a very small smoke box"></td>
  </tr>
  <tr>
    <td><sub><b>A false alarm, explained.</b> Cloudy fire <code>20180827_Holyflareup_sp-e-mobo-c</code>, 4 minutes <i>before</i> ignition: the encoder scores 0.92 and looks at the cloud bank.</sub></td>
    <td><sub><b>A miss.</b> Check fire <code>20160711_FIRE_ml-n-mobo-c</code>: the public smoke box (green) covers about 0.1 % of the frame; the heatmap peak (white) lands on bright haze.</sub></td>
  </tr>
</table>

<p align="center"><a href="https://youtu.be/-1KdbJYoFGY?si=o7gQJkvoWPv56ru9">▶ Watch the dashboard move from camera input to an alert</a></p>

## How it works

```mermaid
flowchart LR
    A["Camera frame"] --> B["45 tiles"]
    B --> C["DINOv2 encoder<br/>384-d per tile"]
    C --> D["Temporal GRU<br/>last 8 frames"]
    D --> E["Cross-tile<br/>aggregation"]
    E --> F["Smoke alert"]
    C -.->|frame labels only| M["MIL training<br/>max over tiles"]
```

| Stage | What happens |
|---|---|
| **Camera frame** | Frames from HPWREN mountaintop cameras (FIgLib archive), about one a minute, resized and cropped to 1856 × 1040. The split is by fire, never by frame. |
| **45 tiles** | Each frame becomes a 5 × 9 grid of 224 px tiles with stride 204, so neighbouring tiles overlap by 20 px (geometry in [`smokesentry/data/tiling.py`](smokesentry/data/tiling.py)). |
| **Encoder features** | A frozen DINOv2 ViT-S/14 turns each tile into 256 patch tokens and one 384-dimensional feature. Features are computed once and cached, so temporal models train in minutes. |
| **Weak-label MIL** | FIgLib gives one label per frame and no smoke masks. The encoder is trained with multiple-instance learning: the frame score is the **maximum** over its 45 tile scores, so tile-level smoke is learned from frame labels alone. Positives in the first 180 s after ignition are left out of the training loss. |
| **Temporal GRU** | A GRU reads each tile's last 8 features together with the real time gaps between frames; a cross-tile transformer combines the 45 tiles into one smoke probability. LSTM and CfC heads were studied too. |
| **Alert** | An alarm fires when the score is at or above θ for k consecutive frames after ignition. θ and k are chosen on validation only, never on test. |

A YOLO11s detector (trained on D-Fire) and Grad-CAM heatmaps feed the replay dashboard only;
they never decide the alarm. The full design is in
[`docs/SYSTEM_DESIGN.html`](docs/SYSTEM_DESIGN.html).

## Model and engineering findings

- **MobileNetV3-Large collapsed under weak labels.** Its ranking stayed near chance (validation AP
  0.543, ROC-AUC 0.557) while its tuned F1 looked acceptable, because F1 on a ~50 % positive split
  rewards always-positive. The tile labels (C3) contained **zero positive tiles**, so tile-level
  supervision never saw smoke and only the image-level MIL path could learn
  ([analysis](docs/m2_mobilenet_collapse.md)).
- **Frozen DINOv2 produced much stronger features** under the same frame-level labels and
  evaluation protocol: validation AP 0.876, ROC-AUC 0.839. It became the encoder for the temporal
  study and the demo.
- **DINOv2 shapes:** 256 patch tokens (16 × 16) per 224 px tile and a 384-dimensional feature.
- **Real checkpoint reload validated.** The saved DINOv2 checkpoint reloads through the real
  hub backbone (not the offline test stub), and a one-fire extraction produced a C4 feature file of
  shape `(81, 45, 384)` in float16 with valid metadata
  ([encoder report](docs/m8_encoder_report.md)).
- **Time helps, modestly.** An 8-frame window adds about +0.03 test AP over the single-frame
  encoder (95 % interval over fires excludes zero); 4-frame windows and the 1-frame head do not.
  CfC (the liquid network) collapsed to a constant output in 8 of 12 runs and never beat GRU or
  LSTM.

> [!IMPORTANT]
> The MobileNet vs. DINOv2 comparison is a **one-seed proxy** (one run each). It is **not** the
> formal 3 × 3 E1 study (3 encoders × 3 seeds), which was cut for time, and DINOv2 fine-tuning
> was not evaluated. Do not read it as a statistical comparison
> ([proxy analysis](docs/e1_analysis/e1_analysis.md)).

## Verified results

Every number is copied from a `runs/*/metrics_*.json` file, a latency JSON, or the final report;
none is typed from memory. Thresholds and alarm settings are chosen on validation; test is
scored once at those settings.

| Model / measurement | Result | Split | Source |
|---|---|---|---|
| MobileNetV3-Large encoder (`mnv3l-v2`) — one-seed proxy | AP **0.543** · ROC-AUC **0.557** | val | `runs/encoder-mnv3l-s0-20261116/metrics_val.json` |
| Frozen DINOv2 encoder (`dinov2s-frozen-v1`) — one-seed proxy | AP **0.876** · ROC-AUC **0.839** | val | `runs/encoder-dinov2s-frozen-s0-20261117/metrics_val.json` |
| Frozen DINOv2 encoder | AP **0.762** · ROC-AUC **0.724** | test | same run, `metrics_test.json` |
| Temporal GRU, 8 frames (3 seeds) | AP **0.795 ± 0.009** | test | `runs/temporal-gru-dinov2s-frozen-v1-T8-s{0,1,2}-20261123/metrics_test.json` |
| False-alarm events per camera-hour | GRU 8 frames **2.04 ± 0.61** · single-frame encoder **4.86** | test | the same GRU and encoder `metrics_test.json` files |
| Full pipeline latency (model forward pass, 45 tiles) | **51.42 ms** / frame on an RTX 5080 Laptop GPU · **0.88 s** / frame on an Intel Core Ultra 9 275HX CPU | — | `runs/latency/latency_ayush-ws-{cuda,cpu}_20261124_2.json` (Ayush Gawai) |
| Laptop CPU rerun, Apple Silicon, 4 threads | pipeline **1.27 s** · MobileNetV3 **2.19 s** · DINOv2 **1.24 s** per frame | — | [final report](docs/report/latex/main.tex) (Manav Patel) |

**Interpretation.** The MobileNet result was not a threshold problem: its ranking was near chance
because the weak tile labels gave it no positive tile to learn from. That exposed how F1 alone
can hide a collapsed model, and it motivated switching to a stronger pretrained representation.
Frozen DINOv2 cleared the bar under the same weak supervision, and the temporal GRU added a
measurable but modest gain on top. Every model scores lower on test than on validation (57 test
fires), and the laptop CPU rerun reversed the encoder speed order seen on the workstation; the
cause was not found and both machines are reported as measured.

> [!NOTE]
> `runs/` is git-ignored. The metrics, predictions and checkpoints live in the team's shared Drive
> folder, so these source files are not browsable on GitHub.

## Quick start

Python 3.11+ (3.12 also works). Commands are for macOS/Linux; Windows notes are inline.

```bash
git clone https://github.com/NAMAN-CHHEDA/smokesentry.git
cd smokesentry
python -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
git config core.hooksPath .githooks        # enables the CONTEXT.md commit check
cp .env.example .env                       # Windows: copy .env.example .env
```

Edit `.env` and set `SMOKESENTRY_DATA` to an **absolute** path outside the repository
(e.g. `SMOKESENTRY_DATA=/Users/you/smokesentry_data`). Then validate everything on synthetic data:

```bash
python scripts/make_fake_data.py           # writes <SMOKESENTRY_DATA>/fake
ruff check .
pytest -q
python scripts/smoke_test.py               # end-to-end check on a temporary fake root (~5–10 min, CPU)
```

Open the replay dashboard on the fake data:

```bash
FAKE="$(python -c 'from smokesentry.paths import fake_root; print(fake_root())')"
python -m smokesentry.app.server --data-root "$FAKE" --runs-root "$FAKE/runs"   # http://127.0.0.1:8000
```

> [!WARNING]
> Fake data checks that the code runs end to end. It produces **no** model-quality results.
> Real numbers need the FIgLib frames, the feature caches and the trained runs from the team
> Drive (see [Reproducibility and limitations](#reproducibility-and-limitations)).

## Project workflows

| Workflow | Start here |
|---|---|
| **Fake-data smoke test** | `python scripts/smoke_test.py` · results and what it does not cover: [`docs/SMOKE_TEST.md`](docs/SMOKE_TEST.md) |
| **Encoder training** | `python -m smokesentry.encoder.train --config mnv3l` (or `dinov2s_frozen`, `dinov2s_ft`) · configs in [`configs/encoder/`](configs/encoder/) |
| **DINOv2 feature extraction** | `python -m smokesentry.encoder.extract_features --run runs/<encoder_run> --encoder-id <cache_id>` · a production DINOv2 run reloads through the hub backbone (network or cached weights) |
| **Temporal training and evaluation** | `python -m smokesentry.temporal.train encoder_id=<cache_id> temporal=gru T=8` → `python -m smokesentry.temporal.predict --run runs/<run_id> --split val` → `python -m smokesentry.eval.run_eval --run runs/<run_id> --split val --tune-on-val` · sweeps: `python scripts/run_e2.py --dry-run` |
| **Alarm operating points and ablations** | `python -m smokesentry.eval.operating_points --runs runs/<id> …` · `python -m smokesentry.eval.ablations --runs-root runs` |
| **E1 encoder analysis** | `python scripts/analyze_e1.py --mode proxy --runs-root runs --out-dir docs/e1_analysis` → [`docs/e1_analysis/e1_analysis.md`](docs/e1_analysis/e1_analysis.md) · planned 3×3 runner: `python scripts/run_e1.py --dry-run` |
| **Latency benchmarking** | `python -m smokesentry.encoder.latency --encoder dinov2s --device cpu --machine <label>` · all commands: [`scripts/run_latency.md`](scripts/run_latency.md) |
| **Reproducibility / fresh clone** | clean-clone procedure: [`docs/SMOKE_TEST.md`](docs/SMOKE_TEST.md) · real-artifact rescore and reload checks: [`docs/m8_encoder_report.md`](docs/m8_encoder_report.md) |
| **Demo / replay dashboard** | `python -m smokesentry.app.server --data-root <data_root> --runs-root <runs_root> --port 8000`, then open http://127.0.0.1:8000 |
| **Backup compute (Colab)** | [`docs/compute.md`](docs/compute.md) |

<details>
<summary><b>Real-data pipeline, in order</b></summary>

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
| D-Fire / detector | `python -m smokesentry.detector.prepare_dfire`, then `python -m smokesentry.detector.train --config dfire` | `runs/det-*` |
| Heatmaps | `python -m smokesentry.explain.gradcam --encoder-run runs/<enc> --split check` | C7 |

Held-out scoring: pass `--tune-on-val` so the frame threshold and alarm (θ, k) are re-derived
from `preds_val.parquet` only. Ablation runs need `run_tag=...`, otherwise they overwrite the
main run with the same temporal kind, window and seed.
</details>

<details>
<summary><b>Real-fire replay</b></summary>

Restore the processed frames and `index/frames.parquet` under `SMOKESENTRY_DATA`, and the selected
run under `runs/<run_id>/`. The viewer needs `preds_test.parquet` for a test fire and reads the
alarm defaults from that run's `metrics_val.json`. Test-split demo fires, picked by eye before
looking at any model output: `20190930_FIRE_om-s-mobo-c` (developing plume),
`20180827_Holyflareup_sp-e-mobo-c` (low cloud before ignition) and
`20190716_Riverfire_rm-w-mobo-c` (missing frames, 120 s gaps). Replay reads saved files and does
not need a GPU; optional detector boxes and heatmaps appear when their run folders are present.
</details>

## Repository structure

```text
smokesentry/
├── data/        index (C1), preprocessing, tiling (C2), tile labels (C3), FIgLib download
├── encoder/     MobileNetV3 / DINOv2 tile encoders, MIL training, feature cache (C4), latency, E1 analysis
├── temporal/    causal windows, GRU / LSTM / CfC heads, cross-tile aggregator, alarm rule, predictions (C5)
├── detector/    D-Fire → YOLO11s training and detections (C6)
├── explain/     Grad-CAM, heatmap stitching (C7), pointing game
├── eval/        metrics, time to detection, false alarms, run_eval (C8), tables, operating points, ablations
├── app/         FastAPI replay server (C9) and the dashboard page
├── contracts.py, paths.py, utils.py   file validators, paths from SMOKESENTRY_DATA, seeding
configs/         all hyperparameters (data, encoder/, temporal/, detector/, eval, sweeps)
data/splits/     figlib_split_v1.csv, cloud_tags_v1.csv (the only data files in git)
scripts/         fake data, smoke test, sweep launchers (E1, E2–E4), latency and diagnostics runbooks
tests/           pytest suite; runs on CPU on fake data
docs/            system design, data notes, smoke test, encoder reports, references, final report
CONTEXT.md       the team's shared status file; read it first
```

## Reproducibility and limitations

- **What has been reproduced.** The DINOv2 encoder's validation and test metrics were recomputed
  from the saved predictions and matched the stored values exactly; the MobileNetV3 metrics were
  rescored from its predictions bit-for-bit; a fresh clone passed install, fake data, ruff, the
  test suite and the full smoke test.
- **Shared team artifacts.** Encoder training, DINOv2 feature extraction, the DINOv2 temporal runs
  and the GPU/CPU latency runs were done on the team's GPU workstation; the 30 temporal runs on
  MobileNetV3 features ran on cloud GPUs. Metrics, predictions, feature caches and checkpoints are
  in the team Drive, not in git. The laptop latency rerun was run locally on an Apple Silicon laptop.
- **What needs more than a clone.** Real metrics need the FIgLib frames and the trained runs;
  DINOv2 reload needs the hub weights (network or a cached copy); training at practical speed
  needs a CUDA GPU. The fake-data workflow needs none of these.
- **Evidence limits.** The encoder comparison is one seed each (a proxy, not the formal 3 × 3 E1);
  temporal results rest on 3 seeds and 57 test fires; every model drops from validation to test;
  cloudy lead-ins raise false-positive rates; the cloud tags were made with model assistance.
- **No deployment claim.** SmokeSentry has been evaluated only by replaying archived fires. It is
  a research prototype, not a validated operational system, and it does not replace people
  watching the cameras.
- **Not in the repository.** Datasets, feature caches, checkpoints, run folders, large Drive
  artifacts and the demo video are not committed.

## Watch the Demo

See SmokeSentry move from camera input to an AI-verified smoke alert on a real archived fire.

<p align="center">
  <a href="https://youtu.be/-1KdbJYoFGY?si=o7gQJkvoWPv56ru9">
    <img src="https://img.youtube.com/vi/-1KdbJYoFGY/maxresdefault.jpg" width="720" alt="SmokeSentry demo video on YouTube">
  </a>
  <br><a href="https://youtu.be/-1KdbJYoFGY?si=o7gQJkvoWPv56ru9">https://youtu.be/-1KdbJYoFGY</a>
</p>

## Team

DATA 255 · Group 6

| Member | Area |
|---|---|
| **Ayush Gawai** | Data pipeline, evaluation harness, replay app, real-data training runs, test scoring, latency benchmarks |
| **Manav Patel** | Tile encoders and DINOv2 support, feature cache and reload, E1 runner and proxy analysis, latency harness, encoder collapse analysis, reproducibility checks |
| **Naman Chheda** | Temporal models and alarm rule, sweep launchers, operating points and ablations, repository setup, final report |
| **Mansi Verma** | Detector, Grad-CAM explanations and pointing game, cloud tagging, Colab backup compute, references |

Contributors working in this repository should read [`CONTEXT.md`](CONTEXT.md) and
[`AGENTS.md`](AGENTS.md) first: every commit updates `CONTEXT.md`, and results are only ever
copied from `metrics_*.json` files.

## License and citation

No license file has been added to this repository yet. Licensing should be confirmed by the
maintainers before the code is reused.

Credit HPWREN (http://hpwren.ucsd.edu/) in anything you publish with this data. Key sources (full
list in [`docs/references.md`](docs/references.md)):

- Dewangan, A., et al. (2022). FIgLib & SmokeyNet: Dataset and deep learning model for real-time
  wildland fire smoke detection. *Remote Sensing, 14*(4), 1007.
- Oquab, M., et al. (2024). DINOv2: Learning robust visual features without supervision.
  *Transactions on Machine Learning Research*.
- Howard, A., et al. (2019). Searching for MobileNetV3. *ICCV*.
- de Venâncio, P. V. A. B., et al. (2022). An automatic fire detection system based on deep
  convolutional neural networks for low-power, resource-constrained devices. *Neural Computing and
  Applications, 34*(18) — the D-Fire dataset.
