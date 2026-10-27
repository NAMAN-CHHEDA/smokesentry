# Data notes

Owner: Ayush (task AG-0). Companion to `docs/SYSTEM_DESIGN.html` sections 4 and 7.

## D-0 open questions (design doc section 4.8)

The original questions are kept for the record; the answers follow them.

1. **Where are the FIgLib masks and boxes, and in what format?**
   Look in SmokeyNet's code repository
   (gitlab.nrp-nautilus.io/anshumand/pytorch-lightning-smoke-detection) and the HPWREN archive.
   - Fallback 1: Wang et al.'s re-annotated FIgLib training boxes (github.com/WCUSTC/CCPE).
   - Fallback 2: email the SmokeyNet corresponding author.
   - Fallback 3: train the encoder with image labels only, using the max over tile logits.
     `python -m smokesentry.data.tile_labels --no-annotations` already writes a valid C3 for this
     case (negatives 0, every positive -1).
   - Code waiting on this: `smokesentry/data/tile_labels.py::load_figlib_annotations`, and
     `has_mask` / `has_box` in `smokesentry/data/build_index.py`.
2. **Label at offset 0.** Confirm in SmokeyNet's code that frame 0 (first visible plume) is
   positive. The code currently uses `label = 1 if offset_s >= 0`.
3. **Newer fires.** Count FIgLib folders after July 2021. If there are any, list them in the split
   file as `test2` (an extra held-out test set), never for training.
4. **Split file and check set (AG-3).** Fill `data/splits/figlib_split_v1.csv` (it currently has
   only a header) from SmokeyNet's published split (gitlab.nrp-nautilus.io/-/snippets/63). Then
   choose the 10-fire check set from the 144 annotated training fires with seed 255.

### Answers (2026-10-26, from the real-data work on `ag/real-data`, merged in PR #1)

1. **Masks and boxes.**
   - **No masks.** FIgLib smoke masks are not public, so there are no tile labels from masks.
     The encoder is trained with weak supervision (MIL): image labels, with the frame score taken
     from the tiles. Run it with `encoder.train ... supervision=mil`. This is fallback 3, and it
     is logged in CONTEXT.md's Decisions log.
   - **Boxes for 9 fires.** HPWREN publishes bounding boxes ("HPWREN-BB") for 9 fires, all from
     2016, as CSV and as VOC xml.
     - The CSV files are readable and are the boxes we use (`smokesentry/data/boxes.py`).
     - The VOC index is public, but the VOC xml files return HTTP 403.
   - The index URLs are in `configs/data.yaml` (`labels_csv_index`, `labels_voc_index`).
2. **Label at offset 0.** Not confirmed against SmokeyNet's code. We keep
   `label = 1 if offset_s >= 0`.
3. **Newer fires.** Yes. Sequences from 2022 onward are `test2`: 193 sequences, 192 indexed.
   They are never trained or tuned on. Fires from late 2021 are not test2; they go through the
   normal 60/20/20 split.
4. **Split file and check set.**
   - **No SmokeyNet list.** SmokeyNet's published split (gitlab snippet 63) was not reachable,
     so we made our own fire-level split with `python -m smokesentry.data.make_split`. It is
     committed as `data/splits/figlib_split_v1.csv`: 526 sequences (train 177, val 64, test 57,
     check 9, test2 193, omitted 26).
   - **The rule:**
     - `-m` cameras and names without a year → omitted;
     - fires with public HPWREN-BB boxes, with all their cameras → **check** (9 sequences,
       never trained on);
     - 2022 and later → **test2**;
     - every other fire → train / val / test at 60 / 20 / 20, by SHA-256 of the fire key with
       seed 255. All cameras of one fire share a split.
   - **How it departs from the design doc:** the doc's check set had 10 fires, and its split
     came from SmokeyNet's list. Both are deviations to state in the report. Counts and frame
     statistics are in `docs/data_stats.md`.

### HPWREN quirks found while downloading and indexing

- **Unquoted links.** The Tar index and the label indexes use unquoted `href=` links, so the
  original folder crawler listed nothing. `download_figlib.py` now reads the Tar index
  (`source: tar` in `configs/data.yaml`).
- **403s.** Label directories return 403 unless the URL ends in `index.html`, and the VOC xml
  files return 403. The downloader does not retry 4xx errors.
- **One bad tarball.** `20250123_GilmanFire_tdllns-mobo-c.tgz` came back as 150 bytes and does
  not extract. One bad tarball no longer aborts the download.
- **Frames without offsets.** `20200831_FIRE_wc-n-mobo-c` (train) names its frames
  `epoch.jpg`, so its 180 frames are left out of the index.
- **`%%2B` for `+`.** Two 2025 sequences encode `+` as `%%2B`, and the index decodes it.
  `20250801_BernardoFire_bl-n-mobo-c` and `20250804_CoolFire_bi-w-mobo-c` (both test2) store
  some offsets both ways; the plain name is kept.
- **An unreadable JPEG.** At least one extracted JPEG cannot be opened
  (`20231110.112257-Border36Fire-om-w-mobo-c/1699646403_+02226.jpg`); the index skips such
  files.
- **D-Fire's link.** D-Fire's author OneDrive link returns 403, so the images come from the
  Hugging Face mirror `hanvithSai/gavin-dfire-raw`.

## Assumptions

Choices made where the design doc was silent or ambiguous. Change any of them through a PR.

### Paths and the frame index (C1)

- `raw_path` and `proc_path` are relative to the data root and use `/` separators on every OS.
  For fake data the data root is `<data-root>/fake`.
- `runs/` defaults to `<repo>/runs`. Every training CLI also takes `--runs-root`.
  `run_eval`, `predict` and the app take the run folder path itself.
- Fires that are in `raw/figlib/` but missing from the split CSV get split `omitted`, with a
  warning.
- `has_mask` is always `False` for real data (masks are not public). `has_box` is `True` for
  frames with a public HPWREN-BB CSV box (`build_index` reads them through `data/boxes.py`).

### Tiling constants

- `JPEG_QUALITY` (95) and the ImageNet mean and std were added to `smokesentry/data/tiling.py`,
  so every image constant lives in one file.

### Tile labels (C3)

- The C3 validator also checks consistency with C1 when C1 is passed in:
  - same frame order;
  - every negative frame has source 0;
  - no positive frame has source 0.

### Fake data (`scripts/make_fake_data.py`)

- No raw JPEGs are written. `raw_path` points to plausible raw names
  (`{epoch}_{offset:+06d}.jpg`), and `orig_h, orig_w = 1536, 2048`.
- `epoch_s` is noon UTC on the fire's date (from its folder name), plus a 0–5 s per-fire shift
  (the fire's position in the list), plus `offset_s`.
- `tile_logits = 4 * mean(first 16 feature dims) - 3`, so the cached logits carry the same signal
  as the features.
- The fake C5 single-frame baseline is written to
  `<data-root>/fake/runs/encoder-maxtile-fake-mnv3l-T1-s0-20200101/preds_{val,test}.parquet`.
  The date is fixed so the run id is stable.
- `make_fake_data.py` deletes and rewrites `<data-root>/fake` on every run.

### Temporal windows and models (section 8.3)

- **dt of the fire's first frame.** In the doc's code, the first real frame after left-padding
  gets `dt = 0`. The text says "dt = 1.0 for the first element and for padding", so the fire's
  first frame now also gets `dt = 1.0`.
- **dt clip.** The doc's code ignored its `dt_clip` argument. It is now used, set by
  `dt_clip_min` in `configs/temporal/base.yaml` (10 min).
- **CfC timespans.** CfC receives timespans expanded to `[B*45, T, d]` (see "Design doc issues"
  below).
- **Head config.** `configs/temporal/none.yaml` sets `T: 1`. CLI overrides are applied last.
- **Checkpoint selection.** `best.pt` is saved whenever val F1 (at 0.5) strictly improves, so the
  first epoch always saves.

### Evaluation (section 10)

- **pTTD.** A missed fire is charged its own horizon: last positive offset minus first positive
  offset, in minutes.
- **Detection rate @ m min.** The denominator is fires with at least one positive frame.
  "Within m" means alarm TTD ≤ m.
- **Frame threshold.** `best_threshold_on_val` searches 0.05 to 0.95 in steps of 0.01. Ties go to
  the lowest threshold.
- **Operating point.** When choosing (θ, k), ties are broken by lower FA rate, then smaller k,
  then higher θ.
  - If no pair meets the FA cap, the pair with the lowest FA rate is used.
  - Without `--baseline-run`, there is no cap.
- **Defaults when nothing is tuned.** Frame threshold 0.5; alarm θ = 0.5, k = 2
  (`configs/eval.yaml`).
- **Cloud false alarms.** `cloud_fa_rate` is `null` until `data/splits/cloud_tags_v1.csv` exists.
  Expected columns: `fire_id,cloudy`, where `cloudy` is y or n.
- **Latency.** `latency_ms_per_frame` is `{cpu: null, gpu: null}` until task MP-7 measures it.
- **Undefined values.** Undefined C8 values (NaN) are written as `null`, because NaN is not valid
  JSON.
- **Report tables.** Groups are formed by removing `-s{seed}` and a trailing `-{yyyymmdd}` from
  the run id. Std is the sample std (ddof = 1) and is blank for a single run.

### Encoder (section 8.2)

- **Run id.** `encoder-{name}-s{seed}-{yyyymmdd}`.
  `train_log.csv` columns: `epoch, train_loss, val_f1, val_threshold, lr_head, seconds`.
- **Model selection.** The val threshold is re-tuned every epoch. The checkpoint with the best
  tuned val F1 is kept.
- **Mixed precision** is used only on CUDA.
- **Smoke test.** 1 epoch, 2 batches of 1 frame, and 4 val frames.
- **No `TileDataset`.** It was not written: `FrameDataset` keeps each frame's 45 tiles together,
  as the recipe requires.
- **DINOv2 frozen** trains the head on images. The doc's tip (train the head on cached features)
  is left for MP-6.

### Detector and explainability (section 8.4)

- **YOLO data yaml files.** The YAMLs in `configs/detector/*_data.yaml` are templates. The
  resolved copies, which contain a machine-specific absolute path, are written to
  `$SMOKESENTRY_DATA/yolo/{dfire,figlib}/`.
- **D-Fire file lists.** D-Fire is not copied: `yolo/dfire/{train,val,test}.txt` list the raw
  images. Once `val.txt` exists it is reused unchanged.
- **Detector C5.** For each tile, `p_tiles` is the highest confidence of any box overlapping that
  tile.
- **Detector run folders** are named `runs/{run_name}-s{seed}`.
- **Detector `--smoke-test`.** It trains `yolo11n.yaml` from scratch (no weight download) on 20
  fake frames, with one box over tiles 20 and 21. Ultralytics still downloads its `Arial.ttf`
  font on first use.
- **Grad-CAM target for DINOv2** is `backbone.blocks[-1].norm1`, with a reshape to the 16×16
  patch grid.

### App (section 11)

- **Extra endpoints**, beyond those listed in section 11:
  - `/api/grid`: tile geometry from `tiling.py`, so the page never retypes it;
  - `/api/runs`: lists runs for the page's run picker;
  - `/api/heatmaps/{xai_run}/{fire_id}/{offset_s}.png`: serves the `heatmap_url` files.
- **Timeline without a run.** `/timeline` without `run_id` returns `p_smoke: null`.
- **Replay messages.** The `alarm` field in each replay message is the alarm-rule state at that
  frame.

### Environment and CI

- **httpx.** FastAPI's `TestClient` needs `httpx`, which is not in `requirements.txt`. It is
  installed today as a dependency of `ultralytics-platform`, a package that `ultralytics` pulls
  in. If that ever changes, add `httpx` to `requirements.txt`; that needs the team's approval
  under AGENTS.md rule 10.
- **CPU torch in CI.** CI installs CPU torch from the PyTorch CPU index before
  `requirements.txt`.
