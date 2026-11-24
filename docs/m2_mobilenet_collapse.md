# M-2: MobileNetV3 collapse analysis

Owner: Manav Patel. Branch: `manav/m2-mobilenet-analysis` (base `cccaccd`).
Scope: evidence-based diagnosis only. No model-code changes in this task.

## 1. Run under analysis

| Field | Historical “old” baseline | Available local MobileNet run |
|---|---|---|
| Run id | `encoder-mnv3l-s0-20261026` | `encoder-mnv3l-s0-20261116` |
| Local / Drive folder | **Missing** (Drive search for `encoder-mnv3l-s0-20261026` and `20261026` returned no matches; not under local `$SMOKESENTRY_DATA/runs`) | Present under gitignored `runs/` from Ayush shared Drive sync |
| Role in M-2 | Named old baseline in CONTEXT / FOR THE REPORT | Same encoder family; full C5/C8/train_log inspected |

### Recorded settings for `encoder-mnv3l-s0-20261116` (`config.yaml`)

- `name: mnv3l`, `pretrained: true`, `seed: 0`, `supervision: mil`
- `epochs: 20`, `warmup_epochs: 1`, `batch_frames: 4`, `patience: 6`
- `lr_backbone: 1e-4`, `lr_head: 1e-3`, `weight_decay: 1e-4`
- `pos_weight_tile: 40`, `pos_weight_img: 1.0`, `mil.r: null` (max pool)
- `labels.min_pos_offset_s: 180`, `select_metric: ap`, `amp: true`, `num_workers: 0`
- Train `git_commit: 839838f`, `created_utc: 2026-11-16T10:00:31Z`
- Eval (`metrics_val.json`): `tuned_on: val`, threshold/θ `0.05`, k `1` (val only)

Default recipe in `configs/encoder/mnv3l.yaml` matches except `batch_frames: 8` and `num_workers: 2`.

### Historical `encoder-mnv3l-s0-20261026` (CONTEXT / FOR THE REPORT only)

Copied previously from `metrics_val.json` (not re-opened here): val F1 `0.6569224522939505`, precision `0.5042592977353002`, recall `0.9421583850931677`, threshold `0.05`, TTD `0.09470899470899471`, early stop epoch 6 / best F1 epoch 2. Alarm θ `0.3`, k `1`, pttd `5.712239583333334`. **No ROC-AUC/AP in that FOR THE REPORT paragraph.** Train config / preds / `best.pt` for this run id were not available to re-verify.

## 2. Collapse definition (used here)

A run is treated as **collapsed** when several of the following hold on **val**:

1. Tuned F1 ≈ always-positive F1 (`0.6697867914716589` on this val set).
2. Ranking near chance: ROC-AUC ≈ 0.5 and AP ≈ positive share (~0.50).
3. Scores do not separate pre- vs post-ignition (similar mean `p_smoke`).
4. Threshold sits on the search floor (`0.05`) and/or `f1_at_fixed` at 0.5 is ~0 because almost no scores exceed 0.5.

Thresholding-only problems would show **good** ROC/AP with a bad operating point. That is a different failure mode.

## 3. Data and labels (before interpreting the model)

Sources: `$SMOKESENTRY_DATA/index/frames.parquet` (C1), `$SMOKESENTRY_DATA/index/tile_labels.npz` (C3), `docs/data_notes.md` (`--no-annotations` fallback).

### Frame labels (C1)

| split | fires | frames | positive frames | positive share |
|---|---|---|---|---|
| train | 176 | 13777 | 6946 | 0.5041736227045075 |
| val | 64 | 5116 | 2576 | 0.5035183737294762 |
| test | 57 | 4488 | 2284 | 0.5089126559714795 |

Always-positive F1 on val = `2p/(1+p)` = `0.6697867914716589` (matches C8 `diagnostics.always_positive_f1`).

`has_mask` is false for all indexed frames. `has_box` is true only on the 309 boxed **check** positives (never for train/val/test training labels).

Early-positive filter (`min_pos_offset_s: 180`): train has 537 positive frames with `offset_s < 180` (left out of the training loss) and 6409 with `offset_s >= 180`.

### Tile labels (C3)

Code constants (`smokesentry/data/tile_labels.py`): `SOURCE_NEGATIVE=0`, `SOURCE_MASK=1`, `SOURCE_BOX=2`, `SOURCE_NONE=3`.

Observed on the Drive C3 file:

- Tile label values present: **only `-1` and `0`**. Count of tiles with label `1`: **0**.
- Source values: `0` (negatives) and `3` (`SOURCE_NONE`) for image-positive frames.
- Every train/val/test **positive frame** has **zero positive tiles** and all 45 tiles unknown (`-1`).

This matches the documented no-annotation fallback: negatives `0`, every positive `-1` (`docs/data_notes.md`). Tile BCE therefore never sees a positive tile target. **MIL image-level BCE is the only path that can learn smoke**, and it only sees a bag label.

**Confirmed by evidence:** weak image-level supervision with no usable positive tile labels on train/val/test.

## 4. Prediction / metric findings

### A. Local MobileNet run `encoder-mnv3l-s0-20261116` (val) — **confirmed**

From `runs/encoder-mnv3l-s0-20261116/metrics_val.json` and `preds_val.parquet` (read-only):

| Metric | Value |
|---|---|
| F1 (tuned) | 0.6704684317718942 |
| always_positive_f1 | 0.6697867914716589 |
| ROC-AUC | 0.5567270718198268 |
| AP | 0.5433876448474303 |
| threshold | 0.05 |
| f1_at_fixed (0.5) | 0.0 |
| p_smoke max | 0.49349245429039 (< 0.5) |
| mean p pre / post ignition | 0.35644 / 0.38159 |

`train_log.csv`: best `val_ap` peaks at epoch 13 (`0.543411`) then early-stops; AP stays ~0.49–0.54 for all 19 logged epochs (never strong ranking).

**Confirmed:** this MobileNet MIL run is collapsed by the definition above. It is **not** a threshold-only issue (ranking is near chance; no score ≥ 0.5).

### B. Historical `encoder-mnv3l-s0-20261026` — **strongly supported** (file missing)

FOR THE REPORT F1 `0.6569` ≈ always-positive; recall `0.942`, precision `~0.504`, threshold `0.05`. Pattern matches collapse, but ROC/AP/`preds` were not re-opened because the run directory is missing.

### C. Temporal heads on `mnv3l-v1` — **strongly supported** (`runs/tables_val.csv`)

Rescored diagnostics (val) for the Oct-26 temporal family:

| group | F1 | ROC-AUC | AP | always_positive_f1 |
|---|---|---|---|---|
| temporal-none-mnv3l-v1-T1 | 0.670398 | 0.560284 | 0.557512 | 0.669787 |
| temporal-lstm-mnv3l-v1-T2 | 0.670926 | 0.514994 | 0.532415 | 0.669787 |
| temporal-gru-mnv3l-v1-T2 | 0.670225 | 0.530752 | 0.534670 | 0.669787 |
| temporal-cfc-mnv3l-v1-T2 | 0.669787 | 0.521049 | 0.504440 | 0.669787 |
| temporal-cfc-mnv3l-v1-T4 | 0.669787 | 0.524364 | 0.522598 | 0.669787 |
| encoder-mnv3l (2-run mean) | 0.663695 | 0.535911 | 0.531094 | 0.669787 |

CfC T2/T4 F1 equals always-positive F1 exactly. Ranking stays near chance → temporal heads did not recover signal from weak MobileNet features.

### D. Compatible contrast: DINOv2 frozen encoder — **confirmed** (same tables file)

`encoder-dinov2s-frozen` on the same val protocol: F1 `0.764905`, ROC-AUC `0.83913`, AP `0.876361`. Same data regime, much stronger ranking. Collapse is therefore **not** “FIgLib is impossible”; MobileNet under this MIL recipe failed where DINOv2 features succeeded.

## 5. Root-cause conclusion

| Claim | Confidence |
|---|---|
| MobileNet / `mnv3l-v1` family collapsed on val (F1≈always-positive, near-chance ranking) | **Confirmed** for `encoder-mnv3l-s0-20261116` and `tables_val` mnv3l-v1 rows; **strongly supported** for missing `…-20261026` via FOR THE REPORT |
| Failure is ranking / representation under MIL, not a tunable threshold alone | **Confirmed** (20261116: AP≈0.54, `p_max<0.5`, `f1_at_fixed=0`) |
| C3 provides no positive tile labels; tile loss cannot supervise smoke location on train/val/test | **Confirmed** |
| Weak image-level MIL + ~50% positive frames + early visually empty positives is the intended hard setting | **Confirmed** by data_notes + C1/C3 |
| Old CfC “alarm never fires” was partly an eval θ-grid bug | **Confirmed** historically (Known issues / diagnostics); separate from ranking collapse |
| MobileNet ImageNet backbone is intrinsically incapable | **Unresolved / not claimed** — DINOv2 works; architecture choice + recipe matter |
| Broken checkpoint / wrong split for 20261026 | **Unresolved** (run dir missing) |

**Primary conclusion (strongly supported → confirmed on the available run):** the old MobileNet line looked successful on tuned F1 only because val is ~50% positive; diagnostics show near-chance ranking. The data provide **no positive tile targets**, so training relies on bag-level MIL. Under that recipe, this MobileNet encoder did not learn a useful smoke score; DINOv2 features on the same split do. Future MobileNet claims need AP/ROC (and preferably a linear probe on its cache), not F1 alone.

## 6. Alternatives considered

- **Threshold-only failure:** rejected for 20261116 (poor AP/ROC).
- **Label flip / wrong split:** C1 pos shares match `index/stats.json`; preds fire/frame counts match val (64 / 5116).
- **Test leakage in tuning:** `metrics_val.json` has `tuned_on: val`; test numbers exist but were not used to choose θ here.
- **Eval alarm grid bug:** explains never-firing alarms on some old CfC runs; does **not** explain near-chance ROC/AP.

## 7. What should change in future runs

1. Always report `diagnostics.roc_auc` / `average_precision` / `always_positive_f1` next to F1.
2. Prefer feature backbones that already show val ranking (e.g. DINOv2 frozen cache) for temporal work.
3. Keep `select_metric: ap` (already default); do not revive F1-based early stop for real data.
4. If revisiting MobileNet: run `scripts/run_diagnostics.md` (a)–(b) on its cache; consider N-6 fallbacks only after ranking exists.
5. Restore `encoder-mnv3l-s0-20261026` (config, `train_log.csv`, `preds_val.parquet`, `metrics_val.json`, `best.pt`) to Drive if historical audit must be exact.

## 8. Commands / files inspected (read-only)

```text
# C1 / C3
python -c "import pandas as pd; pd.read_parquet('$SMOKESENTRY_DATA/index/frames.parquet')"
python -c "import numpy as np; np.load('$SMOKESENTRY_DATA/index/tile_labels.npz')"

# Available MobileNet run
python -c "import json; json.load(open('runs/encoder-mnv3l-s0-20261116/metrics_val.json'))"
python -c "import pandas as pd; pd.read_parquet('runs/encoder-mnv3l-s0-20261116/preds_val.parquet')"
# also: config.yaml, train_log.csv, metrics_test.json (not used for threshold choice)

# Aggregated rescored val table (includes mnv3l-v1 + dinov2)
python -c "import pandas as pd; pd.read_csv('runs/tables_val.csv')"

# Drive (authenticated browser): search encoder-mnv3l-s0-20261026 / 20261026 → no matches
```

No training, no overwrite of Ayush metrics, no artifacts copied into Git.

## 9. Limitations

- Full `encoder-mnv3l-s0-20261026` artifact set was not found locally or via Drive search; historical F1/threshold for that id come from CONTEXT / FOR THE REPORT.
- No MobileNet feature cache (`features/mnv3l-*`) was present locally (only `dinov2s-frozen-v1`), so a linear probe on MobileNet features was not run.
- Comparison to DINOv2 uses the shared `tables_val.csv` protocol (val), not a new joint retrain.
