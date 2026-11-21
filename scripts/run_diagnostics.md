# Diagnostics run for the always-positive collapse (GPU machine)

Written for: Ayush, on the GPU machine. Run the steps in order; each one says what it writes.
Every step reads val only. Do not run anything on test.

**Why we're running this.** On real val (positive share 0.5035), every model scores about
F1 0.670. That is the F1 of calling every frame smoke (0.6697867914716589), and several tuned
thresholds sit on the 0.05 search floor. The steps below answer three questions in order:

1. Do the existing models rank frames at all (ROC-AUC / AP)?
2. Do the features carry signal (linear probe)?
3. Do the training fixes (D–G in PR `nc/diagnostics`) help?

## 0. Setup

Run in PowerShell from the repo folder on the GPU machine:

```powershell
git fetch; git checkout nc/diagnostics; git pull      # or main, once the PR is merged
.venv\Scripts\activate
pip install -r requirements.txt; pip install -e .
pytest -q                                              # expect all passed
```

`SMOKESENTRY_DATA` comes from that machine's `.env`, as before. The commands below use the
existing run ids from 2026-10-26; check them with `dir runs`.

Use the commands here, not `notebooks/02_encoder.ipynb` or `03_temporal.ipynb`. Those notebooks
look for `epochs=10` runs and pass the old settings.

## (a) Rescore every existing val run with the new metrics (no retraining)

**Expected time:** a few seconds per run, under a minute in total.

**What `--rescore` does:**
- It recomputes `metrics_val.json` from the existing `preds_val.parquet` and loads no model.
- The file gains a `diagnostics` block: `roc_auc`, `average_precision`, F1 / precision / recall
  at a fixed 0.5, `always_positive_f1`, mean p_smoke before and after ignition, and the
  min / median / max of p_smoke.
- It also gains `alarm.fires_detected`, `baseline_run` and `fa_cap`.
- With `--plots`, it writes `plots_val/score_hist.png`, `plots_val/p_vs_minutes.png` and
  `p_vs_minutes.csv`.

**Why θ / k may change.** The alarm sweep now includes the tuned frame threshold. That fixes "the
frame recall is 1.0 but the alarm never fires": the old θ grid started at 0.30, above every
score of a low-confidence model. So θ, k and the alarm numbers can differ from the ones in FOR
THE REPORT. Back up the old files first.

```powershell
$enc = "runs\encoder-mnv3l-s0-20261026"
$runs = @("temporal-none-mnv3l-v1-T1-s0-20261026", "temporal-lstm-mnv3l-v1-T2-s0-20261026",
          "temporal-gru-mnv3l-v1-T2-s0-20261026", "temporal-cfc-mnv3l-v1-T2-s0-20261026",
          "temporal-cfc-mnv3l-v1-T4-s0-20261026")
Copy-Item "$enc\metrics_val.json" "$enc\metrics_val.v1.json"
python -m smokesentry.eval.run_eval --run $enc --split val --rescore --plots
foreach ($r in $runs) {
  Copy-Item "runs\$r\metrics_val.json" "runs\$r\metrics_val.v1.json"
  # the temporal runs were tuned with this baseline's FA cap (notebook 03); keep that
  python -m smokesentry.eval.run_eval --run "runs\$r" --split val --rescore --plots --baseline-run $enc
}
python -m smokesentry.eval.report_tables --split val
```

**Outputs:**
- Per run: `runs\<run>\metrics_val.json` (new), `metrics_val.v1.json` (old), `alarm_sweep_val.csv`
  and `plots_val\`.
- Grouped: `runs\tables_val.md`, which now includes `diagnostics.roc_auc`,
  `diagnostics.average_precision` and `diagnostics.always_positive_f1`.

**How to read it:**
- **ROC-AUC near 0.5** means the model does not rank frames. A threshold can't fix that; the
  model (or the features) is the problem.
- **ROC-AUC clearly above 0.5 but F1 ≈ always-positive F1** means the scores rank frames but are
  badly calibrated, so the threshold choice is the issue. Compare `f1_at_fixed` with the tuned
  F1.
- **Similar mean p_smoke before and after ignition** confirms that no signal reaches the output.

## (b) Linear probe on the existing feature cache

**Expected time:** about 2–5 minutes on CPU. Reading the train and val caches dominates; each
logistic regression takes well under a minute.

```powershell
python scripts\linear_probe.py --encoder-id mnv3l-v1
```

**Output:** `runs\probe-mnv3l-v1-<yyyymmdd>\probe_val.json`, which holds val ROC-AUC and AP for
max- and mean-pooled tile features, plus the train scores and the always-positive F1.

**How to read it:**
- **Probe val ROC-AUC near 0.5:** the `mnv3l-v1` features carry no frame-level smoke signal, so
  step (c) matters most.
- **Probe clearly above the temporal models' ROC-AUC from (a):** the signal is in the features,
  and the heads or their training lose it.

## (c) Retrain the encoder with the fixes, then re-extract as `mnv3l-v2`

What changed (fixes D, E and F, now the defaults in `configs/encoder/mnv3l.yaml`):

- **Early positives** (offset < 180 s) are left out of the training loss.
- **Early stopping and `best.pt`** use val average precision instead of tuned F1.
- **Epochs and patience:** up to 20 epochs, patience 6.
- **MIL pooling:** `mil.r` is configurable. The default `null` keeps max pooling, as before.

**Expected time.** At most 20 epochs; early stopping can end it sooner. The old run's average
seconds per epoch tells you the per-epoch cost:

```powershell
python -c "import pandas as pd; s=pd.read_csv(r'runs\encoder-mnv3l-s0-20261026\train_log.csv')['seconds']; print(f'{s.mean():.0f} s/epoch -> up to {20*s.mean()/3600:.1f} h for 20 epochs')"
```

**Train** (same batch, MIL and workers settings as the 2026-10-26 run):

```powershell
python -m smokesentry.encoder.train --config mnv3l supervision=mil batch_frames=4 num_workers=0
```

**Output:** `runs\encoder-mnv3l-s0-<today>\` containing `best.pt`, `last.pt`, `config.yaml` and
`train_log.csv` (now with a `val_ap` column). If it is interrupted, re-running the same command
resumes from `last.pt`.

**Extract the features** under a new encoder id, so `mnv3l-v1` stays intact. Expect about as
long as the 2026-10-26 extraction took. This writes `features\mnv3l-v2\` (C4 + `meta.json`) and
the encoder's single-frame baseline `runs\encoder-mnv3l-s0-<today>\preds_val.parquet`.

```powershell
$enc2 = (Get-ChildItem runs -Directory -Filter "encoder-mnv3l-s0-*" | Sort-Object Name | Select-Object -Last 1).FullName
python -m smokesentry.encoder.extract_features --run $enc2 --encoder-id mnv3l-v2 --baseline-splits val --batch-frames 4
python -m smokesentry.eval.run_eval --run $enc2 --split val --tune-on-val --plots
```

**Check before going on:** `$enc2` must be the new run (today's date), not
`encoder-mnv3l-s0-20261026`.

## (d) Temporal heads, seed 0, on `mnv3l-v2`

What changed (fixes D, E, F and G, now the defaults in `configs/temporal/base.yaml`):

- `pos_weight_img` is 1.0 (it was 5).
- Early positives are left out of the training loss.
- Early stopping uses val AP.
- `temporal_input=both` feeds the features plus their frame-to-frame differences. `auto` would
  pick `both` for T ≥ 2 anyway; it is set explicitly here.

**Expected time:** each head trains on cached features only, so expect minutes per run. The
2026-10-26 `train_log.csv` files show seconds per epoch; there are at most 30 epochs with
patience 5, and CfC is the slowest.

```powershell
python -m smokesentry.temporal.train encoder_id=mnv3l-v2 temporal=none T=1 seed=0
foreach ($k in "lstm", "gru", "cfc") {
  python -m smokesentry.temporal.train encoder_id=mnv3l-v2 temporal=$k T=4 seed=0 temporal_input=both
}
foreach ($r in Get-ChildItem runs -Directory -Filter "temporal-*-mnv3l-v2-*-s0-*") {
  python -m smokesentry.temporal.predict --run $r.FullName --split val
}
```

**Outputs:** `runs\temporal-{none-...-T1, lstm/gru/cfc-...-T4}-mnv3l-v2-...-s0-<today>\`, each
with `best.pt`, `config.yaml`, `train_log.csv` and `preds_val.parquet`.

## (e) Evaluate on val with plots

**Expected time:** seconds per run.

```powershell
foreach ($r in Get-ChildItem runs -Directory -Filter "temporal-*-mnv3l-v2-*-s0-*") {
  python -m smokesentry.eval.run_eval --run $r.FullName --split val --tune-on-val --baseline-run $enc2 --plots
}
python -m smokesentry.eval.report_tables --split val
```

**Outputs:** `metrics_val.json` and `plots_val\` per run, plus `runs\tables_val.md`.

## Where the results go

Add them to CONTEXT.md under **FOR THE REPORT**. Copy every number from a file, and name the file
next to it. Never type a number from memory, and update the Change log in the same commit (rule
11). Suggested layout:

**Rescored val, `mnv3l-v1`** (step a). Source: each `runs/<run>/metrics_val.json`, rescored on
<date>.

| run | ROC-AUC | AP | always-pos F1 | F1 (tuned) | F1 @0.5 | thr | mean p pre / post | alarm θ, k | fires detected |
|---|---|---|---|---|---|---|---|---|---|

**Linear probe** (step b). Source: `runs/probe-mnv3l-v1-<date>/probe_val.json`.

| pooling | val ROC-AUC | val AP | train ROC-AUC |
|---|---|---|---|

**`mnv3l-v2` encoder and temporal heads on val** (steps c–e). Source: each
`runs/<run>/metrics_val.json` and `runs/tables_val.md`. Use the same columns as the rescored
table, plus pTTD and FA per camera-hour.

**Plots.** Put the two plots per run in the report from `runs/<run>/plots_val/` on the GPU
machine. They are not in git.

Also update Current state and Known issues in CONTEXT.md with what the numbers show. Is the
collapse a feature problem (the probe near 0.5), a training problem (the probe fine, the heads
near 0.5), or calibration (ROC-AUC fine, F1 ≈ always-positive)?
