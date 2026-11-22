# Collapse fallbacks (N-6): try each flag on cached features (GPU machine)

Written for: Ayush, on the GPU machine. Reads **val only**. Do not run anything on test.

**When to use this.** Only if the diagnostics say the temporal heads still collapse or do not
rank frames (val ROC-AUC near 0.5 in `scripts/run_diagnostics.md` step e). Everything here
trains a temporal head on an existing feature cache, so each run is minutes, not hours.
All flags default to off, so a normal run is unchanged.

## What the four flags are

| Tag | Flag | What it does | Why it might help |
|---|---|---|---|
| `bal` | `balance_pre_post=true` | Samples frames so each fire contributes pre-ignition and post-ignition frames 50/50. Early positives (before `min_pos_offset_s`) are never drawn. | Stops the head from learning "late in a fire sequence = smoke" from the class mix. |
| `rank` | `rank_weight=1.0` | Adds a pairwise ranking loss on the image logits: every smoke frame must score above every no-smoke frame in the batch. | Scores have to separate the classes, not sit at the base rate. |
| `off300` | `labels.min_pos_offset_s=300` | Leaves positives in the first 300 s (was 180 s) out of the training loss. | The first minutes after "first visible plume" are often visually empty. |
| `topk` | `image_pool=topk topk=3` | Image logit = mean of the 3 highest tile logits, instead of an MLP on the pooled token. | Ties the frame score to the tile scores. |

## Rules for these runs

- **Always set `run_tag=<tag>`.** Run ids carry no flag values, so a flagged run without a tag
  could overwrite another run. The trainer refuses to start without one.
- Use one fixed model so the only difference is the flag: GRU, T = 4, seed 0.
- The reference is the same command with **no flag and no tag**.

## One command for all four (PowerShell, from the repo folder)

```powershell
$enc  = "runs\encoder-mnv3l-s0-20261026"      # single-frame baseline: its val FA rate caps the alarm
$base = "encoder_id=mnv3l-v1", "temporal=gru", "T=4", "seed=0"
$flag = @{
  bal   = @("balance_pre_post=true")
  rank  = @("rank_weight=1.0")
  off300 = @("labels.min_pos_offset_s=300")
  topk  = @("image_pool=topk", "topk=3")
}
# reference, flags off
python -m smokesentry.temporal.train @base
# one run per flag
foreach ($tag in $flag.Keys) { $extra = $flag[$tag]; python -m smokesentry.temporal.train @base "run_tag=$tag" @extra }
# predict + score every GRU T4 run on val
foreach ($r in Get-ChildItem runs -Directory -Filter "temporal-gru-mnv3l-v1-T4*-s0-*") {
  python -m smokesentry.temporal.predict --run $r.FullName --split val
  python -m smokesentry.eval.run_eval --run $r.FullName --split val --tune-on-val --baseline-run $enc --plots
}
python -m smokesentry.eval.report_tables --split val
```

If it is interrupted, run the same block again: finished runs are skipped and an interrupted
one resumes from `last.pt`. To try a single flag, run just its line.

**Outputs:** `runs\temporal-gru-mnv3l-v1-T4[-<tag>]-s0-<date>\` with `best.pt`, `config.yaml`,
`train_log.csv`, `preds_val.parquet`, `metrics_val.json`, `plots_val\`; and `runs\tables_val.md`.

## How to read the result

Compare each tagged run with the reference, using the numbers in `metrics_val.json` (or
`tables_val.md`): `diagnostics.roc_auc`, `diagnostics.average_precision`, and
`diagnostics.always_positive_f1` next to the F1 columns.

- **ROC-AUC clearly above the reference** (more than seed noise; repeat with `seed=1`, `seed=2`
  before claiming it) means the flag helps ranking.
- **ROC-AUC near 0.5 for every flag** means the features, not the head, are the limit. That
  points at the DINOv2 frozen features (the decision rule in the sprint plan, section 10).
- Never pick a flag using the test split.

Copy any number you use into CONTEXT.md with its source file, and update the Change log in the
same commit (rule 11).
