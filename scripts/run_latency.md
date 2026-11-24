# Latency benchmarks (M-5 / design doc MP-7)

Owner: Manav. GPU handoff: Ayush.

Measures **inference only** (eval, no_grad). Excludes weight download, construction,
checkpoint I/O, warm-up, filesystem reads, and JSON write time. Encoder-only and
full-pipeline numbers are separate; do not mix them.

Defaults (from `configs/encoder/latency.yaml`): 50 warm-up, 200 timed iterations,
batch size 1 frame = 45 tiles (`tiling.N_TILES`), seed 0.

Output: `runs/latency_{machine}_{yyyymmdd}.json` (collision-safe; never overwrites
unless `--overwrite`).

## CPU (Manav)

```bash
# MobileNetV3-Large encoder (ImageNet weights; production)
python -m smokesentry.encoder.latency --encoder mnv3l --device cpu --machine manav-cpu

# DINOv2 ViT-S/14 encoder (requires torch.hub facebookresearch/dinov2)
python -m smokesentry.encoder.latency --encoder dinov2s --device cpu --machine manav-cpu

# Full pipeline needs a finished temporal run (config.yaml + best.pt)
python -m smokesentry.encoder.latency --pipeline --device cpu --machine manav-cpu \
  --pipeline-encoder mnv3l \
  --encoder-checkpoint runs/<encoder_run>/best.pt \
  --temporal-run runs/<temporal_run>

# Smoke / CI (offline stub / random weights; provenance.production=false)
python -m smokesentry.encoder.latency --encoder mnv3l --smoke-test --device cpu
python -m smokesentry.encoder.latency --encoder dinov2s --smoke-test --device cpu
python -m smokesentry.encoder.latency --pipeline --smoke-test --device cpu
```

## GPU (Ayush)

Run on the GPU machine with production weights. Use a distinct `--machine` label so
CPU JSON files are not overwritten.

```powershell
git pull origin main   # after M-5 merges; or checkout the M-5 branch for review
.venv\Scripts\activate

python -m smokesentry.encoder.latency --encoder mnv3l --device cuda --machine ayush-gpu
python -m smokesentry.encoder.latency --encoder dinov2s --device cuda --machine ayush-gpu
python -m smokesentry.encoder.latency --pipeline --device cuda --machine ayush-gpu `
  --pipeline-encoder mnv3l `
  --encoder-checkpoint runs/<encoder_run>/best.pt `
  --temporal-run runs/<temporal_run>
```

If DINOv2 hub weights are missing, the command exits with a clear error (no silent
offline stub). Pass `--encoder-checkpoint` pointing at a real `best.pt` instead.

## How to read results

- `kind: encoder` — forward of the tile encoder on 45 tiles (one frame).
- `kind: pipeline` — encode 45 tiles + temporal head (smallest T from the temporal
  config or the loaded run; smoke uses `configs/temporal/none.yaml`, T=1).
- `provenance.production` — `false` for `--smoke-test` or stub weights; do not put
  those numbers in the report tables.
- **Timing fields are model-forward milliseconds only** (schema v2): `mean_ms`,
  `std_ms`, `min_ms`, `max_ms`, `median_ms`, `p95_ms`, plus aliases
  `mean_model_forward_ms` / `median_model_forward_ms` / `p95_model_forward_ms`.
  Warm-up, construction, checkpoint I/O and JSON write are excluded. Schema v1
  files (Ayush workstation) omit median/p95 — treat missing percentiles as
  unavailable, not zero.
- C8 `latency_ms_per_frame` in `metrics_*.json` is still filled separately when the
  team copies values from these JSON files.

## Full-pipeline example (DINOv2 + GRU T8 on Manav CPU)

```bash
python -m smokesentry.encoder.latency --pipeline --device cpu --machine manav-cpu \
  --pipeline-encoder dinov2s \
  --encoder-checkpoint runs/encoder-dinov2s-frozen-s0-20261117/best.pt \
  --temporal-run runs/temporal-gru-dinov2s-frozen-v1-T8-s0-20261123
```
