# Encoders, collapse analysis and reproducibility

*Section owner: Manav Patel (sprint tasks M-2, M-5 tooling, M-6, M-7, M-8).  
Numbers are copied from the source-of-truth table in `docs/m8_encoder_sources.md`. Every encoder ROC-AUC / AP value below comes from a `runs/*/metrics_*.json` file. This section does **not** claim a finished formal 3×3 E1 sweep.*

## 1 Motivation

SmokeSentry’s early pipeline is a tile encoder: each HPWREN frame is cut into 45 overlapping 224×224 tiles, each tile is mapped to a feature vector, and a small head turns those features into smoke scores. Every temporal model and the alarm rule sit on top of that cache. If the encoder does not separate pre-ignition frames from post-ignition frames, later stages cannot recover ranking quality. The encoder choice is therefore the first place a wildfire-smoke system can fail quietly.

FIgLib gives only **image-level** labels. Public smoke masks are unavailable for train/val/test, so the encoder is trained with multiple-instance learning (MIL): 45 tile logits are pooled into one frame score and matched to the frame label. That design is necessary, but it also means a collapsed encoder can still look “reasonable” on F1 when the split is roughly balanced.

## 2 Encoder design

We compared two production-facing encoders under the same tiling and evaluation protocol:

| Cache id | Run id | Backbone | Seed | Role |
|---|---|---|---|---|
| `mnv3l-v2` | `encoder-mnv3l-s0-20261116` | MobileNetV3-Large | 0 | lightweight baseline (Ayush A-5 retrain) |
| `dinov2s-frozen-v1` | `encoder-dinov2s-frozen-s0-20261117` | DINOv2 ViT-S/14, backbone frozen | 0 | working encoder for the temporal study |

A planned formal E1 matrix would have run three encoders (MobileNet, DINOv2 frozen, DINOv2 fine-tuned last-4 blocks) across seeds 0–2 on isolated `*-e1` caches. That sweep was **cut**. What remains is a **one-seed proxy** comparison of the two approved caches above. It is evidence, not a multi-seed encoder bake-off, and it does **not** include DINOv2 fine-tuning.

Thresholds and alarm settings for both runs were chosen on **validation** (`tuned_on: val` in each metrics file). Test was scored with those held-out settings and was not used to pick operating points.

## 3 Experimental protocol (encoder-only)

For each encoder we report:

- **Ranking:** ROC-AUC and average precision (AP) from `diagnostics` in C8. On a ~50% positive val set, AP near 0.5 means little ranking skill.
- **Thresholded F1:** useful for operating points, but easy to misread when the class prior is strong.
- **Alarm metrics:** θ, k, false alarms per camera-hour, penalized TTD — reported only as labeled C8 fields, never mixed into AP/ROC.

Latency is measured with a separate forward-only harness (`smokesentry.encoder.latency`) and is **not** part of the ranking calculation.

## 4 Results (one-seed proxy)

### Validation (tuned on val)

| Encoder | Run | ROC-AUC | AP | Source |
|---|---|---|---|---|
| MobileNet (`mnv3l-v2`) | `encoder-mnv3l-s0-20261116` | 0.5567270718198268 | 0.5433876448474303 | `metrics_val.json` |
| DINOv2 frozen (`dinov2s-frozen-v1`) | `encoder-dinov2s-frozen-s0-20261117` | 0.8391302819484521 | 0.8763608875545676 | `metrics_val.json` |

### Test (held out; val-tuned threshold)

| Encoder | Run | ROC-AUC | AP | Source |
|---|---|---|---|---|
| MobileNet (`mnv3l-v2`) | `encoder-mnv3l-s0-20261116` | 0.4925699293753436 | 0.5036127250414055 | `metrics_test.json` |
| DINOv2 frozen (`dinov2s-frozen-v1`) | `encoder-dinov2s-frozen-s0-20261117` | 0.7238447211088898 | 0.7623474470110374 | `metrics_test.json` |

Under this protocol, frozen DINOv2 is the clearly stronger **encoder** candidate. MobileNet stays near ranking chance on both splits. Because each side is a single seed, we do **not** report mean±std, significance tests, or seed generalization for the encoder comparison.

## 5 Failure analysis: MobileNet ranking collapse

The MobileNet retrain looks acceptable if one only glances at tuned F1 on val (0.6704684317718942). That number sits next to the always-positive baseline F1 of 0.6697867914716589 on the same val set. At a fixed threshold of 0.5, MobileNet’s F1 is 0.0 because almost no scores cross 0.5. Ranking metrics expose the failure: val AP 0.543 and ROC-AUC 0.557 are near chance on a balanced split.

M-2 inspected the label contracts that feed training (`docs/m2_mobilenet_collapse.md`):

- C3 tile labels on train/val/test contain **zero** positive tiles.
- Image-positive frames are marked with source `SOURCE_NONE` and tile targets of **−1**.
- Tile BCE therefore never sees a positive tile. The only learning path is image-level MIL.

That is **strong evidence** that weak image-level supervision without positive tile targets can produce a ranking collapse that F1 hides. It is not a proof that MIL is the only contributing factor (architecture capacity, optimization, and early-positive filtering can matter too), and we do not claim a single exclusive root cause. It *is* enough to stop treating F1 alone as a working-model bar.

DINOv2 frozen, trained under the same weak-label regime, reaches substantially stronger ranking (val AP 0.876). The contrast supports keeping frozen DINOv2 as the encoder for temporal work, while treating MobileNet as a collapsed baseline under the available evidence.

## 6 DINOv2 reload and feature extraction

Production DINOv2 checkpoints are not compatible with the offline stub used in smoke tests. PR #26 (merge `219559b`) fixed `load_encoder_run` so production configs rebuild the real `facebookresearch/dinov2` hub backbone before loading weights, and fail clearly if hub weights are missing.

Manav validated that fix on the real run `encoder-dinov2s-frozen-s0-20261117` (CPU, with cached hub dependencies):

- The loaded backbone was a real `DinoVisionTransformer`, not `_OfflineDinoBackbone`.
- Feature dimension **D = 384**; patch-token tensor shape included **256** patch tokens (16×16 on a 224 tile with patch size 14).
- One-fire `extract_features` on check fire `20160604_FIRE_rm-n-mobo-c` wrote a C4 file with shape **(81, 45, 384)**, dtype float16, and metadata that passed the feature validators.
- Output used an isolated encoder id so the shared `dinov2s-frozen-v1` cache was not overwritten.

This validation checks **loader correctness**, not GPU throughput and not a new quality claim beyond the existing C8 metrics for that run.

## 7 Reproducibility (M-7)

On a fresh clone with a clean venv (macOS, project README path), installation, fake-data generation, **255** tests, and the full `scripts/smoke_test.py` path all passed. Separately, rescoring Ayush’s MobileNet C5 predictions with `run_eval` reproduced validation F1 **0.6704684317718942** and test F1 **0.6717329757115184** bit-identically. Checkpoints, Drive files and prediction caches stayed outside Git under local `$SMOKESENTRY_DATA`.

## 8 Latency implications (Ayush workstation; not Manav’s laptop)

Encoder quality and wall-clock cost are separate questions. Ayush’s verified latency JSON on the team workstation (`runs/latency/latency_ayush-ws-*.json`, `production=true`) reports approximately:

| Measurement | Device | Mean (ms / frame of 45 tiles) | File |
|---|---|---|---|
| MobileNetV3 encoder | GPU | 9.630582261085511 | `latency_ayush-ws-cuda_20261124.json` |
| DINOv2 encoder | GPU | 50.62651704788208 | `…_cuda_20261124_1.json` |
| Full pipeline | GPU | 51.41511972427368 | `…_cuda_20261124_2.json` |
| Full pipeline | CPU | 880.8458699972834 (~0.88 s) | `…_cpu_20261124_2.json` |

HPWREN cameras deliver about one frame per minute, so even the CPU full-pipeline figure stays inside the camera period. These timings are **Ayush’s** forward-only benchmarks. Manav’s local production CPU latency run (M-5) remains a separate pending task and is not substituted here.

For context only, temporal heads on the DINOv2 cache can improve held-out ranking further. Recomputing from the three seed-0/1/2 GRU T8 test C8 files (`temporal-gru-dinov2s-frozen-v1-T8-s{0,1,2}-20261123/metrics_test.json`) gives test AP **0.795 ± 0.009** and about **2.0** false alarms per camera-hour (2.041 ± 0.607). That is a **temporal** result on top of DINOv2 features, not an alternate encoder bake-off.

## 9 Limitations

- Encoder comparison is **n = 1 seed** and is labeled a proxy because formal E1 was cut.
- DINOv2 fine-tuned (`dinov2s-ft4` / `*-e1`) was **not** evaluated in a formal E1 artifact set.
- Stale `tables_val.csv` MobileNet rows mix v1 and v2 and must not be quoted.
- Latency numbers are workstation forward-pass figures, not end-to-end camera I/O, and not Manav’s laptop.
- The system is **not** claimed production-ready: more seeds, a completed E1 matrix, and edge-device timing would be needed for that language.

## 10 Takeaway

Under the available one-seed proxy evidence, **frozen DINOv2 is the stronger encoder candidate**: MobileNet ranking collapses near chance while DINOv2 clears the team’s ranking bar on validation and remains clearly above chance on held-out test. Weak tile supervision helps explain why F1 alone misled us on MobileNet. The DINOv2 reload path and fresh-clone / C5 rescoring checks make that encoder usable and reproducible for the rest of the pipeline. Further multi-seed or full E1 validation was cut; temporal gains (for example GRU T8) should be read as follow-on work on the DINOv2 cache, not as a substitute for the missing encoder matrix.
