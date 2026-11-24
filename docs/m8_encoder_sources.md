# M-8 source-of-truth table (Manav)

Every number allowed in Manav’s report section or encoder slides.
Do **not** invent values. If a cell is empty, omit the claim.

| Claim | Exact value | Source | Encoder / run | Split | Tuning | Provenance |
|---|---|---|---|---|---|---|
| MobileNet val ROC-AUC | 0.5567270718198268 | `runs/encoder-mnv3l-s0-20261116/metrics_val.json` | `mnv3l-v2` / `encoder-mnv3l-s0-20261116` | val | tuned_on=val | Manav-verified (M-7 bit-match + re-read) |
| MobileNet val AP | 0.5433876448474303 | same | same | val | tuned_on=val | Manav-verified |
| MobileNet test ROC-AUC | 0.4925699293753436 | `runs/encoder-mnv3l-s0-20261116/metrics_test.json` | same | test | OP from val | Manav-verified |
| MobileNet test AP | 0.5036127250414055 | same | same | test | OP from val | Manav-verified |
| MobileNet val F1 | 0.6704684317718942 | `metrics_val.json` | same | val | thr=0.05 | Manav-verified (M-7) |
| MobileNet test F1 | 0.6717329757115184 | `metrics_test.json` | same | test | same OP | Manav-verified (M-7) |
| Always-positive F1 (val) | 0.6697867914716589 | MobileNet `metrics_val.json` → `diagnostics.always_positive_f1` | — | val | — | Manav-verified |
| MobileNet F1@0.5 (val) | 0.0 | same → `diagnostics.f1_at_fixed` | same | val | fixed 0.5 | Manav-verified |
| DINOv2 frozen val ROC-AUC | 0.8391302819484521 | `runs/encoder-dinov2s-frozen-s0-20261117/metrics_val.json` | `dinov2s-frozen-v1` / `encoder-dinov2s-frozen-s0-20261117` | val | tuned_on=val | Manav-verified (re-read); Ayush-trained |
| DINOv2 frozen val AP | 0.8763608875545676 | same | same | val | tuned_on=val | Manav-verified |
| DINOv2 frozen test ROC-AUC | 0.7238447211088898 | `runs/encoder-dinov2s-frozen-s0-20261117/metrics_test.json` | same | test | OP from val | Manav-verified |
| DINOv2 frozen test AP | 0.7623474470110374 | same | same | test | OP from val | Manav-verified |
| Comparison label | one-seed proxy (not formal 3×3 E1) | CONTEXT Next steps 12; M-6 PR #30 (open) | seed 0 only | — | — | Team decision |
| C3 positive tiles | 0 | `docs/m2_mobilenet_collapse.md` (C3 inspection) | train/val/test | — | — | Manav M-2 |
| C3 positive representation | SOURCE_NONE=3; tile labels −1 | same | — | — | — | Manav M-2 |
| Val positive share ≈ 0.50 | 0.5035183737294762 | M-2 / C1 | — | val | — | Manav M-2 |
| DINOv2 reload PR | merged `219559b` | GitHub PR #26 | — | — | — | Merged |
| Real hub backbone on reload | `DinoVisionTransformer` (not offline stub) | Manav validation on `encoder-dinov2s-frozen-s0-20261117` | same run | — | CPU + hub cache | Manav-verified |
| Feature dim / patch tokens | D=384; 256 patch tokens (16×16) | same validation | same | — | — | Manav-verified |
| One-fire extract shape | (81, 45, 384) float16; C4 valid | fire `20160604_FIRE_rm-n-mobo-c` | encoder-id `dinov2s-frozen-manav-pr26-validate` | check | isolated cache | Manav-verified |
| M-7 fresh clone | install + fake data + **255** tests + full smoke_test PASS | PR #24 / CONTEXT | — | — | — | Manav-verified |
| GPU MobileNet encoder latency | 9.630582261085511 ms | `runs/latency/latency_ayush-ws-cuda_20261124.json` | mnv3l_encoder | — | production=true | Ayush workstation (not Manav laptop) |
| GPU DINOv2 encoder latency | 50.62651704788208 ms | `…_cuda_20261124_1.json` | dinov2s_encoder | — | production=true | Ayush |
| GPU full pipeline latency | 51.41511972427368 ms | `…_cuda_20261124_2.json` | full_pipeline | — | production=true | Ayush; team tables label GRU T8 |
| CPU full pipeline latency | 880.8458699972834 ms (~0.88 s) | `…_cpu_20261124_2.json` | full_pipeline | — | production=true | Ayush |
| GRU T8 test AP (3 seeds) | 0.795 ± 0.009 | mean/stdev of `temporal-gru-dinov2s-frozen-v1-T8-s{0,1,2}-20261123/metrics_test.json` | temporal on `dinov2s-frozen-v1` | test | tuned_on=val | Manav recompute from C8; matches CONTEXT table |
| GRU T8 test FA/cam-h (3 seeds) | 2.041 ± 0.607 | same | same | test | tuned_on=val | Manav recompute |

**Explicitly excluded:** `tables_val.csv` MobileNet rows (v1/v2 mix); smoke-test metrics; formal E1 `*-e1` / `dinov2s-ft4`; Manav laptop M-5 production CPU latency (still pending); any mean/std over the encoder proxy (n=1).
