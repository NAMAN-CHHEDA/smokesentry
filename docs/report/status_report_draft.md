# SmokeSentry: Project Status Report (draft, Nov 24)

DATA 255 Deep Learning, Group 6: Ayush Gawai, Manav Patel, Naman Chheda, Mansi Verma

> **Draft status.** Assembled by Naman from the team's merged files. Every number is copied from a
> `runs/*/metrics_*.json` file, a table generated from those files, or a section a teammate wrote and
> Naman checked against them; the source is named in each table. Items marked **[TODO owner]** are
> not in the repository yet. This draft follows the structure of the Oct 28 report (sections 1 to 6).
> Generative-AI assistance (Claude Code) was used for drafting, tagging and code; disclosure text is in
> section 7.

## 1. Project summary

SmokeSentry detects wildfire smoke in HPWREN camera images within minutes of ignition. Each frame is
cut into 45 tiles; a tile encoder scores them, a temporal model checks whether a plume persists across
recent frames, a cross-tile transformer combines the tiles, and an alarm rule decides when to alert a
person. Our core research question was whether a liquid neural network (closed-form continuous-time,
CfC) confirms smoke over time better than an LSTM or GRU, especially when frames arrive at irregular
intervals.

**What we found, in four sentences.**

1. A frozen DINOv2 ViT-S/14 encoder works (validation AP 0.876); our MobileNetV3 encoder collapsed to
   near-chance ranking (validation AP 0.543).
2. A window of 8 frames in front of the DINOv2 features adds about +0.03 test average precision over the
   single-frame encoder, and the alarm fires about 3 minutes earlier at a comparable false-alarm budget;
   the gain is modest and rests on 3 seeds and 57 test fires.
3. CfC did not beat GRU or LSTM: it collapsed to a constant output in 8 of 12 runs, and its healthy
   runs were not better.
4. Clouds are a real false-alarm source: DINOv2-based models fire about 1.3 to 1.8 times as often on
   the lead-in frames of cloudy fires as on clear ones on test (provisional, see 3.8).

## 2. Progress toward the goal

### 2.1 Codebase and process

The `smokesentry` package is on GitHub with continuous integration. On `main` there are 313 tests that run on
CPU, and `ruff` is clean. 30 pull requests have been merged; every code pull request from a teammate was reviewed before merging.
Shared interface contracts (file formats, shapes, validators) are enforced in code, and a shared
`CONTEXT.md` records what is done, open and next for every person and for the agents they use.

| Component | Status | Owner |
|---|---|---|
| Contracts, tiling, validators, synthetic data | Done, tested | Ayush |
| Data: index, preprocessing, tile labelling, downloader | Done; run on real data | Ayush |
| Tile encoders (MobileNetV3, DINOv2), training, feature extraction, DINOv2 reload | Done; real runs | Manav |
| Temporal models (none, LSTM, GRU, CfC), cross-tile transformer, alarm rule | Done; 42 real runs on DINOv2 features (3 seeds each) | Naman |
| Sweep launchers (E1, E2 to E4), operating-point and ablation tools | Done, tested | Manav, Naman |
| Detector (YOLO11s), Grad-CAM and Grad-CAM++ | Done; real runs | Mansi |
| Evaluation harness, replay web app | Done, tested; demo on real files | Ayush |
| Latency harness | Done; GPU and CPU numbers on one workstation | Manav, Ayush |
| Cloud tags (121 fires) | Done (Claude-assisted); second-tagger check done on 20 fires (kappa 0.667) | Mansi, Naman |
| Reproducibility (fresh clone, real artifact rescore) | Done | Manav |

### 2.2 Data

We use the HPWREN Fire Ignition images Library (FIgLib). Splits are by fire (fixed seed 255, 60/20/20), the 9
publicly boxed fires are a check set, and sequences from 2022 onward are a later test set.

| split | fires | frames | positive frames | positive share | fires with missing frames |
|---|---|---|---|---|---|
| train | 176 | 13,777 | 6,946 | 0.504 | 47 |
| val | 64 | 5,116 | 2,576 | 0.504 | 10 |
| test | 57 | 4,488 | 2,284 | 0.509 | 15 |
| check | 9 | 609 | 309 | 0.507 | 3 |
| test2 | 192 | 15,440 | 7,846 | 0.508 | 15 |
| omitted | 26 | 2,017 | 1,040 | 0.516 | 8 |
| **total** | **524** | **41,447** | | **0.507** | **98** |

Source: `index/stats.json` (Ayush, Nov 16). Every split is about 50% positive, so a model that always
predicts smoke scores F1 0.670 on validation. F1 alone cannot separate a useful model from a collapsed one, so every
metrics file also carries ROC-AUC, average precision (AP) and the always-positive F1.

### 2.3 Method, as built

- **Weak supervision.** FIgLib's smoke masks are not public. The encoder is trained with multiple-instance
  learning: the frame score is pooled from the 45 tile logits and trained against the frame label. Positives in the
  first 180 s after the first visible plume are left out of the loss but still evaluated.
- **Temporal models** receive the real time gap between frames; missing frames are never interpolated. CfC also uses
  it as integration time (Hasani et al., 2022).
- **Selection on validation only.** Thresholds, alarm points (theta, k), early stopping and the choice of configuration all
  use validation. Test was scored once per finished model, at the settings fixed on validation.
- **Alarm rule.** An alarm fires when the smoke probability is at least theta for k consecutive available frames. Time to detection
  (TTD) is measured from the first positive frame; penalized TTD (pTTD) charges a missed fire its whole observed
  post-ignition horizon.

## 3. Findings and results

All results are on the 64 validation fires or, where stated, the 57 held-out test fires, at settings chosen on validation.
"Healthy" means a run whose validation ROC-AUC is at least 0.70; the rest output a constant score (AUC 0.51 to 0.60) and are
reported separately, because a constant score scores well on alarm metrics for the wrong reason (see 3.5).

### 3.1 Encoders (Manav, M-6 and M-8)

One-seed proxy comparison; the planned three-encoder, three-seed matrix was cut for time, and DINOv2 fine-tuning was not evaluated.

| Encoder | Run | Val ROC-AUC | Val AP | Test ROC-AUC | Test AP |
|---|---|---|---|---|---|
| MobileNetV3-Large | `encoder-mnv3l-s0-20261116` | 0.557 | 0.543 | 0.493 | 0.504 |
| DINOv2 ViT-S/14, frozen | `encoder-dinov2s-frozen-s0-20261117` | 0.839 | 0.876 | 0.724 | 0.762 |

MobileNet's tuned F1 (0.670) equals the always-positive F1 (0.670) and its F1 at a fixed 0.5 is 0.0: F1 hid the failure. In the
labels, every positive frame has all 45 tile labels unknown (no positive tile), so tile loss never sees a positive and
only the frame-level loss can learn smoke (docs/m2_mobilenet_collapse.md). This is strong evidence, not proof, that weak
supervision caused the collapse. DINOv2 trained under the same regime passes the working bar we set before the experiments
(validation ROC-AUC at least 0.75 and AP at least 0.65).

### 3.2 Temporal models on the DINOv2 cache (Naman, N-7)

Mean ± std over healthy seeds; test at the operating points fixed on validation (A-9). "Runs" is the number of seeds.

| Model | Runs (healthy) | Val AP | Test AP | Test ROC-AUC | Test F1 | Test pTTD (min) | Test FA / camera-hour |
|---|---|---|---|---|---|---|---|
| Single frame (encoder) | 1 (1) | 0.876 | 0.762 | 0.724 | 0.670 | 4.56 | 4.86 |
| T=1 head ("none") | 3 (2) | 0.877 ± 0.007 | 0.769 ± 0.003 | 0.715 | 0.636 ± 0.007 | 6.44 ± 1.04 | 3.64 ± 0.51 |
| GRU T8, max aggregator | 3 (3) | 0.902 ± 0.005 | 0.794 ± 0.019 | 0.759 ± 0.011 | 0.691 ± 0.007 | 3.52 ± 2.32 | 2.90 ± 0.12 |
| GRU T8 | 3 (3) | 0.897 ± 0.003 | 0.795 ± 0.009 | 0.759 ± 0.011 | 0.697 ± 0.013 | 5.78 ± 1.33 | 2.04 ± 0.61 |
| LSTM T8 | 3 (3) | 0.895 ± 0.002 | 0.795 ± 0.004 | 0.764 ± 0.004 | 0.674 ± 0.005 | 7.82 ± 0.46 | 2.03 ± 0.11 |
| LSTM T4 | 3 (3) | 0.884 ± 0.004 | 0.790 ± 0.006 | 0.740 ± 0.010 | 0.671 ± 0.008 | 4.91 ± 2.13 | 2.93 ± 0.56 |
| GRU T4 | 3 (3) | 0.889 ± 0.001 | 0.782 ± 0.007 | 0.733 ± 0.006 | 0.664 ± 0.013 | 6.85 ± 1.29 | 2.57 ± 0.64 |
| GRU T2 | 3 (3) | 0.876 ± 0.007 | 0.770 ± 0.012 | 0.721 ± 0.007 | 0.661 ± 0.006 | 6.17 ± 0.12 | 3.63 ± 0.34 |
| LSTM T2 | 3 (3) | 0.879 ± 0.008 | 0.773 ± 0.008 | 0.721 ± 0.008 | 0.656 ± 0.007 | 6.35 ± 0.26 | 3.52 ± 0.86 |
| CfC T2 | 3 (2) | 0.881 ± 0.000 | 0.768 ± 0.011 | 0.716 ± 0.007 | 0.635 ± 0.011 | 5.74 ± 0.65 | 2.65 ± 0.25 |
| CfC T8 | 3 (1) | 0.889 | 0.758 | 0.739 | 0.674 | 5.95 | 1.61 |

The single-frame row uses its own validation-tuned alarm point without a false-alarm cap (it is the baseline that sets the cap), so its pTTD and FA differ from the capped row in 3.4.
Source: `n7_main_table.md` (generated by `python -m smokesentry.eval.ablations` from the Drive runs folder, 2026-11-24).

**Does a window help?** Compared with the single-frame run, the AP gain at T=8 is +0.033 for GRU T8 and LSTM T8 and +0.032
for GRU T8 with the max aggregator; the 95% interval from resampling the 57 test fires excludes zero (+0.004 to +0.060). It does not
for T=4 (+0.027 and +0.020) or for the T=1 head (+0.006), so the gain comes from the window, not from retraining the head. The interval covers
fire sampling only, not the 3 seeds. On validation the same pattern holds (+0.019 to +0.026 for T=8).

**Core question: CfC against LSTM and GRU.** CfC collapsed to a constant score in 8 of its 12 DINOv2 runs, against none of the 18 GRU and LSTM
runs in the main grid. Its healthy runs were not better (CfC T2 test AP 0.768 against 0.770 for GRU T2 and 0.773 for LSTM T2; the one healthy CfC T8 run
0.758 against 0.795). We cannot say CfC is worse once trained, only that on this data and with our recipe it is
unstable and shows no advantage.

### 3.3 Ablations (Naman, N-4)

Seed-matched pairs (variant minus reference); "collapsed" counts the 3 seeds.

| Pair | Reference collapsed | Variant collapsed | Both healthy | Val AP difference (both healthy) | Test AP difference (both healthy) |
|---|---|---|---|---|---|
| CfC without timespans | 2 | 2 | 0 | n/a | n/a |
| LSTM without the dt (gap) feature | 0 | 2 | 1 | +0.007 | -0.015 |
| Mean aggregator over tiles (reference GRU T8) | 0 | 2 | 1 | -0.088 | -0.130 |
| Max aggregator over tiles (reference GRU T8) | 0 | 0 | 3 | +0.005 | -0.001 |

The CfC ablation is inconclusive because both sides collapse. Removing the time-gap feature from the LSTM collapsed 2 of 3 seeds against none with
it, so on this evidence the gap feature helps training stability rather than accuracy. The max aggregator matches the transformer and is simpler; the mean
aggregator is unstable (2 of 3 collapse). With 3 seeds none of this is significant.

### 3.4 Alarm operating points (Naman, N-3)

For each run, (theta, k) is chosen on validation as the lowest pTTD whose false-alarm rate stays within the single-frame baseline's rate (3.496 events
per camera-hour); test is then scored at that fixed point. Healthy runs only; mean ± std over seeds.

| Model | Val pTTD (min) | Val FA/h | Test pTTD (min) | Test detect within 5 min | Test FA/h | Share of pre-ignition frames under alarm (test) |
|---|---|---|---|---|---|---|
| GRU T8, max aggregator | 3.22 ± 2.01 | 2.49 | 3.52 ± 2.32 | 0.81 | 2.90 | 0.53 |
| LSTM T4 | 4.61 ± 1.75 | 2.61 | 4.91 ± 2.13 | 0.77 | 2.93 | 0.44 |
| GRU T8 | 5.31 ± 1.30 | 1.77 | 5.78 ± 1.33 | 0.70 | 2.04 | 0.34 |
| Single-frame DINOv2 | 4.40 | 3.50 | 6.74 | 0.61 | 4.38 | 0.31 |
| T=1 head | 5.59 ± 0.52 | 3.28 | 6.44 ± 1.04 | 0.67 | 3.64 | 0.29 |
| Detector (YOLO11s) | 9.18 | 2.46 | 12.30 | 0.51 | 2.12 | 0.25 |

At the same validation budget the best temporal head alarms about 3.5 minutes after ignition on test against 6.7 for the single-frame encoder, with fewer
false-alarm events (2.90 against 4.38 per camera-hour). Three cautions: the seed std is 2.0 to 2.3 minutes, so differences under about 2 minutes are noise; false alarms per camera-hour are
higher on test than on validation for every model; and the alarm stays on for a large share of the lead-in (0.53 for the best head on test), which an event count hides.

### 3.5 Why alarm metrics alone mislead

A model that outputs one constant score above theta alarms on every frame. That counts as one false-alarm event per fire, so it meets any false-alarm budget and gets
pTTD 0. The collapsed MobileNet encoder shows pTTD 0.02 and a detect rate of 1.0 on test for exactly this reason. We therefore flag collapsed runs (validation ROC-AUC below 0.70) and
compare only healthy runs, and we report ROC-AUC and AP beside every alarm number.

### 3.6 Detector (YOLO11s) (Mansi, S-9)

**What we trained.** We trained YOLO11s (Jocher & Qiu, 2024) on the D-Fire dataset (de Venâncio et al., 2022) for 60 epochs at image size 640, batch 16, using the Hugging Face mirror of D-Fire because the authors’ download link returned 403 (17,221 training and 4,306 test images). We chose a small recent YOLO because recent comparisons found the YOLO11 family strong on smoke and fire benchmarks, including D-Fire (Alkhammash, 2025), and because recall-oriented YOLO models give a balanced precision and recall for early wildfire detection (Casas et al., 2023).

**Result on its own domain.** On the D-Fire test split the detector reaches mAP@50 0.851 for the smoke class (precision 0.831, recall 0.798, mAP@50-95 0.534) and 0.791 over smoke and fire (runs/det-yolo11s-dfire-s0/smokesentry_meta.json). This is in line with the YOLO11 results reported by Alkhammash (2025) on D-Fire.

Result on FIgLib (E5). We did not fine-tune the detector on FIgLib (decision log, Nov 22). HPWREN publishes bounding boxes for only nine fires, and those nine form our check set, so training on them would remove our only way to test box quality. A third-party box set for FIgLib training fires exists, but it gives no licence, does not list which fires are boxed, and uses its own split, so its fires could overlap our validation or test fires. We therefore used the D-Fire weights as they are and measured the domain gap.

**Boxes.** On the 609 frames of the nine boxed check fires, box mAP@50 is 0.260 (mAP@50-95 0.066, precision 0.361, recall 0.340; runs/det-yolo11s-dfire-figlib-s0-20261116/check_box_map.json). That is less than a third of its D-Fire score.

**Frames.** Used as a frame classifier (frame score = the confidence of its most confident smoke box, threshold and alarm rule tuned on validation), the detector reaches average precision 0.761 and ROC-AUC 0.734 on validation and 0.690 and 0.646 on test (metrics_val.json, metrics_test.json of the same run). The frozen DINOv2 tile encoder reaches 0.762 average precision on test, and GRU T8 on its features 0.795 ± 0.009 over three seeds.

**Alarms.** On test the detector raises 2.122 false alarms per camera-hour (79 events), detects 50.9% of fires within five minutes and has a penalized time to detection of 12.298 minutes, the slowest of the single-frame models.

**Reading.** D-Fire smoke is mostly close to the camera and covers a large part of the image, while an HPWREN plume in its first minutes is a few faint pixels on a distant ridge. The detector learned the first kind well and transfers poorly to the second. This matches the gap other groups report when a detector trained on one smoke dataset is tested on another (Lostanlen et al., 2024). In SmokeSentry the detector therefore only draws boxes in the replay app as a visual aid; it is not part of the alarm decision.

### 3.7 Explanations: Grad-CAM and Grad-CAM++ (Mansi, S-9)

**Method.** For every tile we compute a Grad-CAM (Selvaraju et al., 2017) or Grad-CAM++ (Chattopadhay et al., 2018) map of the tile encoder’s smoke logit. For the frozen DINOv2 ViT-S/14 encoder (Oquab et al., 2024) we take the gradients at the first layer norm of the last transformer block and reshape the 256 patch tokens into a 16 × 16 grid. Tile maps are weighted by the tile’s smoke probability and stitched into one full-frame heatmap (overlaps averaged). We explain the encoder run encoder-dinov2s-frozen-s0-20261117, the encoder used for the demo. Because the main code could not yet load a real DINOv2 checkpoint, we added a loader to the explain module (PR #25). On five test frames of the main demo fire its tile probabilities match the saved preds_test.parquet to within 0.0001, so the heatmaps explain exactly the model whose scores we report.

**Pointing game.** On the 309 positive check frames that have a public smoke box, a frame is a hit when the brightest heatmap pixel falls inside a box. A uniformly random point hits with probability equal to the share of the frame that the boxes cover, which we average over the same frames as the baseline.

| method | frames | fires | hits | hit rate | × random |
|---|---|---|---|---|---|
| Grad-CAM | 309 | 9 | 149 | 0.482 | 59.4 |
| Grad-CAM++ | 309 | 9 | 72 | 0.233 | 28.7 |
| random point | 309 | 9 |  | 0.0081 | 1.0 |

Source: runs/xai-check-dinov2s-frozen-table/pointing_table.csv, built by smokesentry.explain.pointing_table from the two runs’ pointing.csv and pointing_baseline.csv.

**Reading.** The smoke boxes cover on average 0.81% of a frame, so a random point almost never hits. The brightest Grad-CAM pixel lands inside a box on 149 of 309 frames (48.2%), about 59 times the random rate; Grad-CAM++ hits 72 frames (23.3%), about 29 times. The encoder therefore attends to the smoke far more often than chance, even though it was trained without any smoke mask. With a single brightest-point test, plain Grad-CAM localizes better than Grad-CAM++ here; Grad-CAM++ tends to spread its map over several regions, and every spread peak outside the box is a miss. Hits rise as the plume grows: 12 of 45 frames (26.7%) in the first five minutes after ignition, 12 of 39 (30.8%) from five to ten minutes, 35 of 75 (46.7%) from ten to twenty, and 90 of 150 (60.0%) after twenty minutes (Grad-CAM). Eight of the nine fires have hit rates between 39% and 86%; on 20160711_FIRE_ml-n-mobo-c Grad-CAM never hits (0 of 41), because the box covers about 0.1% of the frame on a distant ridge and the peak lands on bright haze along the horizon at the right edge of the image. For comparison, the earlier MobileNetV3 encoder (mnv3l-v1, whose scores barely separated smoke from no smoke) reached 3.2% with Grad-CAM on the same frames. Two things make this test strict: the boxes are tight around faint smoke, and the encoder never saw a smoke mask, only frame labels through multiple-instance learning. A heatmap peak just outside the box on the plume’s edge counts as a miss.

Figures. Figure 1 shows the main demo fire 20190930_FIRE_om-s-mobo-c three and ten minutes after ignition: the heatmap is on a faint wisp behind the ridge at +3 minutes and on the plume at +10 minutes, where the encoder scores 1.00. Figure 2 shows the cloudy demo fire 20180827_Holyflareup_sp-e-mobo-c four minutes before ignition: the encoder already scores 0.92 (preds_test.parquet) and the heatmap lies on the low cloud bank on the horizon, a cloud false alarm that motivates Section 3. Figure 3 is the miss case on 20160711_FIRE_ml-n-mobo-c (green box = public smoke box, white circle = heatmap peak). The 241 heatmaps of the three demo fires (runs/xai-demo-dinov2s-frozen-gradcam/) feed the replay app’s heatmap toggle.

![Figure 1. Main demo fire, +3 and +10 minutes after ignition, with Grad-CAM heatmaps.](figures/s9_fig1.jpg)

*Figure 1. Main demo fire `20190930_FIRE_om-s-mobo-c`, +3 and +10 minutes after ignition, with Grad-CAM heatmaps.*

![Figure 2. Cloudy demo fire, 4 minutes before ignition.](figures/s9_fig2.jpg)

*Figure 2. Cloudy demo fire `20180827_Holyflareup_sp-e-mobo-c`, 4 minutes before ignition: the encoder scores 0.92 and the heatmap lies on the cloud bank.*

![Figure 3. A miss: the public box covers about 0.1% of the frame.](figures/s9_fig3.jpg)

*Figure 3. A miss on `20160711_FIRE_ml-n-mobo-c`: the public box (green) covers about 0.1% of the frame; the heatmap peak (white circle) lands on bright haze.*

### 3.8 Cloud false alarms, provisional (Mansi, S-9; table by Naman)

Low cloud and fog are the most common source of false alarms in camera-based smoke detection; SmokeyNet’s authors estimate that removing cloud false positives would raise its precision to 94.8% (Dewangan et al., 2022). To measure this for our models, each of the 64 validation and 57 test fires was tagged as cloudy or not from four evenly spaced pre-ignition frames, before looking at any model output (data/splits/cloud_tags_v1.csv, PR #33). The tags are Claude-assisted: Claude (Anthropic) tagged each contact sheet under the rule below, and the independent human check is the agreement test described at the end of this paragraph. A fire is cloudy when low cloud, fog, a cloud bank or an overcast is visible near the horizon or terrain in any of the four frames; thin high cloud alone does not count. 47 of the 121 fires are cloudy (23 validation, 24 test). Nine tags are marked as marginal in the file’s notes, and nine fires are night scenes where cloud cannot be judged; these are tagged as not cloudy. Three September 2020 fires show a uniform grey sky that may be a smoke pall from other fires rather than cloud; they are tagged cloudy and noted. A second tagger (Naman) is re-tagging 20 randomly chosen fires (seed 255) without seeing these tags, to measure agreement: [fill: agreement and Cohen’s kappa]. Until that check is in, the cloud false-alarm numbers below are provisional.

run_eval reports cloud_fa_rate, the share of pre-ignition frames of cloudy fires whose smoke probability is above the frame threshold tuned on validation. For the frozen DINOv2 encoder (threshold 0.48) it is 0.301 on validation and 0.437 on test (metrics_val.json, metrics_test.json of encoder-dinov2s-frozen-s0-20261117 after --rescore; no other metric changed; Naman recomputed both values independently and they match). Computed the same way on the clear fires, the rate is 0.152 on validation and 0.244 on test, so on test a cloudy lead-in raises the chance that a single frame is flagged as smoke before any fire exists by about 1.8 times (0.437 / 0.244). The heatmap in Figure 2 shows one such case: the encoder looks at the cloud bank.

Naman rescored all 120 metrics files with these tags (CONTEXT.md, “Cloud false-alarm rate (Nov 24, provisional)”; mean ± std over the healthy seeds). The temporal models keep the gap. On test, GRU T8, the model whose alarm rule brings false alarms down from 4.861 per camera-hour for the encoder to 2.041 ± 0.607, has a cloudy rate of 0.353 ± 0.028 against 0.280 ± 0.021 on clear fires (about 1.3 times); GRU T8 with the max aggregator has 0.353 ± 0.046 against 0.232 ± 0.017 (about 1.5 times), and LSTM T8 has 0.255 ± 0.041 against 0.179 ± 0.012 (about 1.4 times). So the temporal head lowers the cloud penalty but does not remove it: clouds are still the main source of frame-level false positives. The YOLO11s detector does not show the gap (0.235 cloudy against 0.264 clear on test), which fits a model that looks for smoke-shaped boxes rather than a bright, low-contrast tile. Each rate is a frame-level rate at that model’s own val-tuned threshold, not a count of alarm events, and the thresholds differ between models, so the cloudy/clear ratio should be compared within a model, not the rates across models.

Naman's rescore of the same quantity for the main models (healthy runs, mean ± std over seeds; test and validation; from `runs/*/metrics_*.json` and `preds_*.parquet`):

| Model | Test, cloudy fires | Test, clear fires | Val, cloudy | Val, clear |
|---|---|---|---|---|
| Single-frame DINOv2 | 0.437 | 0.244 | 0.301 | 0.152 |
| GRU T8, max aggregator | 0.353 ± 0.046 | 0.232 ± 0.017 | 0.149 ± 0.049 | 0.086 ± 0.009 |
| GRU T8 | 0.353 ± 0.028 | 0.280 ± 0.021 | 0.198 ± 0.009 | 0.134 ± 0.006 |
| LSTM T8 | 0.255 ± 0.041 | 0.179 ± 0.012 | 0.115 ± 0.027 | 0.080 ± 0.007 |
| Detector | 0.235 | 0.264 | 0.192 | 0.213 |

**Second-tagger check.** Naman, who had not seen the other tags, labelled 20 fires drawn at random (seed 255) from the same contact sheets with the same rule. The two taggers agree on 17 of 20 fires (85.0%), Cohen's kappa 0.667 (substantial agreement by the usual scale, but with only 20 fires the interval is wide). Two of the 20 fires had their first-tagger tags shown to the second tagger by mistake while the file was being checked; without them, 15 of 18 agree (83.3%), kappa 0.649. All three disagreements go the same way: the human tagger marked the fire cloudy and the first tagger clear, on fires with only high, thin or streaky cloud (`20180614_Bridle_hp-n-mobo-c`, `20190728_FIRE_sp-n-mobo-c`, `20200812_LakeFire_dwpgm-n-mobo-c`). The first tagger applies the rule "thin high cloud alone counts as clear" more strictly, so the cloudy set is, if anything, conservative: the cloudy-to-clear ratios above are not inflated by over-tagging. The tags remain a small, model-assisted label set and the cloud numbers are still best read as indicative.

### 3.9 Speed

Forward pass only, one frame of 45 tiles, 50 warm-up and 200 timed iterations, one Windows workstation (RTX 5080 Laptop GPU, Intel Core Ultra 9 275HX CPU).

| Model | GPU (ms) | CPU (ms) |
|---|---|---|
| MobileNetV3-Large encoder | 9.63 ± 0.99 | 143.83 ± 20.52 |
| DINOv2 ViT-S/14 encoder | 50.63 ± 2.04 | 872.21 ± 47.02 |
| DINOv2 + GRU T8 + cross-tile transformer | 51.42 ± 1.55 | 880.85 ± 48.48 |

Cameras send about one frame a minute, so even the CPU pipeline (under 1 s) runs in real time. A second machine (Manav's laptop) gave implausible CPU numbers and is being rerun
**[TODO Manav]**. The pipeline JSON labels its head `none` because it was written before the label fix; the timed head was the GRU.

### 3.10 Replay demo (Ayush)

A FastAPI page replays a saved test fire frame by frame with the 45-tile score grid, the probability timeline, the alarm (the validation-tuned point), detector boxes and, optionally,
a Grad-CAM heatmap; it runs no model and needs no GPU. Demo fires were picked by eye before looking at any model output: `20190930_FIRE_om-s-mobo-c`, `20180827_Holyflareup_sp-e-mobo-c` and
`20190716_Riverfire_rm-w-mobo-c`. A 52-second backup recording is on the team Drive. The temporal head's own tile output is not meaningful (its tile loss sees only pre-ignition negatives), so the grid shows the encoder's tile scores.
The heatmap toggle needs the Grad-CAM images (Mansi's zips) unpacked into the explanation run folder **[TODO Ayush]**.

### 3.11 Reproducibility (Manav)

On a fresh clone with a new environment (macOS, Python 3.12), install, fake data, the tests and the full smoke script pass. Rescoring Ayush's MobileNet predictions with `run_eval` reproduced validation F1 0.6704684317718942 and test
F1 0.6717329757115184 bit for bit. We also recomputed all 120 validation and test metrics files on the Drive runs folder from their prediction files, and they match; every test file uses the operating
point fixed on validation.

## 4. Difficulties and how we resolved them

| Difficulty | Effect | Resolution |
|---|---|---|
| No pixel-level smoke labels; boxes for only 9 fires | The encoder learns from frame labels only; MobileNet collapsed | Multiple-instance learning; ROC-AUC, AP and always-positive F1 in every metrics file; DINOv2 encoder |
| A 50%-positive split makes a collapsed model look fine on F1 | We nearly trusted a model that learned the class prior | Ranking metrics and a collapsed-run flag everywhere |
| CfC and several ablation runs collapse by seed | Ablation differences are mostly seed instability | Report healthy seeds and the collapse count separately; claim nothing significant over 3 seeds |
| Alarm metrics can be gamed by an always-alarm model | pTTD 0 and detect rate 1.0 for a collapsed model | Pre-ignition alarm share and a collapse flag next to every alarm number |
| One GPU workstation held all data, caches and checkpoints; a restart killed the DINOv2 run after 7 of 20 epochs | Risk and delay | Kept the best checkpoint (epoch 4, selected on validation); moved every artifact to a shared Drive folder |
| Stale or mixed result tables (`tables_val.csv` mixed MobileNet v1 and v2) | Risk of quoting wrong numbers | Rebuilt the tables from the metrics files and recorded the problem in `CONTEXT.md`; never quote the old table |
| The real DINOv2 checkpoint could not be loaded by the shared loader | Blocked Grad-CAM and feature extraction | Fixed in the loader and validated on the real checkpoint; Grad-CAM also got a loader that needs no download |
| Merge conflicts in the shared status file | Wasted review time | A written rule: edit only your own lines, newest log row on top, merge `main` before review |
| Test accuracy lower than validation for every model (e.g. GRU T8 AP 0.897 to 0.795) | Headline numbers are lower than selection numbers | Quote test as the headline and validation only for selection; say the test set has 57 fires |

## 5. Remaining tasks

| Task | Owner | Due (proposed) |
|---|---|---|
| ~~Independent 20-fire cloud tags, then agreement and kappa~~ (done Nov 24: 85.0% agreement, kappa 0.667) | Naman | Done |
| Rescored runs and the N-3, N-4, N-7 tables uploaded to the team Drive | Ayush (upload), Naman | Nov 25 |
| Laptop CPU latency rerun with fixed threads | Manav | Nov 25 |
| Unpack the Grad-CAM zips for the demo; rehearse | Ayush, Mansi | Nov 28 |
| Encoder slides and cloud slides added to the talk deck | Manav, Mansi | Nov 28 |
| Merge the section texts and figures into one report; convert to the submission format | Naman | Draft Nov 25; final Nov 30 |
| Confirm Gu and Dao's venue; each teammate reads their review paragraphs against the papers | All | Nov 28 |
| Final presentation | All | Dec 2 |

## 6. Literature review

Carry over the 17-paper review from the Oct 28 report and update it with the references below **[TODO Naman, with Mansi: the references list was metadata-checked, but nobody has checked each review paragraph's numbers against its paper]**.
The reference list is in `docs/references.md` (APA 7, 25 entries); the report may cite only entries on that list.

## 7. Notes on AI assistance and sources

- Code, tagging support and drafting used Claude Code (Anthropic). The cloud tags and the references check were produced with Claude's help; each teammate's section lists what they wrote themselves **[TODO each: disclosure sentence]**.
- Every result in this report comes from files produced by `smokesentry.eval.run_eval` or from tables generated from them; the sources are the Drive runs folder of 2026-11-24, `CONTEXT.md` ("FOR THE REPORT"), `docs/m8_encoder_sources.md` and `docs/e1_analysis/e1_analysis.md`.
- Sections 3.6 to 3.8 are Mansi's S-9 text (v3, 2026-11-24), merged here with her figures; Ayush's A-11 section (Drive `report/`) is the longer version of 2.2, 2.3 and 3.10.
