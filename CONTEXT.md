# SmokeSentry — Project Context
_Last updated: see the top row of the Change log (AGENTS.md rule 13: do not edit this line)_

<!--
How to update (AGENTS.md rules 11-13): every commit that changes anything outside this file must
also change this file. Edit only your own lines (rule 13), add Change log rows at the top, and
never edit the "Last updated" line. In the Change log, write `pending` for your own commit; the
next commit replaces it with the real short sha (a commit cannot contain its own sha). Results are copied from runs/*/metrics_*.json only, never typed from memory.
-->

## Current state
- Fake data: `python scripts/smoke_test.py` passes every step from a fresh clone (docs/SMOKE_TEST.md); CI runs tests + the rule-11 check on every push and PR.
- Real data (2026-10-26, on the GPU machine (Ayush's workstation; ask Ayush for access); runs and index live only there): FIgLib download/index/stats, MIL encoder, five temporal val runs, Grad-CAM on the check set, YOLO11s on D-Fire all finished.
- Problem: the val results collapse to always-positive (Known issues), so they do not compare models yet. The diagnostics tooling and training fixes (PR #2, with the zero-loss-batch fix from PR #11) are merged into main (merge commit `b3aee63`, 2026-11-21), approved by Manav as a correctness and infrastructure check only; no claim about real-data GPU performance or model quality. The GPU runs are `scripts/run_diagnostics.md`.
- PR #1 (real data) was squash-merged into main on 2026-10-27.
- PR #14 (M-3, DINOv2 frozen/fine-tuned encoder support and the cache-head trainer) is merged into main (merge commit `0d240ec`, 2026-11-22, approved by Naman after review fixes; main: ruff clean, `pytest -q` 205 passed). It trains from a cached DINOv2 feature file with frame-level MIL, so it can learn from FIgLib positives that have no tile labels; whether it helps on real frames is not known until Ayush runs it (Next steps 11). `--backbone-run` is required outside `--smoke-test`.
- PR #16 (M-4, `scripts/run_e1.py`) is merged into main (merge commit `970dd0d`, 2026-11-22): plans and runs the nine E1 encoder jobs (3 encoders x seeds 0-2) on val only with `python scripts/run_e1.py --dry-run`. E1 caches are isolated (`mnv3l-e1`, `dinov2s-frozen-e1`, `dinov2s-ft4-e1`), so it cannot overwrite `mnv3l-v2` or `dinov2s-frozen-v1`. E1 trains DINOv2 on images with `encoder.train`, not the cache-head path; say so when quoting the E1 result. Ayush runs it (Next steps 12).
- 2026-11-23 (Ayush, A-5 to A-9): first working model. The frozen DINOv2 ViT-S/14 encoder `encoder-dinov2s-frozen-s0-20261117` (cache `dinov2s-frozen-v1`) passes the sprint plan's working bar on val (ROC-AUC 0.8391302819484521, AP 0.8763608875545676, F1 at 0.5 0.7647651683128401 vs always-positive 0.6697867914716589; `metrics_val.json`). The MobileNetV3 retrain `mnv3l-v2` (A-5) is still collapsed. E2 (30 runs), E3 (6) and E4 (6) on `dinov2s-frozen-v1` are done on val, and A-9 scored every finished model once on test with val-tuned settings (45 test C8 files). Tables: FOR THE REPORT, "Results (Nov 23)". All artifacts are in the team Drive folder [SmokeSentry/](https://drive.google.com/drive/folders/1vn7XEc-CghEaomRcss9RIXQyFxxSISfK) (layout in FOR THE REPORT).
- A-10 replay app (branch `ag/a10-replay`, Ayush): the viewer and WebSocket replay now use each run's validation alarm (theta, k) from its `metrics_val.json` instead of the config default, reset them when the run changes, reject bad run ids and out-of-range theta/k/speed, return 404 for unknown frames and show image/load errors in the page. README gains a real-fire replay section with the three test demo fires (H14). Ported from the Nov 16 draft PR #7; no model or eval code changed.
- PR #18 (M-5, `python -m smokesentry.encoder.latency`) is merged into main (merge commit `adfa0c7`, 2026-11-22): inference-only latency benchmarks writing `runs/latency_{machine}_{yyyymmdd}.json`. No production CPU or GPU numbers exist yet; the numbers measure the model forward only (no tiling or image decode). Commands: `scripts/run_latency.md` (Next steps 6).
- PR #15 is merged into main (merge commit `3bcd426`, 2026-11-22): `test_run_e2` no longer depends on the date.
- PR #13 is merged into main (merge commit `f819674`, 2026-11-22): `scripts/run_e2.py` (N-2) plans and runs the E2/E3/E4 temporal sweeps on val and writes `runs/sweep_manifest.csv` (`--dry-run` first); the N-6 collapse fallbacks are config flags, all off by default (`scripts/run_fallbacks.md`). Ayush: this unblocks A-7 (commands in Next steps 9).
- PR #28 (`7732961`, merge record), #29 (`5cc4e98`, N-3 tool), #31 (`a31098c`, N-3 collapse guard) and #32 (`5278a0d`, N-4/N-7 tool) are merged. PR #19 (`be7cd41`), #20 (`cccaccd`, S-4/S-5/S-6 code), #22 (`5689282`, replay app), #23 (`0445d05`, Ayush's results record), #25 (`80bd814`, DINOv2 Grad-CAM loader and S-5 results), #26 (`219559b`, DINOv2 reload + latency label), #27 (`d2e7090`, M-2), #24 (`10050a1`, M-7) and #21 (`708f51a`, Colab guide + references) are merged into main (2026-11-23/24); ruff clean, `pytest -q` 281 passed on the #26 merge. The DINOv2 reload fix (#26) is not yet confirmed on the real checkpoint (Ayush). The references in `docs/references.md` are approved for format only: nobody has checked their metadata or each review paragraph against its paper.
- Open: masks are not public (encoder is MIL); design doc in the repo is still v1.0 (the v1.1 file has not been committed, so the v1.1 sync is waiting).

## Deadlines
| What | When |
|---|---|
| Status report (PDF) | Wed Oct 28, 4:59 pm PT |
| Code freeze | Sun Nov 22, 11:59 pm (the sprint plan moved it from Wed Nov 18; whether Nov 18 was an instructor deadline is unconfirmed) |
| Held-out test evaluation, once, with the frozen val settings | Mon Nov 23 |
| Results locked | Tue Nov 24 |
| Report draft | Wed Nov 25 |
| Final report | Mon Nov 30 (assumed; the Canvas due date is not confirmed) |
| Final presentation | Wed Dec 2 |

## Who is doing what right now
| Person | Task IDs | Branch | Status |
|---|---|---|---|
| Naman Chheda | repo setup (12.1), NC-1–NC-3 starter, smoke test + CONTEXT.md; sprint N-1 to N-9 | `nc/context-merges-n3` | N-1, N-2, N-6 done. All open PRs except stale #12 are merged and reviewed (see the Change log row of 2026-11-24). Now: N-3 (alarm operating points on val), then N-4, N-7, N-5 memo, N-8 report assembly (draft Nov 25), N-9 design doc v1.2, CODEOWNERS and protecting `main`; tag the 20 fires in `agreement_fires.csv` (S-6). No reviews owed right now |
| Ayush Gawai | A-1 to A-11 | `ag/final-results` (PR #23), `ag/a10-replay` (PR #22) | All done. A-1 to A-9 results, latency, Drive folder [SmokeSentry/](https://drive.google.com/drive/folders/1vn7XEc-CghEaomRcss9RIXQyFxxSISfK). A-10 demo verified on real files + backup recording. A-11 report section (Drive `report/`) and slides (githack deck). Waiting only on reviews of #22/#23 and Mansi's C7 heatmaps for the demo toggle |
| Manav Patel | M-1–M-8 | `manav/m5-cpu-latency-final` (PR #36) | M-2, M-3, M-4, M-5 harness, M-6 (PR #30), M-7 and M-8 (PR #34) are merged; PR #12 is closed. PR #36: schema v2 `median_ms` / `p95_ms` (model-forward only) in `smokesentry/encoder/latency.py`, and the JSON records `torch_threads`. His laptop CPU numbers (`--machine manav-cpu`) are not in git (`runs/` is ignored) and are suspect: MobileNet 2.5 s per frame against 144 ms on Ayush's CPU, and slower than DINOv2. Rerun on an idle machine with a fixed thread count, then upload to Drive. Open: encoder slides for the deck (Nov 28) |
| Mansi Verma | MV-1–MV-3; sprint S-1–S-9 | `mv/c7-in-runs` | All S-1 to S-9 work delivered. Merged: PR #20 (S-4/S-5/S-6 code), #21 (S-1 Colab, S-7 references), #25 (DINOv2 Grad-CAM loader), #33 (S-6 `cloud_tags_v1.csv`, 47 of 121 cloudy). S-9 report section (md + docx, 3 figures) and talk-deck slides sent to Naman (hand-off Drive folder + email). Demo C7 heatmaps and the 3 check XAI folders are in team `runs/` (Nov 24). Waiting on: Naman's 20-fire agreement tags (fills agreement + kappa in S-9), nothing else (S-9 cloud paragraph uses Naman's Nov 24 rescore table) |

## Results so far
Numbers are copied from `runs/*/metrics_*.json` only, never typed from memory.

| run_id | split | F1 | TTD min | notes |
|---|---|---|---|---|
| encoder-mnv3l-s0-20261116 | val | 0.6704684317718942 | 0.7341145833333333 | Manav M-7 local rescore of Ayush Drive C5 (`preds_val.parquet`); bit-identical to Ayush `metrics_val.json`. precision 0.515556483608269, recall 0.9584627329192547, threshold 0.05, AP 0.5433876448474303. Test (same OP, not tuned on test): F1 0.6717329757115184 |
| encoder-mnv3l-s0-20261026 | val | 0.6569224522939505 | 0.09470899470899471 | precision 0.5042592977353002, recall 0.9421583850931677, threshold 0.05, early stop epoch 6, best epoch 2. Alarm pttd 5.712239583333334 |
| temporal-none-mnv3l-v1-T1-s0-20261026 | val | 0.6703983337672481 | 0.0 | precision 0.5043086564825695, recall 0.999611801242236, threshold 0.82 |
| temporal-lstm-mnv3l-v1-T2-s0-20261026 | val | 0.6709256844850066 | 0.0 | precision 0.5051040439733019, recall 0.9988354037267081, threshold 0.75 |
| temporal-gru-mnv3l-v1-T2-s0-20261026 | val | 0.670225231089702 | 0.0 | precision 0.5042115572967679, recall 0.9992236024844721, threshold 0.87 |
| temporal-cfc-mnv3l-v1-T2-s0-20261026 | val | 0.6697867914716589 | 0.0 | precision 0.5035183737294762, recall 1.0, threshold 0.05. Alarm detect_rate_2min 0.0 |
| temporal-cfc-mnv3l-v1-T4-s0-20261026 | val | 0.6697867914716589 | 0.0 | precision 0.5035183737294762, recall 1.0, threshold 0.05. Alarm ttd_mean_min 18.833333333333332 |

D-Fire detector (`runs/det-yolo11s-dfire-s0/smokesentry_meta.json`, key `val_test`, not a frame `metrics_*.json`). Test split, 60 epochs. Overall mAP50 0.7911953026333179, mAP50-95 0.4602616501712637, precision 0.7832188283361232, recall 0.729899531053742. Smoke mAP50 0.8510541069394435, precision 0.8313119877731784, recall 0.7975381925422667, mAP50-95 0.5341406325679967. Fire mAP50 0.7313364983271924.

## Decisions log
| Date | Decision | Why |
|---|---|---|
| 2026-11-24 | N-5: continue the temporal study; do not switch to the negative-result report. The report states the negative parts plainly: MobileNetV3 collapsed, CfC unstable and not better than GRU/LSTM, small and uncertain gains, a val-to-test drop | The frozen DINOv2 encoder passes the working bar on val (AP 0.876, F1 0.765 against 0.670 always-positive) and a window of 8 frames adds about +0.033 test AP over it (95% CI over the 57 test fires +0.004 to +0.059) and halves the alarm delay at the same val false-alarm budget (3.5 against 6.7 min on test). Full memo in FOR THE REPORT (Naman) |
| 2026-11-24 | N-3 headline operating point = the val-chosen (theta, k) under the baseline FA cap (the design-doc rule: lowest pTTD with val FA/camera-hour at most the single-frame baseline's, 3.496), compared on healthy runs only (val ROC-AUC at least 0.70), with the FA <= 2 and FA <= 1 budgets as sensitivity rows. Fixed before the test numbers were read | Test is scored at the val-fixed points only (`--score-test`), never used to pick; the budget rule was set before looking at test so no budget is cherry-picked (Naman) |
| 2026-11-23 | Primary encoder for the temporal study and the demo = frozen DINOv2 (`dinov2s-frozen-v1`) | Val AP 0.8763608875545676 vs 0.5433876448474303 for `mnv3l-v2` (both `metrics_val.json`); `mnv3l-v2` scores every frame below 0.5 (F1 at 0.5 = 0.0) (Ayush) |
| 2026-11-23 | `encoder-dinov2s-frozen-s0-20261117` is used as-is: training was killed after epoch 7 of 20 (workstation restart), `best.pt` = epoch 4, val AP 0.8763802966041453 in `train_log.csv`. Not resumed | Patience 6 would have stopped it at epoch 10 unless epochs 8 to 10 beat epoch 4; epochs 5 to 7 were all lower. A resume costs about 3.7 GPU hours. The backbone is frozen, so the C4 features do not depend on the head (`STOPPED_EARLY.txt` in the run) (Ayush) |
| 2026-11-23 | A-9 final list = every finished model: both encoder runs, the detector, and all 42 E2/E3/E4 temporal runs. Each scored once on test with `run_eval --split test --tune-on-val` (+ `--baseline-run` for temporal runs), which re-derives the threshold and (theta, k) from `preds_val.parquet` only | No list was agreed by Nov 22. Scoring all of them avoids picking on test; the best configuration is chosen on val (mean val AP), never test. N-3 may still pick other val operating points; re-scoring test with operating points fixed on val is not tuning (Ayush) |
| 2026-11-23 | `dinov2s-frozen-v1` was extracted for train, val, test and check only (306 fires), not test2 or omitted | No experiment uses test2/omitted; saves about 40% of extraction time (Ayush) |
| 2026-11-23 | Team Drive folder is `SmokeSentry/` on Ayush's SJSU Drive (https://drive.google.com/drive/folders/1vn7XEc-CghEaomRcss9RIXQyFxxSISfK); the Nov 16 private Gmail backup stays as the old-artifact archive | Large uploads go through rclone on that account; the Gmail folder was never shared (Ayush) |
| 2026-11-23 | Demo fires (H14): `20190930_FIRE_om-s-mobo-c` (developing plume), `20180827_Holyflareup_sp-e-mobo-c` (low cloud before ignition), `20190716_Riverfire_rm-w-mobo-c` (120 s gaps); all test split | Picked by eye from processed frames and C1 gaps on Nov 16, before looking at any model output. Team to confirm (Ayush) |
| 2026-11-22 | Detector E5 = option A (sprint plan S-3): the D-Fire YOLO11s (`det-yolo11s-dfire-s0`) is used on FIgLib as-is, with no FIgLib fine-tune. It is evaluated at image level on val and test (F1, time to detection, false alarms, p_smoke = max box confidence) and by box mAP@50 on the 9 check fires; the report states the D-Fire to HPWREN domain gap. Option B (fine-tune on the boxed check fires) is not used. Team to confirm in the group chat | HPWREN publishes boxes only for the 9 check fires, which no model may train on. The CCPE repo (github.com/WCUSTC/CCPE) says it released FIgLib training-set smoke boxes (VOC xml), but it gives no licence, does not list which fires are boxed, uses its own train split (so boxed fires may be our val, test or check fires) and is served from a bare IP address; checking and converting it would not fit before the Nov 22 freeze, and the GPU time is needed for A-7 (Mansi) |
| 2026-11-21 | New team rule (AGENTS.md rule 12): when you finish a feature end to end, merge into main, or create something teammates need for their own work, say so in CONTEXT.md in that PR: what it is, the exact command, who must know and what they do next. CONTEXT.md changes go in the PR, never straight to main | Merges and new tools were only visible in the git log, so teammates did not know what to start (e.g. M-3 once PR #2 merged). Two CONTEXT.md commits pushed straight to main conflicted with PR #2 and had to be resolved twice |
| 2026-11-21 | PR #2 was merged with a merge commit, not a squash, and one teammate approval was enough | The sprint plan said squash and four approvals. Nine other PRs (#3–#10, #13) are stacked on its commits; a squash would make each show PR #2's diff again and conflict. Manav's approval was the bar the team chose (Naman) |
| 2026-11-21 | N-6 collapse fallbacks are config flags, all off by default: `balance_pre_post`, `rank_weight`, `image_pool` / `topk`, and `labels.min_pos_offset_s` for the offset sweep. A non-default flag needs `run_tag` | Sprint plan N-6. Run ids carry no flag values, so an untagged flagged run could overwrite or resume a run with other settings. The top-level flags join the resume identity only when non-default, so runs started before the flags existed still resume and skip |
| 2026-11-21 | The sweep launcher scores every run with `run_eval --split val --tune-on-val` (plus `--baseline-run` when given), runs the commands in one process, and picks the "best" e2 configuration for e3/e4 by mean val AP over seeds from the manifest | The sprint plan lists `run_eval --split val --baseline-run`, but the baseline only matters with `--tune-on-val`, and that is what writes the val operating point (θ, k) the held-out evaluation (A-9) reuses. In-process avoids a torch import per command across ~30 runs. Val only: the launcher has no test option |
| 2026-10-27 | Alarm (θ, k) sweep also tries θ = the tuned frame threshold; C8 reports `alarm.fires_detected`, `baseline_run`, `fa_cap` | The fixed 0.30–0.90 θ grid can lie above every score of a low-confidence model, so cfc-T2 had frame recall 1.0 at threshold 0.05 while no alarm could fire (tie-break then picked θ 0.90) |
| 2026-10-27 | C8 gains an optional `diagnostics` block (ROC-AUC, AP, F1/P/R at 0.5, always-positive F1, p_smoke summaries) | F1 alone could not tell a collapsed model from a weak one; optional, so old metrics files stay valid |
| 2026-10-27 | Encoder and temporal heads pick `best.pt` / early-stop by val average precision (`select_metric: ap`) | Tuned F1 on a ~50% positive split is maximized by always-positive, which rewarded collapse |
| 2026-10-27 | Temporal `pos_weight_img` 1.0 (was 5); encoder 20 epochs, patience 6, `mil.r` configurable (null = max) | Splits are ~50% positive, so weighting positives 5× pushes toward always-positive |
| 2026-10-27 | Positives earlier than `labels.min_pos_offset_s` = 180 s are left out of the training loss (not evaluation) | The first minutes after "first visible plume" are often visually empty at tile scale; they were teaching the model to fire on nothing |
| 2026-10-27 | Temporal `temporal_input: auto` = feats + frame-to-frame deltas when T ≥ 2 | Smoke is a change over time; deltas let the heads see it directly |
| 2026-10-26 | Ablation runs (E3/E4) set `run_tag=...`; it goes into the run_id before the seed | Without it, e.g. CfC with and without timespans at the same T/seed/day get the same run_id and the second silently overwrites the first |
| 2026-10-26 | Every commit updates CONTEXT.md (AGENTS.md rule 11), enforced by `.githooks/pre-commit` and CI | One shared, current memory for four people and their agents |
| 2026-10-26 | Weak supervision with MIL (image labels; frame score from the tiles, e.g. max over tile logits) for the tile encoder | SmokeyNet's FIgLib masks are not public (logged by Naman; design doc fallback 3) |
| 2026-10-26 | Our own fire-level split instead of SmokeyNet's list | The SmokeyNet split list is unreachable (logged by Naman). Split stays by fire, never by frame |
| 2026-10-26 | Check set = the 9 fires with public boxes | Only these have boxes for the pointing game and detector box mAP (logged by Naman; v1.0 says 10 fires) |
| 2026-10-26 | Design doc v1.1 will carry the fixes found while building the starter code (see Known issues) | Keep the doc the source of truth; v1.1 is not in the repo yet |
| 2026-10-26 | CfC receives timespans as `[B*45, T, d]` instead of `[B*45, T]` | ncps 1.0.1 squeezes `timespans[:, t]`, so `[B*45, T]` crashes; same values, broadcast over units (`temporal/models.py`) |
| 2026-10-26 | Split rule for `figlib_split_v1.csv` (script output of `python -m smokesentry.data.make_split`) | SmokeyNet's list is unreachable. Claude and Codex both said: drop monochrome cameras, never put two cameras of one fire in different splits, hold out 2022+. Seed 255 is already the project's split seed. Counts below are from that script, not estimated |
| 2026-10-26 | D-Fire images come from Hugging Face `hanvithSai/gavin-dfire-raw` (Kaggle `shubhamkarande13/d-fire`), and the real train uses epochs 60, batch 16, workers 0 | The author OneDrive link returns 403. Batch 16 is the 16 GB laptop override of the yaml default 32. Windows DataLoader workers stay at 0 |

## Known issues / open questions
- 2026-11-24 (Naman): independence of the 20-fire agreement check. While checking PR #33 on 2026-11-24 the first three rows of `cloud_tags_v1.csv` were printed in the working session; two of them are in `agreement_fires.csv`: `20161113_FIRE_bm-n-mobo-c` (Mansi's tag 0) and `20161113_FIRE_bm-w-mobo-c` (tag 0, note "small cumulus high in sky, none near horizon"). Naman may have seen these two tags. Report agreement and kappa on the other 18 fires and say so, or on all 20 with the two marked; do not hide it. Mansi's `cloud_tagging_tool_for_Naman.zip` also contains `cloud_tags_v1.csv`: do not open it before tagging.
- 2026-11-24 (Naman, Drive `runs/` audit): all 75 `metrics_val.json` and 45 `metrics_test.json` validate (C8), reproduce exactly from their `preds_*.parquet` at the stored threshold/theta/k, every test file uses its val point (`tuned_on` val), val has 64 fires / 5116 frames and test 57 / 4488, and `tables_test.csv` regenerates exactly with `eval.report_tables`. Open items found:
  - `tables_val.csv` on Drive is stale: it has five `mnv3l-v1` temporal groups whose run folders are not in the folder and an `encoder-mnv3l` row that mixes v1 and v2 (n_runs 2), and lacks the ten `mnv3l-v2` groups. Its DINOv2 rows are correct. Regenerate before quoting any MobileNet row.
  - An always-alarm model gets pTTD 0 and a high detect rate at one FA event per fire, so alarm metrics (pTTD, detect rate, FA/camera-hour) cannot be compared without ROC-AUC or AP. The collapsed `encoder-mnv3l` shows pTTD 0.02 and detect rate 1.0 on test for this reason. N-3 adds `pre_alarm_frac` and a collapsed flag.
  - The 30 `mnv3l-v2` temporal heads were tuned with `--baseline-run encoder-mnv3l-s0-20261116`, whose val FA rate at theta 0.5 is 0.0 (its scores never reach 0.5), so their FA cap is 0.0. Do not compare their alarm numbers.
  - FA/camera-hour is higher on test than val at the val-chosen point (test has 37.2 camera-hours, val 42.6): e.g. baseline-cap budget val 1.77 to test 2.04 for GRU T8, encoder 3.50 to 4.38. The val FA budget is not kept on test.
  - The latency JSON for the GRU pipeline still says `temporal_config: none` (run at `cccaccd`, before PR #26); the timed head was the GRU. The label is fixed on main, the numbers are right.
  - The `git_commit` fields differ across runs (`caa4a3d` for the encoders' val files, `cccaccd` for test and temporal, `unknown` for the 30 Kaggle runs); metrics are reproducible from the preds regardless.
- 2026-11-23: the temporal head's tile output (`p_tiles` in temporal C5) is near zero everywhere: its tile loss only sees known tile labels, and on FIgLib those are only pre-ignition negatives. Show tile grids from the encoder run (MIL tile scores), as the demo does. Naman (owner) to note in the temporal section.
- 2026-11-23: `encoder/latency.py` labels a `--temporal-run` pipeline with the config default (`temporal=none`) instead of the run's kind; the timed head is the run's own (built from its config.yaml, strict `load_state_dict`). Cosmetic; Manav.
- 2026-11-23: main cannot load a real DINOv2 checkpoint. `encoder/extract_features.load_encoder_run` rebuilds with `build_encoder(cfg.name, pretrained=False)`, which since M-3 is the offline stub, so `load_state_dict` fails on `encoder-dinov2s-frozen-s0-20261117/best.pt` (missing `blocks.*.attn.weight`, unexpected `blocks.*.attn.qkv.weight`). This breaks DINOv2 Grad-CAM (S-5), `extract_features` and `train_head_on_cache` for real runs; MobileNetV3 is not affected and A-6/A-7/A-9 results are not affected (extraction ran at `caa4a3d`). Manav (owner): e.g. build with `pretrained=str(cfg.name).startswith("dinov2")` (hub architecture; the checkpoint then overwrites the weights).
- 2026-11-23: some temporal heads collapse to always-positive depending on the seed (val AP 0.51 to 0.61, most with training loss near 0.693): all three CfC T4 seeds, CfC T2 seed 0, CfC T8 seeds 0 and 1, `none` T1 seed 0, 4 of 6 E3 runs (CfC no-timespans seeds 1 and 2, LSTM no-dt seeds 0 and 1) and 2 of 3 E4 mean-aggregator runs (seeds 0 and 2) (`runs/sweep_manifest.csv`). GRU and LSTM in E2 (every T) and the E4 max-aggregator runs did not collapse. So E3 (no timespans / no dt) and E4 (mean aggregator) differences are mostly this instability, not the ablated input; say so in the report. The always-positive runs show detect rate 1.0 and pTTD 0 in the alarm columns, which is an artefact of firing on every frame.
- 2026-11-23: every model drops from val to test (e.g. GRU T8 AP 0.897 to 0.795, DINOv2 encoder 0.876 to 0.762; FOR THE REPORT). Not investigated; test has 57 fires.
- 2026-11-23: on the GPU workstation, scikit-learn's `_sag_fast` DLL is blocked by Windows Application Control, so `scripts/linear_probe.py` fails there; the `dinov2s-frozen-v1` probe was not run. `run_eval` (ROC-AUC, AP) works.
- 2026-11-23: `report_tables` groups runs by run_id minus seed and date, so `encoder-mnv3l-s0-20261026` (v1) and `encoder-mnv3l-s0-20261116` (v2) land in one `encoder-mnv3l` row. Quote encoder runs from their own `metrics_*.json`.
- 2026-11-23: not run (cut line): E1 (3 encoders x 3 seeds), DINOv2 ft4, extra encoder seeds, test2. `cloud_fa_rate` is null until S-6; then `run_eval --rescore` (val and test; tuning stays on val).
- Val results collapse to always-positive. Val positive share is 0.5035, so always-positive F1 = 0.6698, which equals the CfC runs. Thresholds hit the 0.05 search floor. cfc-T2 frame recall is 1.0 but its alarm never fires. Diagnostics are next.
  - 2026-10-27: the never-firing alarm is an eval bug (θ grid 0.30–0.90 above every score; fixed in `nc/diagnostics`, so rescoring changes θ/k and alarm numbers). The collapse itself is not diagnosed yet: run `scripts/run_diagnostics.md` and record ROC-AUC/AP and the linear probe.
  - 2026-11-23 (Manav M-2): MobileNet / `mnv3l-v1` ranking collapse documented in `docs/m2_mobilenet_collapse.md`. Available run `encoder-mnv3l-s0-20261116` val AP 0.5433876448474303, ROC-AUC 0.5567270718198268, F1 0.6704684317718942 ≈ always-positive; C3 has 0 positive tiles. Historical `encoder-mnv3l-s0-20261026` run dir not found on Drive search. DINOv2 encoder in `tables_val.csv` AP 0.8763608875545676 on the same val protocol.
- 2026-11-19: temporal training crashed on a batch of only early positives (`backward()` on a loss with no grad_fn); fixed by PR #11 (merged into `nc/diagnostics`). `encoder/train.py` was checked and is not affected: `tile_loss` and `mil_loss` already return `logits.sum() * 0.0` for empty input.
- 2026-11-21: `main` is not protected on GitHub, and two CONTEXT.md commits pushed straight to it conflicted with PR #2. Put CONTEXT.md changes in the PR branch; protect `main` (Next steps).
- Design doc v1.0 disagrees with the decisions above (split source, 10 vs 9 check fires, MIL) and lacks AGENTS.md rule 11 in section 13.1. Needs v1.1; the v1.1 sync (httpx, CI triggers, rule 7, etc.) is waiting for the v1.1 file to be committed.
- `encoder/train.py` still defaults to tile supervision so the fake-data tests keep their tile labels. Real training passes `supervision=mil`.
- The HPWREN Tar index and the label indexes use unquoted `href=` links. Requesting the label directory without `index.html` returns 403. The VOC xml files themselves also return 403; the CSV boxes are the public labels, and the downloader stops the VOC walk after the first unreadable fire instead of retrying.
- `20250123_GilmanFire_tdllns-mobo-c.tgz` came back as 150 bytes and did not extract. The other 525 fires are on disk. One bad tarball no longer aborts the run.
- `20200831_FIRE_wc-n-mobo-c` (train) names frames `epoch.jpg` with no offset, so those 180 frames are left out of the index. Two 2025 sequences encode `+` as `%%2B`; those offsets are decoded.
- At least one extracted JPEG is not a readable image (`20231110.112257-Border36Fire-om-w-mobo-c/1699646403_+02226.jpg`). The index skips those.
- `20250801_BernardoFire_bl-n-mobo-c` and `20250804_CoolFire_bi-w-mobo-c` (both test2) contain the same offset as both `+` and `%%2B`. The plain name is kept.
- Doc v1.0 code issues fixed in our code, to fold into v1.1: `windows.py` ignored `dt_clip` and gave dt = 0 to the first real frame after padding; the CfC timespans shape; the detector data YAML needs a machine-specific path (we render a template into `$SMOKESENTRY_DATA/yolo/`); run-id examples disagree (`mnv3l-v1` vs `mnv3l`).
- `.github/CODEOWNERS` still has placeholders (@ayush-gh, ...).
- `httpx` (needed by the app tests) is only installed transitively via ultralytics; Ultralytics downloads `Arial.ttf` on first training even with plots off.
- `run_eval` checks C5 coverage against the C1 of `--data-root`; pass `--data-root` for fake runs.
- CI warns that `actions/checkout@v4` and `actions/setup-python@v5` target the deprecated Node.js 20; bump them when newer majors are available. CI does not run `scripts/smoke_test.py` (tests only).
- Smoke test does not cover: real FIgLib/D-Fire data, pretrained weights, GPU, the app page in a browser (docs/SMOKE_TEST.md "Not tested").
- Fixed in PR #26 (merge `219559b`): production DINOv2 reload via `load_encoder_run` builds the real hub backbone instead of the offline stub; the hub build can still fail without network or weights (clear error). The latency pipeline provenance records the timed temporal kind. Not yet confirmed on the real checkpoint `encoder-dinov2s-frozen-s0-20261117` (Ayush).
- The GPU machine's login and IP were removed from this file on 2026-10-27, but they are still in the pre-squash commits of PR #1 on GitHub.

## Change log
Rows marked `PR #1 · <sha>` were rebased onto main and squash-merged in PR #1; the sha is the
rebased commit, listed under the PR's Commits tab.

| Date | Author | Commit | What changed |
|---|---|---|---|
| 2026-11-24 | Naman Chheda | pending | Replay page: the default speed box is now 100 (was 10), so a fire replays in about 50 s instead of 8 min. One attribute in `smokesentry/app/static/index.html`; no server, API, metric or model change. Speed is read when a replay starts, so press Stop then Replay after changing it. |
| 2026-11-24 | Naman Chheda | pending | Replay page redesign (`smokesentry/app/static/index.html`, `app.js` only; no server, API, metric or model change; Ayush owns `smokesentry/app/`, edited at Naman's request): dark graphite design, a one-row control card, a large frame viewer with replay and view controls under it, a score panel with a threshold meter, a facts list and a legend, explicit states (loading, waiting for a run, below threshold, above threshold, alarm rule fired, server unreachable, cannot show this frame) with text and icon, a connection chip, keyboard control of the timeline (arrows, Home, End), a live region, reduced-motion support, and a stacked layout under 1180 px with the score panel first. Wording stays honest: scores are model outputs, not confirmed fires. Checked at 1280x800, 1440x900, 1728x1117, 1920x1080, 2560x1440, 1024x768 and 390x844 (no horizontal overflow, no console errors); ruff clean, `pytest -q` 313 passed, including the Node page test. Only fake data was available, so the real heatmap and detector overlays are not checked on this page: Ayush, please run it on the real demo fires. |
| 2026-11-24 | Naman Chheda | pending | Final report in LaTeX (IEEEtran, journal,compsoc): `docs/report/latex/main.tex`, `references.bib`, vector figures made by `scripts/make_report_figures.py` from the Drive runs (pipeline, probability by minute, seed scatter, alarm trade-off, cloud rates) and Mansi's two Grad-CAM images. Sections: introduction, related work (5 subsections, 38 references), method, setup, results, discussion (innovation, sustainability, prospects, limitations), lessons and technical difficulties, conclusion, CRediT, and appendices A (rubric criteria in the rubric's order, with evidence), B (tools incl. GenAI), C (artifacts). Not compiled here (no LaTeX on this machine): compile on Overleaf; a checker confirmed all citations, labels, environments and figure files resolve. Open: page count, teaching-team access to the repo and Drive, each author's CRediT line. docs/ edit under Naman's rule-1 exception. |
| 2026-11-24 | Naman Chheda | 8370787 | Cloud-tag agreement (second tagger): Naman tagged the 20 fires of `agreement_fires.csv` with `tagger.html` and the same rule. Against `data/splits/cloud_tags_v1.csv`: 17 of 20 agree (85.0%), Cohen's kappa 0.667; without the two fires whose tags were shown to Naman by mistake, 15 of 18 (83.3%), kappa 0.649. All 3 disagreements are Naman cloudy / first tagger clear, on high thin or streaky cloud (`20180614_Bridle_hp-n-mobo-c`, `20190728_FIRE_sp-n-mobo-c`, `20200812_LakeFire_dwpgm-n-mobo-c`). Recorded in `docs/report/status_report_draft.md` (3.8). The per-fire table is `cloud_agreement_20.csv` on Drive `runs/cloud/` (Naman's raw file: `cloud_tags_naman.csv`). Mansi: fill your S-9 blank with these numbers. docs/ edit under Naman's rule-1 exception. |
| 2026-11-24 | Naman Chheda | 4c67a60 | N-8: merged Mansi's S-9 v3 (detector, Grad-CAM, cloud) into `docs/report/status_report_draft.md` as 3.6 to 3.8 with her three figures (`docs/report/figures/`). Checked against the Drive runs: detector, pointing table, cloud rates, Figure 1 and 2 scores (p 1.00 at +597 s, 0.92 at -240 s) all match. Not checked: the pointing hit rates by minutes since ignition and by fire (need `pointing.csv`, not in her hand-off) and the literature claims about Alkhammash, Casas and Lostanlen. docs/ edit under Naman's rule-1 exception. |
| 2026-11-24 | Naman Chheda | 75e5da8 | N-8 first draft of the report: `docs/report/status_report_draft.md`, same structure as the Oct 28 report (summary, progress, findings, difficulties, remaining tasks, literature review, AI-use notes). Assembled from the merged tables and sections (N-3, N-4, N-5, N-7, cloud rescore, Manav's M-8, Ayush's A-11); every number checked against the Drive runs folder. Open items are marked **[TODO owner]**: Mansi's S-9 text, Naman's 20 cloud tags and kappa, Manav's laptop latency rerun, Ayush's heatmap unzip, the literature review carry-over, AI-use sentences. Also records the merges of #36 (`08fa760`), #38 (`ca5030e`) and #39 (`c7641d0`). docs/ edit under Naman's rule-1 exception. |
| 2026-11-24 | Mansi Verma | ee933f8 | CONTEXT.md only. Demo C7 is now in team Drive `runs/xai-demo-dinov2s-frozen-gradcam/` (245 items = 241 heatmaps + 4 subfolders, counts checked against the local copy), plus `runs/xai-check-dinov2s-frozen-{gradcam,gradcampp,table}/` (322, 322, 2 items). Uploaded by Mansi after Ayush gave edit access. Ayush: select the demo run in the app heatmap dropdown. Updates Next steps 7b and Mansi's row; S-9 cloud paragraph now uses Naman's Nov 24 rescore table (only the agreement/kappa blank is left). |
| 2026-11-24 | Manav Patel | 720ddc0 | M-5: schema v2 median/p95 model-forward latency (`smokesentry/encoder/latency.py`, `scripts/run_latency.md`, tests). A first CPU run on the laptop (`--machine manav-cpu`, 4 JSON files) was committed under the git-ignored `runs/`; Naman removed them in the merge (copies kept outside git) because the numbers look wrong: MobileNet about 2.5 s against 144 ms on Ayush's CPU. Base `5278a0d`. |
| 2026-11-24 | Naman Chheda | dfbad9d | Cloud rescore: ran `run_eval --rescore` on all 120 `metrics_{val,test}.json` of the Drive runs folder (75 runs) with `data/splits/cloud_tags_v1.csv` (PR #33), temporal runs with `--baseline-run` the matching encoder run. Every field except `cloud_fa_rate`, `created_utc`, `git_commit`, `eval_args` and `baseline_run` is identical to the originals (checked for all 120 files; originals kept). Also records the merges of #33 (`98fd26c`), #34 (`98a8c3c`), #30 (`64a35ee`) and #37 (`611ea10`). Results in FOR THE REPORT ("Cloud false-alarm rate"). The rescored files are only on Naman's machine (`_drive_runs/runs`); upload them to Drive `runs/` (Ayush owns it). CONTEXT.md only. |
| 2026-11-24 | Mansi Verma | b03aa0f | CONTEXT.md only. Records the PR #33 merge (98fd26c, merged by Naman after his check of all 121 tags and the encoder `cloud_fa_rate`). Updates Mansi's row, Next steps 7b (demo C7 is in Mansi's hand-off Drive folder as 6 zips, since her account is view-only on team `runs/`; Ayush unzips them into `runs/xai-demo-dinov2s-frozen-gradcam/`) and 7c (S-6 done; agreement check and 45-run rescore wait on Naman). S-9 report section now says the cloud tags are Claude-assisted and the cloud numbers are provisional until the agreement check. S-7 metadata check of all 25 entries of `docs/references.md` against Crossref and arXiv (list in the PR): authors, titles, years, volumes and pages match; three fixes proposed (issue numbers for de Venâncio 2022 and Hasani 2022, journal DOI for Hong 2024); not applied, since `docs/` needs a team OK. |
| 2026-11-24 | Naman Chheda | 7f8395c | `docs/references.md`: applied the three fixes from Mansi's metadata check (PR #37): issue (18) for de Venâncio 2022, issue (11) for Hasani 2022 and the journal DOI for Hong 2024; I re-checked all three against Crossref (volume, issue, pages match). Gu & Dao (COLM 2024) venue still to confirm on OpenReview. The review paragraphs' numbers are still unchecked. Merged #37 (`611ea10`). docs/ edit under Naman's rule-1 exception. |
| 2026-11-24 | Manav Patel | 4cd52ec | M-6 finalize: explicit `--mode proxy` one-seed comparison `mnv3l-v2` vs `dinov2s-frozen-v1` from `metrics_*.json` only; rejects `tables_val.csv`; separate val/test tables; no n=1 mean/std; docs/e1_analysis regenerated; PR #26 real DINOv2 reload validated (CPU). Formal 3×3 E1 still incomplete. |
| 2026-11-24 | Manav Patel | 88770d0 | M-6: reproducible E1/encoder analysis (`smokesentry/encoder/e1_analysis.py`, `scripts/analyze_e1.py`, `docs/e1_analysis/`, tests). Formal 3×3 E1 missing (7/9 name+seed cells; no `*-e1` on Drive). Seed-0 proxy from `encoder-mnv3l-s0-20261116` + `encoder-dinov2s-frozen-s0-20261117` metrics_val/test + `runs/latency/*.json`. Val/test separated; std omitted for n=1. Partial M-6. Base `708f51a`. |
| 2026-11-24 | Mansi Verma | c647a46 | S-6: new `data/splits/cloud_tags_v1.csv` (fire_id, split, cloudy, notes) for all 64 val + 57 test fires, from the 4-frame pre-ignition contact sheets on Drive `cloud_tagging/sheets/` (Claude-assisted tagging, disclosed in the report). 47 cloudy (23 val, 24 test); 9 tags marked "(marginal)" and 9 night scenes ("cloud cannot be judged", tagged 0) in `notes`. Rule: cloudy = low cloud, fog, a cloud bank or an overcast visible near the horizon or terrain in any of the 4 frames; thin high cloud alone = 0. `run_eval --rescore` on `encoder-dinov2s-frozen-s0-20261117` now fills `cloud_fa_rate`: val 0.3005524861878453, test 0.43729903536977494 (threshold 0.48 from val; every other metric unchanged). Same function on the clear fires gives val 0.1523, test 0.2439. Ayush/Naman: rerun `python -m smokesentry.eval.run_eval --run runs/<run_id> --split val|test --rescore` on the final runs after merge. Naman: second-tagger check on the 20 fires in Drive `cloud_tagging/agreement_fires.csv` still to do. Protected path: needs all four approvals. |
| 2026-11-24 | Manav Patel | 65cc772 | M-8: encoder report section (`docs/m8_encoder_report.md`, `docs/m8_encoder_sources.md`) and encoder slides for the talk deck. One-seed proxy metrics from `metrics_*.json` only; PR #26 reload noted; M-5 laptop CPU latency still pending. Base `a31098c`. |
| 2026-11-24 | Naman Chheda | f3634cc | N-5 decision memo: continue the temporal study (no negative-result report). Recorded in Decisions (one row) and FOR THE REPORT ("N-5 decision memo") with the evidence, what is not claimed and the open risks. Also records the merges of #31 and #32. CONTEXT.md only; no code changes. |
| 2026-11-24 | Naman Chheda | a786d4f | N-4 and N-7: new `python -m smokesentry.eval.ablations --runs-root <runs> [--out-dir <runs>/n4]` (config `configs/eval_n4.yaml`, `tests/test_ablations.py`). Seed-matched E3/E4 pairs, the main results table (healthy seeds), the kind x window grid and a bootstrap over fires of the AP gain over the single-frame run. Results are in FOR THE REPORT ("N-4 and N-7"). Run on the Drive `runs/` folder of 2026-11-24; ruff clean. |
| 2026-11-24 | Naman Chheda | cf6691a | N-3 results and collapse guard. Audited the Drive `runs/` folder (75 run dirs, 639 files; Known issues). `operating_points` now also writes `pre_alarm_frac` (share of pre-ignition frames under alarm), `val_roc_auc` and a `collapsed` flag (`collapse_min_val_auc: 0.70` in `configs/eval_n3.yaml`) and the summary has subsets `all` and `healthy`, because an always-alarm model meets every FA budget with pTTD 0 (one event per fire). N-3 results are in FOR THE REPORT ("N-3"). ruff clean, `pytest -q` 285 passed. |
| 2026-11-24 | Naman Chheda | db2c7b5 | N-3 tool: `python -m smokesentry.eval.operating_points --runs runs/<id> ... [--baseline-run runs/<encoder run>] [--out-dir runs/n3] [--score-test]` (config `configs/eval_n3.yaml`). For each run it sweeps (theta, k) with k up to 5 on `preds_val.parquet` only and picks, for each FA budget (1, 2, 3 events per camera-hour and the baseline's own val rate), the point with the lowest penalized TTD; writes `operating_points_val.csv` and a per-configuration mean/std summary. `--score-test` scores test at the val-chosen point (after results are frozen only). `tests/test_operating_points.py`. No real-data result yet: the runs live on Drive and I cannot read them from here. ruff clean. |
| 2026-11-24 | Naman Chheda | 4adb291 | Records the merges of PR #19 to #27 (this is the merger's record under rule 13a). Merge commits on main: #19 `be7cd41`, #20 `cccaccd`, #22 `5689282`, #23 `0445d05`, #25 `80bd814`, #26 `219559b`, #27 `d2e7090`, #24 `10050a1`, #21 `708f51a`. Naman approved #20, #22, #23, #25, #26, #27, #24 and #21 (the `docs/` changes in #21, #24, #27 on Naman's explicit instruction). For the conflicts he merged `main` into the PR branches (CONTEXT.md only, plus README and docs/SMOKE_TEST.md in #24): `da01d7b` (#20), `7567e55` (#23), `ffd46d4` (#25), `7547ac5` (#26), `067f8e6` (#27), `06f3d19` (#24), `59d4be2` (#21). No code changes in this commit. |
| 2026-11-23 | Mansi Verma | dec4ff4 | Merged `main` (cccaccd: PR #20 S-4/S-5/S-6, PR #19) into `mv/s1-s7-compute-references` so PR #21 is conflict-free. Only CONTEXT.md conflicted: kept main's rows and Change log, kept this branch's S-1 and S-7 rows, refreshed Mansi's row. No code changes. |
| 2026-11-22 | Mansi Verma | c17af98 | S-7: new `docs/references.md`, the APA 7 list for the report (alphabetical, 26 entries). Every `[check]` item from the status report is fixed: Casas et al. 2023 (fourth author, pages, DOI), de Venâncio et al. 2022 (volume, pages, DOI), Qiao et al. 2023 (full author list), Hong et al. 2024 (issue, arXiv link). Added the method and tool citations the report relies on (Grad-CAM, Grad-CAM++, MobileNetV3, Ultralytics YOLO11) and arXiv DOIs for conference papers. Only citation metadata was checked; whether each review paragraph matches its paper still needs a read. Everyone: cite only papers on this list; add new ones here first. |
| 2026-11-22 | Mansi Verma | 96ab189 | S-1: backup compute on Colab. `scripts/colab_setup.ipynb` now copies `index/` and `features/{encoder_id}/` from the team Drive folder to the VM disk, runs the fake-data check (`temporal.train --smoke-test`, pytest), trains one timed temporal head, writes val C5/C8 (`--tune-on-val`, never test) and saves the run back to Drive. New `docs/compute.md` (how to log in, set `SMOKESENTRY_DATA`, copy a cache, run, save; a table for measured run times, empty until a real Colab run). HPC stays a template: no one has confirmed an HPC GPU account (sprint Q4). |
| 2026-11-23 | Manav Patel | a59eb62 | M-7: record real MobileNet artifact reproduction. From Ayush shared Drive (browser session; artifacts outside git): `encoder-mnv3l-s0-20261116` + C1 `index/frames.parquet`. Command: `python -m smokesentry.eval.run_eval --run runs/encoder-mnv3l-s0-20261116 --split val --threshold 0.05 --theta 0.05 --k 1 --data-root $SMOKESENTRY_DATA --force` on `manav/m7-reproducibility` @ `e02c336` (macOS, CPU, project venv). Val F1/AP/alarm bit-identical to Ayush metrics; test with same OP also bit-identical. No model code change; no Drive files committed. Fresh-clone clause already recorded in `e02c336`. |
| 2026-11-23 | Manav Patel | e02c336 | M-7: fresh-clone reproducibility on base `cccaccd`. Disposable clone + new venv (macOS, Python 3.12.2): install PASS, fake data PASS, ruff PASS, pytest 255 PASS, `scripts/smoke_test.py` all steps PASS (~497 s). README + `docs/SMOKE_TEST.md` updated (3.11+, ruff, E1/latency pointers, fake-vs-real, DINOv2 `load_encoder_run`/`pretrained=False` caveat). Real Drive reproduction deferred (done in the following M-7 commit). No metrics invented; no model code changed. |
| 2026-11-23 | Manav Patel | 3907410 | M-2: document MobileNet collapse analysis (`docs/m2_mobilenet_collapse.md`). Evidence from C1/C3, `encoder-mnv3l-s0-20261116` metrics/preds/train_log, and `runs/tables_val.csv` mnv3l-v1 + dinov2 rows. Confirmed near-chance MobileNet ranking and zero positive tile labels; historical `encoder-mnv3l-s0-20261026` artifact missing from Drive search. No model-code changes; no Drive files committed. Base `cccaccd`. |
| 2026-11-23 | Manav Patel | b31da09 | Fix DINOv2 reload + latency metadata: `encoder_pretrained_for_reload` / `load_encoder_run` request hub DINOv2 for production configs (no silent offline stub); smoke/`pretrained=false` unchanged; MobileNetV3 still reloads with `pretrained=False`. Pipeline latency labels the actual temporal kind from the timed head (`gru`, not default `none`). `tests/test_encoder_reload.py` + latency GRU label tests. ruff + pytest 264; no local GPU/hub run. Base `cccaccd`. |
| 2026-11-23 | Mansi Verma | 380d839 | S-5 results (no code changes). Grad-CAM on `encoder-dinov2s-frozen-s0-20261117` via `explain.load_run` (verified: tile scores match its `preds_test.parquet` p_tiles to 7.8e-05 on 5 frames). (1) Demo C7: `runs/xai-demo-dinov2s-frozen-gradcam/` = 241 heatmaps for the 3 H14 demo fires (all pass `validate_heatmap`); Ayush: pick it in the app heatmap dropdown. (2) Pointing on the 309 boxed positive check frames, `runs/xai-check-dinov2s-frozen-table/pointing_table.csv`: Grad-CAM 149/309 = 0.48220064724919093 (59.38573337950332 × random), Grad-CAM++ 72/309 = 0.23300970873786409 (28.696461767276777 ×), random point 0.008119806219579667. All three run folders are on Drive `SmokeSentry/runs/` (uploaded by Mansi). Ran on CPU in the cloud workspace from the Drive copies. |
| 2026-11-23 | Mansi Verma | 55b82e7 | S-5: Grad-CAM can load the real DINOv2 encoder run without waiting for the `load_encoder_run` fix. New `smokesentry/explain/load_run.py` builds the ViT-S/14 from timm (`vit_small_patch14_dinov2`, already in requirements, no download, no torch.hub code), drops the hub-only `mask_token` and resizes the 37×37 position grid to 16×16 once with the same call dinov2 uses at run time (bicubic, scale (16 + 0.1)/37, no antialias); MobileNetV3 runs still use `load_encoder_run`. `explain.gradcam` now loads through it. New `tests/test_explain_load_run.py`: the loaded model matches a hand-written dinov2 forward (atol 1e-5) and Grad-CAM runs on the frozen backbone. Manav: `load_encoder_run` still needs its own fix for `extract_features`. |
| 2026-11-23 | Ayush Gawai | af5a470 | A-9 GPU/CPU latency (6 JSON files on Drive) and A-10/A-11 deliverables recorded: demo recording, report section on Drive, slides in `ayushgawai/smokesentry-talk` (githack). Known issues: temporal tile output, latency label. No code changes. |
| 2026-11-23 | Ayush Gawai | 17710ed | Second-encoder E2 on `mnv3l-v2` (30 runs, val only, Kaggle) added to FOR THE REPORT from `runs/sweep_manifest_mnv3l-v2.csv` on Drive. No code changes. |
| 2026-11-23 | Ayush Gawai | bbf994a | A-5 to A-9 results record (no code changes). A-5 `mnv3l-v2` val result; A-6 `dinov2s-frozen-v1` cache (306 fires) from the Nov 17 run and its val C8; A-7 E2 (30), E3 (6), E4 (6) on `dinov2s-frozen-v1` via `scripts/run_e2.py` on main `cccaccd`; A-8 detector val C8 (`det-yolo11s-dfire-figlib-s0-20261116`) and check box mAP; A-9 test C8 for 45 runs; tables generated by `eval.report_tables`. Data facts (verified Nov 16) section, Drive layout, H14 demo fires, Mansi's handoffs (check/demo and val/test frame bundles, cloud-tagging contact sheets). |
| 2026-11-23 | Ayush Gawai | 0401c2a | A-10: replay app uses the run's val-tuned alarm (theta, k) from `metrics_val.json` (timeline + WebSocket), resets on run switch, validates run id / theta / k / speed, 404s unknown frames, shows page errors; 7 new `tests/test_app.py` tests (real-shape C5/C6, nested boxes, missing files). README: real-fire replay steps, the 3 H14 demo fires, and `run_eval --split test --tune-on-val` in the quickstart (without it run_eval falls back to the config defaults). ruff clean, `pytest -q` 267 passed, `scripts/smoke_test.py --skip-pytest` passed. Supersedes draft PR #7. |
| 2026-11-22 | Naman Chheda | da01d7b | Merged `main` (be7cd41: PR #16, #17, #18, #19) into `mv/s4-s5-s6-detector-xai-cloud` so PR #20 is conflict-free. Only CONTEXT.md conflicted: kept Mansi's S-4, S-5, S-6 rows and Next steps 7, 7b, 7c, and main's other rows; did not edit the "Last updated" line. No code changes in this merge. Naman approved PR #20 at `b1d3ec8`. |
| 2026-11-22 | Mansi Verma | b1d3ec8 | S-6 follow-up: `notebooks/cloud_tagging.ipynb` passes `ruff check .` (which lints notebooks): unused imports dropped, long lines and one-line statements split. Re-run end to end on fake data. |
| 2026-11-22 | Mansi Verma | fd0d1ca | S-6: new `notebooks/cloud_tagging.ipynb` (outputs cleared). It builds one 2×2 contact sheet of 4 evenly spaced pre-ignition frames per val/test fire under `$SMOKESENTRY_DATA/cloud_tagging/`, writes a draft CSV to fill by eye, validates it (every val/test fire once, cloudy 0/1, split matches C1) and writes `data/splits/cloud_tags_v1.csv` (fire_id, split, cloudy, notes); it samples 20 fires (seed 255) for the second tagger and reports percent agreement and Cohen's kappa, and checks that `eval.false_alarms.load_cloud_tags` reads the file. Run end to end on the fake data. The CSV itself is not in this commit: tagging needs the real frames (Next steps 7c). New `tests/test_cloud_tags.py` pins the 0/1 format that `run_eval` reads. |
| 2026-11-22 | Mansi Verma | c769254 | S-5: `explain.gradcam` fixes two bugs before the redo on `mnv3l-v2`: (1) the box filter dropped every frame of any split other than check, so the 3 demo fires (test split, no boxes) got no heatmaps; it now applies only to `--split check` (`--all-frames` turns it off); (2) `--xai-run-id` with both methods wrote Grad-CAM and Grad-CAM++ into one folder, so the second `pointing.csv` overwrote the first; a given id now gets `-{method}`. It also writes `pointing_baseline.csv` (fire_id, offset_s, box_share). New `python -m smokesentry.explain.pointing_table --runs <xai runs>` builds the report table (Grad-CAM, Grad-CAM++, random; hit rate and times-random) from those CSVs only (`--smoke-test` on synthetic CSVs). New `tests/test_stitch.py`. ruff clean, pytest passes. |
| 2026-11-22 | Mansi Verma | f66edbc | S-4: `smokesentry.detector.predict` gains `--smoke-test` (yolo11n from yaml, no download, first 20 fake val frames at imgsz 320, writes C6 + detector C5 to `runs/det-smoke-test`), a `predict_frames` / `write_outputs` split so any C1 subset can be predicted and validated, and clearer usage (weights, run and split are required without `--smoke-test`). New `tests/test_detector_predict.py`: tile-overlap rule via `tile_origin` (single tile, 20-px overlap of tiles 0/1, edge-touching is not overlap, max over boxes, full-frame box), class/conf filtering, C6/C5 round trip, CLI smoke test. The p_smoke operating threshold is still tuned on val only by `run_eval --split val --tune-on-val`. ruff clean, pytest passes. |
| 2026-11-22 | Naman Chheda | 02d39c7 | Recorded the PR #16, #17 and #18 merges; refreshed the Naman and Manav rows, Current state and Next steps (adds Ayush's E1 run, Next steps 12). No code changes. |
| 2026-11-22 | Naman Chheda | adfa0c7 | PR #18 merged into main (merge commit, branch kept): M-5 latency harness `smokesentry/encoder/latency.py`, `configs/encoder/latency.yaml`, `scripts/run_latency.md`. Approved at `56e8840`; on the merged tree ruff clean, `pytest -q` 236 passed, CI green. No production numbers. |
| 2026-11-22 | Naman Chheda | 970dd0d | PR #16 merged into main (merge commit, branch kept): M-4 E1 runner `scripts/run_e1.py` with isolated `*-e1` caches. Approved at `2f2ae02`; ruff clean, `pytest -q` 220 passed, CI green. |
| 2026-11-22 | Naman Chheda | 2a0d65d | PR #17 merged into main (merge commit): AGENTS.md rule 13 and the PR #14 and #15 records. |
| 2026-11-22 | Naman Chheda | 56e8840 | Merged `main` (970dd0d: PR #16 M-4 runner, PR #17 rule 13) into `manav/m5-latency` so PR #18 is conflict-free. Only CONTEXT.md conflicted: kept Manav's M-5 row and change-log entry and main's other rows; did not edit the "Last updated" line. No code changes in this merge. |
| 2026-11-22 | Manav Patel | 20fd0f4 | M-5: reproducible latency benchmarks (`python -m smokesentry.encoder.latency`). Encoder-only mnv3l/dinov2s and full pipeline (encode 45 tiles + temporal head). Config `configs/encoder/latency.yaml` (50 warm-up / 200 timed). JSON schema v1 to `runs/latency_{machine}_{yyyymmdd}.json` (collision-safe). Smoke-test marked `production=false`; production DINOv2 fails clearly without hub/checkpoint; production pipeline requires `--temporal-run`. `scripts/run_latency.md` for Ayush GPU. tests/test_latency.py. ruff + pytest 221; smoke-test only locally — no production CPU/GPU metrics claimed. Base `0d240ec`. |
| 2026-11-22 | Manav Patel | 2f2ae02 | M-4 PR #16 review fixes: isolate E1 caches to `mnv3l-e1` / `dinov2s-frozen-e1` / `dinov2s-ft4-e1` (no `mnv3l-v2`); Windows path quoting test uses `subprocess.list2cmdline`; merge `origin/main` (CONTEXT.md only conflict; Last updated line untouched). Image-train route kept; names separate from M-3 `dinov2s-frozen-v1`. ruff + `tests/test_run_e1.py` (15) + `pytest -q` 220 + dry-run verified; no GPU/metrics. |
| 2026-11-22 | Manav Patel | 2ab2379 | M-4: `scripts/run_e1.py` + `configs/sweep.yaml` `e1` matrix (3 encoders × seeds 0–2). Dry-run prints train→extract→val eval; skips finished runs (DONE+best.pt+C4 meta+tuned metrics_val). tests/test_run_e1.py. Uses main encoder CLIs only. ruff + pytest + dry-run verified; no GPU/metrics. |
| 2026-11-22 | Naman Chheda | e87b415 | AGENTS.md / CLAUDE.md / `.cursor/rules` rule 13: CONTEXT.md conflict avoidance (edit only your own lines; new Change log rows at the top; never edit the "Last updated" line, which now points at the top Change log row; merge origin/main into your branch before asking for review, the author fixes conflicts; small PRs merged within a day). Also records the PR #14 and PR #15 merges and approval, and refreshes the Naman, Ayush and Manav rows and Next steps. Everyone: read rule 13 before your next CONTEXT.md edit. |
| 2026-11-22 | Naman Chheda | 0d240ec | PR #14 merged into main (merge commit, branch kept): M-3 DINOv2 frozen and fine-tuned encoder support, `init_backbone`, `train_head_on_cache` with tile + frame MIL loss, required `--backbone-run`, resume identity fix. Approved by Naman at `3a4dea0` after his review fixes; main merged into the PR branch (`e92dd25`, CONTEXT.md conflict only). On the merged tree: ruff clean, `pytest -q` 205 passed, CI green. No real-data result. |
| 2026-11-22 | Naman Chheda | 3bcd426 | PR #15 merged into main (merge commit): the date-dependent `test_run_e2` fix (`e09e0c7`). |
| 2026-11-22 | Naman Chheda | e92dd25 | Merged `main` (3bcd426: PR #13 sweep launcher, PR #15 date-test fix) into `manav/m3-dinov2` so PR #14 is conflict-free. Only CONTEXT.md conflicted: kept Manav's M-3 rows and main's Naman, Ayush and Mansi rows; no code changes in this merge. Naman approved PR #14 at `3a4dea0`. |
| 2026-11-22 | Manav Patel | 3a4dea0 | M-3: weak-label MIL test evidence made valid — removed artificial `max(ap0+margin, 0.85)` AP floor; asserts measured ap1>ap0+0.05, score separation, MIL grads. ruff + pytest 175 + smoke_test pass. No real-data metrics. |
| 2026-11-22 | Manav Patel | 76c94e7 | M-3 review fixes on PR #14: MIL weak-label supervision in `train_head_on_cache`, resume `cache_head="1"` identity + skip test, required `--backbone-run` outside smoke-test, revert `explain/gradcam.py` to main, `TileClassifier.make_head` + save full clf only on best. ruff + pytest 173 + smoke_test pass locally. No real-data metrics. |
| 2026-11-21 | Manav Patel | 1dc6598 | M-3: DINOv2 frozen + fine-tuned encoder support on `manav/m3-dinov2` (base main `b3aee63`). Added offline DINOv2 stub, `init_backbone`, `train_head_on_cache`, freeze/shape/reshape/C4 tests. CPU fake-data smoke verified; no real-data GPU run or quality claim. Ayush GPU handoff prepared in the PR. |
| 2026-11-22 | Naman Chheda | e09e0c7 | Fix a date-dependent test: `test_run_e2` expected run names dated 20261121, but `temporal.train` names real runs with today's UTC date, so the test (and CI) failed after UTC midnight. The test now matches any date; `run_e2.py --date` help says it only affects names shown in `--dry-run`. CONTEXT.md records the PR #13 merge and refreshes the Ayush, Manav and Mansi rows. |
| 2026-11-22 | Naman Chheda | f819674 | PR #13 merged into main (merge commit, branch kept): N-2 sweep launcher `scripts/run_e2.py` + `configs/sweep.yaml`, N-6 collapse fallbacks, `scripts/run_fallbacks.md`, AGENTS.md rule 12. Unblocks Ayush's A-7. On main: `ruff` clean; `pytest -q` 181 passed, 1 failed (the date test fixed in the next row). |
| 2026-11-21 | Naman Chheda | 8656b80 | Merged main (b3aee63, the PR #2 merge) into the PR #13 branch; only CONTEXT.md conflicted. CONTEXT.md brought up to date after the PR #2 merge (Current state, Deadlines, Who is doing what, Decisions, Known issues, Next steps). New AGENTS.md rule 12, also in CLAUDE.md and the Cursor rule: record a finished or merged feature, and anything teammates need for their own work, in CONTEXT.md. |
| 2026-11-21 | Naman Chheda | b3aee63 | PR #2 merged into main (merge commit, not a squash; branch kept): C8 diagnostics, `--rescore` / `--plots`, alarm-sweep fix, linear probe, training fixes D–G, the zero-loss-batch fix (PR #11) and `scripts/run_diagnostics.md`. Approved by Manav. On main: `ruff check .` clean, `pytest -q` 152 passed. |
| 2026-11-21 | Naman Chheda | cd3bc5d | Merged `main` (905fe88, Manav's M-1 approval record, CONTEXT.md only) into `nc/diagnostics` so PR #2 is conflict-free again. Kept both sides' CONTEXT.md content; no code changes in this merge. Manav approved PR #2 at 7ed87b3. |
| 2026-11-21 | Manav Patel | 905fe88 | M-1: record PR #2 approval after final re-check at tip `7ed87b3` (PR #11 empty-batch fix included via `2fc8d81`). Verified graph-attached empty loss, fully masked batch skip, regression tests, ruff, green CI; local pytest/smoke_test not independently re-run (no project venv). Approved PR #2; did not merge. M-2 still blocked on A-4 Drive access; M-3 waits for merge to main. |
| 2026-11-21 | Naman Chheda | 6cc8e34 | N-2 sweep launcher `scripts/run_e2.py` (+ `configs/sweep.yaml`): E2 (none T=1 plus lstm/gru/cfc x T 2/4/8), E3 (cfc +/- timespans, lstm +/- dt) and E4 (transformer vs mean vs max); per job train, predict (val), run_eval val --tune-on-val; skips finished jobs, records failures and carries on, upserts `runs/sweep_manifest.csv` (run_id, config, seed, val_ap, val_roc_auc, status); `--dry-run` prints the command list. `run_identity()` in temporal/train.py is now shared so the launcher and the trainer agree on what "the same run" means. tests/test_run_e2.py (fake data, CPU, both encoder sizes). |
| 2026-11-21 | Naman Chheda | edd3c03 | N-6 collapse fallbacks behind config flags (all off = the PR #2 recipe; an explicit all-off run is tested bit-identical to the default on fake data): balanced pre/post-ignition sampling (`balance_pre_post`), pairwise ranking loss (`rank_weight`), top-k tile-logit pooling (`image_pool=topk`, `topk`), larger offset via `labels.min_pos_offset_s`. `run_tag` is required for any non-default flag. scripts/run_fallbacks.md gives Ayush one command per flag on `mnv3l-v1`. Tests in test_windows, test_models_shapes, test_temporal_train. |
| 2026-11-21 | Naman Chheda | 7ed87b3 | Merged PR #11 (zero-loss fix) into `nc/diagnostics` (2fc8d81), then merged `main` (1fd88c8, Manav's M-1 CONTEXT.md commit) into it. The only conflict was CONTEXT.md; resolved by keeping our rows and Manav's M-1 facts. No code conflicts. |
| 2026-11-20 | Manav Patel | 1fd88c8 | M-1: document PR #2 review status. Requested changes on PR #2 until PR #11 (or equivalent) lands the temporal empty-batch detached-loss fix. Encoder/config and optional contracts diagnostics reviewed; ruff pass; CI green; local pytest not independently rerun (no project venv / system deps broken). M-2 still blocked on A-4 Drive access; M-3 waits for the corrected baseline. |
| 2026-11-19 | Naman Chheda | 1757822 | Fix zero-loss batch in `temporal/train.py`: when every row of a training batch is an early positive (`labels.min_pos_offset_s`), the empty loss term was a detached `zeros(())` and `loss.backward()` raised. Empty terms are now `logit.sum() * 0` (graph-attached), and the training loop skips such a batch with no optimizer step. `keep_rows()` helper; two regression tests in tests/test_temporal_train.py. |
| 2026-10-27 | Naman Chheda | 839838f | scripts/run_diagnostics.md: GPU-machine steps for Ayush (rescore v1 val runs, linear probe, mnv3l-v2 encoder, temporal T4 heads with temporal_input=both, val eval with plots) and where each number goes in FOR THE REPORT. |
| 2026-10-27 | Naman Chheda | 98832b5 | scripts/linear_probe.py: logistic regression on max/mean-pooled C4 features, train -> val ROC-AUC/AP (configs/probe.yaml). tests/test_diagnostics.py: hand-computed AUC/AP/always-positive F1, alarm-sweep and skip regressions, D-G. |
| 2026-10-27 | Naman Chheda | 71b926d | Training fixes (config flags): labels.min_pos_offset_s=180 drops early positives from the train loss; best.pt/early stop by val AP; temporal pos_weight_img 1.0; encoder 20 epochs, patience 6, mil.r (LSE pooling); temporal_input feats/delta/both (auto = both for T>=2). |
| 2026-10-27 | Naman Chheda | 78e38e3 | Eval diagnostics: C8 `diagnostics` (ROC-AUC, AP, F1/P/R at 0.5, always-positive F1, p_smoke summaries), `--rescore`, `--plots`; alarm sweep also tries the tuned frame threshold (cfc-T2 never-firing alarm); run_eval no longer skips when the options changed. |
| 2026-10-27 | Naman Chheda | 4170b5a | Fix CI rule-11 job: after a force-push the old tip is gone, so before..after was an invalid range; it now falls back to the commits the branch adds over the default branch. |
| 2026-10-27 | Naman Chheda | e982b9c | Added docs/data_stats.md (split counts and per-split frame stats copied exactly from FOR THE REPORT; source: the GPU machine's index/stats.json). docs/data_notes.md answers the D-0 questions and lists the HPWREN quirks. |
| 2026-10-27 | Naman Chheda | f025009 | CONTEXT.md after the rebase on main: GPU machine login/IP and absolute paths removed; main's smoke-test and Ayush's real-data entries merged; Current state rewritten; stale CI line removed; always-positive val issue logged. |
| 2026-10-27 | Naman Chheda | 2f9993c | Notebooks: ruff-clean (imports moved to the top of each cell) and outputs cleared. Pre-commit hook now blocks staged notebooks that contain outputs; `python .githooks/pre-commit --strip NB.ipynb` clears them. |
| 2026-10-26 | Ayush Gawai | PR #1 · 5325c38 | D-Fire test mAP from `smokesentry_meta.json`: overall mAP50 0.7911953026333179, smoke mAP50 0.8510541069394435. Finished 17:34 PT. |
| 2026-10-26 | Ayush Gawai | PR #1 · cf99e3e | D-Fire was on epoch 14 of 60 at 14:17 PT. The lab checkout matches this branch. mAP is still not written. |
| 2026-10-26 | Ayush Gawai | PR #1 · 87b7e5b | Status for the group: D-Fire training is in progress (17221 train / 4306 test). mAP is still not written. |
| 2026-10-26 | Ayush Gawai | PR #1 · e6bd973 | Detector train forwards a `workers` override. D-Fire is fetched from the public Hugging Face mirror because the author OneDrive link returns 403. |
| 2026-10-26 | Ayush Gawai | PR #1 · 5f02757 | Copied val metrics and pointing summaries into FOR THE REPORT. Pipeline finished 08:37 PT. Detector was skipped. |
| 2026-10-26 | Ayush Gawai | PR #1 · 78eec14 | Copied `index/stats.json` into FOR THE REPORT. MIL encoder training was running on the RTX 5080. |
| 2026-10-26 | Ayush Gawai | PR #1 · 8b84f10 | Two 2025 sequences store some offsets twice (`+` and `%%2B`). The index keeps the plain filename so frame_id stays unique. Those sequences are test2. |
| 2026-10-26 | Ayush Gawai | PR #1 · d2ac848 | The frame index skips a JPEG PIL cannot open instead of aborting. One such file is `20231110.112257-Border36Fire-om-w-mobo-c/1699646403_+02226.jpg`. |
| 2026-10-26 | Ayush Gawai | PR #1 · 3358da1 | Index accepts `%%2B` as `+` in frame names and skips the 180 offset-less frames in `20200831_FIRE_wc-n-mobo-c`. |
| 2026-10-26 | Ayush Gawai | PR #1 · 682c0ea | A download with some fires on disk continues when one tarball fails. `20250123_GilmanFire_tdllns-mobo-c.tgz` was 150 bytes and would not extract. |
| 2026-10-26 | Ayush Gawai | PR #1 · 4bc3541 | Downloader does not retry HTTP 403. VOC xmls are not public; CSV boxes are kept and the VOC walk stops after the first unreadable fire. |
| 2026-10-26 | Naman Chheda | 97657c9 | docs/SMOKE_TEST.md: clean-clone results (all steps a-j pass from a fresh GitHub clone; step k skipped), the bugs fixed, and what is not tested. |
| 2026-10-26 | Ayush Gawai | PR #1 · 14644b7 | Real-data prep on `ag/real-data`: Tar-index downloader, fire-level split (526 sequences), MIL encoder training, resume/skip for training and feature extraction, stats figures, stage notebooks. GPU jobs not started. |
| 2026-10-26 | Naman Chheda | 710db97 | Added scripts/smoke_test.py: steps a-j (ruff, pytest, fake data, encoder, temporal grid, ablations, alarm sweep, detector, Grad-CAM, app, determinism) on a temp fake root; exits non-zero on failure. |
| 2026-10-26 | Naman Chheda | 6270921 | README: fixed the fake-data FAKE variable (SMOKESENTRY_DATA is in .env, not the shell), absolute .env path, quoting, PowerShell activation note; added hook setup, CONTEXT.md, run_tag example. pytest -q now shows the pass count. |
| 2026-10-26 | Naman Chheda | 8e88933 | Fix: temporal run_id gains optional run_tag (before the seed) so E3/E4 ablations no longer overwrite the main run; warns when a run folder is reused. |
| 2026-10-26 | Naman Chheda | 99b89c0 | CONTEXT.md and AGENTS.md rule 11 with pre-commit hook + CI enforcement. |
| 2026-10-26 | Naman Chheda | 8ac7071 | AGENTS.md/CLAUDE.md/Cursor rule, CODEOWNERS (placeholders), CI, PR template, Colab notebook, HPC sbatch template, README. |
| 2026-10-26 | Naman Chheda | 9e4efb0 | FastAPI replay server (C9) with WebSocket replay and a plain HTML/JS viewer. |
| 2026-10-26 | Naman Chheda | ead5f71 | Detector (D-Fire prep, FIgLib box conversion, two-stage YOLO11s, C6) and explain (Grad-CAM, stitch C7, pointing). |
| 2026-10-26 | Naman Chheda | ed1f6e3 | Tile encoders (MobileNetV3-L, DINOv2), encoder training, C4 feature extraction + single-frame C5 baseline. |
| 2026-10-26 | Naman Chheda | 73c4682 | Temporal: causal windows, TileTemporal/aggregator/head, alarm rule, train, predict (C5). |
| 2026-10-26 | Naman Chheda | 097445a | Eval: metrics, TTD, false alarms, run_eval (C8), report tables; hand-computed 3-fire test. |
| 2026-10-26 | Naman Chheda | 6cba18a | Data: build_index (C1), preprocess, tile labels (C3), downloader skeleton, datasets, fake data, data notes. |
| 2026-10-26 | Naman Chheda | 750384d | Core: pyproject, requirements, paths, utils, tiling (C2), contract validators. |
| 2026-10-25 | Naman Chheda | 98af013 | Repo created with the system design doc. |

## Next steps
1. Everyone: `git pull` main, `git config core.hooksPath .githooks`, read this file, run `python scripts/smoke_test.py`.
2. Naman: N-8 first draft is in `docs/report/status_report_draft.md` (open items marked TODO). Next: 20 agreement tags (then agreement and kappa), merge Mansi's S-9 and Ayush's A-11 text, literature review carry-over, upload the rescored runs and N-3/N-4/N-7 tables to Drive, convert to the submission format (draft Nov 25, final Nov 30).
3. Ayush: done Nov 23 (A-5 to A-9, FOR THE REPORT "Results (Nov 23)"). Next: share the Drive folder with the team, A-11 report text (own words), A-10 demo once C7 exists.
4. Naman: commit the v1.1 design doc, then sync the repo to it (httpx, CI triggers, rule 7 wording, windows dt, CfC timespans, pTTD horizon, baseline cap, detector p_tiles, cloud_tags format, run-id format).
5. Naman: replace the CODEOWNERS placeholders with real usernames and protect `main` (PRs only, 1 approval, CI must pass).
6. Manav: M-5 follow-up in PR #36 (median/p95). Rerun the laptop CPU latency on an idle machine with a fixed thread count (`python -m smokesentry.encoder.latency --device cpu --machine manav-cpu`; the JSON now records `torch_threads`), check MobileNet is faster than DINOv2, and put the files on Drive, not in git. Then the encoder slides for Ayush's deck (Nov 28). Manav owns `smokesentry/encoder/` and `configs/encoder/`.
7. Mansi (S-4 → Ayush A-8): detector option A (D-Fire weights, no FIgLib fine-tune). On the GPU machine, for each split in val, test, check: `python -m smokesentry.detector.predict --weights runs/det-yolo11s-dfire-s0/weights/best.pt --run runs/det-yolo11s-dfire-s0 --split <split>`, then `python -m smokesentry.eval.run_eval --run runs/det-yolo11s-dfire-s0 --split val --tune-on-val` (val only; test once in A-9). Check first on CPU: `python -m smokesentry.detector.predict --smoke-test`. Upload `runs/det-yolo11s-dfire-s0/` (C6, C5, C8) to Drive and post HANDOFF H13.
7b. Mansi (S-5): done 2026-11-23. Demo C7 (241 heatmaps, 3 demo fires) is in team Drive `runs/xai-demo-dinov2s-frozen-gradcam/` (uploaded by Mansi on Nov 24 after Ayush gave edit access; Ayush: select it in the app heatmap dropdown); the three `xai-check-dinov2s-frozen-*` folders are in `runs/` too; pointing table in `runs/xai-check-dinov2s-frozen-table/`. To redo on any machine: `python -m smokesentry.explain.gradcam --encoder-run runs/encoder-dinov2s-frozen-s0-20261117 --split check --positives-only --xai-run-id xai-check-dinov2s-frozen`, then `python -m smokesentry.explain.pointing_table --runs runs/xai-check-dinov2s-frozen-gradcam runs/xai-check-dinov2s-frozen-gradcampp --out runs/xai-check-dinov2s-frozen-table` (CPU, about 10 s per frame per method).
7c. Mansi (S-6): done. PR #33 merged (98fd26c): `data/splits/cloud_tags_v1.csv`, 121 fires, 47 cloudy (23 val, 24 test), Claude-assisted tags. Naman checked it and recomputed the encoder `cloud_fa_rate` (val 0.3005524861878453, test 0.43729903536977494; match). Waiting on Naman: (1) tag the 20 fires in `agreement_fires.csv` with `tagger.html` ("Naman" mode, sent to him without Mansi's tags) and send `cloud_tags_naman.csv`; Mansi then reports percent agreement and Cohen's kappa; (2) `run_eval --rescore` on the 45 runs, then send the table. Until (1) is in, the report calls the cloud false-alarm numbers provisional.
8. All: status report by Wed Oct 28, 4:59 pm PT; every number from a C8 file or `docs/data_stats.md`.
9. A-7 is done on `dinov2s-frozen-v1` (`runs/sweep_manifest.csv`, 42 runs). Naman (N-3, N-4, N-7): download `SmokeSentry/runs/` from Drive; every run has `preds_val.parquet`, `preds_test.parquet`, `metrics_val.json`, `metrics_test.json`, `alarm_sweep_val.csv`; the baseline run for the FA cap is `encoder-dinov2s-frozen-s0-20261117`.
10. Naman (N-5): decided in principle: a working model exists (frozen DINOv2, val AP 0.876), so we continue the temporal study and do not write the negative-result report. Record the memo with the numbers from `metrics_val.json`.
11. DINOv2 frozen is done (`encoder-dinov2s-frozen-s0-20261117`, cache `SmokeSentry/features/dinov2s-frozen-v1/` on Drive, D = 384). Manav: M-2/M-6 can start from Drive; first fix `load_encoder_run` for DINOv2 (Known issues), which Mansi's DINOv2 Grad-CAM also needs.
12. E1 (`scripts/run_e1.py`) was not run (cut line items 4 and 6); the E1 comparison is `mnv3l-v2` vs `dinov2s-frozen-v1`, seed 0 each, from their `metrics_*.json`.

13. Mansi (S-5, S-6; Drive `SmokeSentry/`): `runs/encoder-mnv3l-s0-20261116/` (H9, `mnv3l-v2`) and `runs/encoder-dinov2s-frozen-s0-20261117/` (the working encoder; needs the loader fix first); `frames/check-demo-frames.zip` (9 check + 3 demo fires, `index/`, `raw/figlib_labels/csv/`; unzip into `$SMOKESENTRY_DATA`); `frames/valtest-preignition-frames.zip` (4744 pre-ignition frames of the 121 val/test fires); `cloud_tagging/` holds the 121 contact sheets, the empty draft CSV and `agreement_fires.csv`, built by cells 1, 3, 5 and 10 of `notebooks/cloud_tagging.ipynb` (nothing tagged). Detector run: `runs/det-yolo11s-dfire-figlib-s0-20261116/` (C6 + C5 for val/test/check, val and test C8, `check_box_map.json`).

## How to run
```bash
pip install -r requirements.txt && pip install -e .   # in a Python 3.11 venv (README "Setup")
git config core.hooksPath .githooks                    # enable the rule-11 commit check
python scripts/smoke_test.py                           # end-to-end check on temporary fake data
```
Data lives in `SMOKESENTRY_DATA` (set in `.env`, absolute path; fake data in `<that>/fake`).
Run artifacts (checkpoints, C5–C8) go to `runs/{run_id}/` in the repo folder, git-ignored; share
checkpoints via the team Drive folder `SmokeSentry/checkpoints/{run_id}/`.

Real-data runs: GPU machine (Ayush's workstation; ask Ayush for access), Windows, RTX 5080 Laptop
16 GB, Python 3.12. Its data root holds the real index and features; runs stay in that checkout's `runs/`.
Re-running a finished training/extract/detector step is a no-op (`DONE`, existing npz, or
`TRAIN_DONE`). Pass `--force` to redo it.

## FOR THE REPORT
Numbers below are copied from script output or from `runs/*/metrics_*.json` / `index/stats.json`.
Cells that say "not run" have no file yet. Do not replace them from memory.

**How the split was made.** We split by fire, not by frame: the camera suffix is stripped so every view of one fire shares a split, monochrome cameras (name ending in -m) are omitted, the fires that have public HPWREN-BB boxes (and their other cameras) are the check set and are never trained on, sequences from 2022 onward are test2 and are never trained or tuned on, and each remaining 2016-2021 fire is assigned by SHA-256 of its fire key with seed 255 into train, val, or test at 60/20/20.

**Sequences per split** (`python -m smokesentry.data.make_split`, 2026-10-26, 526 folders on the Tar index):

| split | sequences |
|---|---|
| train | 177 |
| val | 64 |
| test | 57 |
| check | 9 |
| test2 | 193 |
| omitted | 26 |

**Frames** from `index/stats.json` on the GPU machine (Ayush's workstation; ask Ayush for access) (2026-10-26). 524 fires had at least one indexed frame. One train sequence (`20200831_FIRE_wc-n-mobo-c`) had no usable filenames, and one test2 tarball (`20250123_GilmanFire_tdllns-mobo-c`) was 150 bytes, so those two sequences from the table above are absent here.

| split | fires | frames | positive frames | positive share | fires with missing frames |
|---|---|---|---|---|---|
| train | 176 | 13777 | 6946 | 0.5041736227045075 | 47 |
| val | 64 | 5116 | 2576 | 0.5035183737294762 | 10 |
| test | 57 | 4488 | 2284 | 0.5089126559714795 | 15 |
| check | 9 | 609 | 309 | 0.5073891625615764 | 3 |
| test2 | 192 | 15440 | 7846 | 0.508160621761658 | 15 |
| omitted | 26 | 2017 | 1040 | 0.5156172533465543 | 8 |

Overall: 41447 frames, positive share 0.5066952976089946, 98 fires with at least one missing frame. Figures: `index/figures/frames_per_split.png` and `index/figures/missing_frames.png` on the GPU machine (Ayush's workstation; ask Ayush for access).

**Encoder baseline on val** (`runs/encoder-mnv3l-s0-20261026/metrics_val.json`). Early stop at epoch 6; best val F1 was epoch 2. F1 0.6569224522939505, precision 0.5042592977353002, recall 0.9421583850931677, accuracy 0.5044956997654417, threshold 0.05, TTD 0.09470899470899471 min, 1 fire missed. Alarm: theta 0.3, k 1, mean TTD 3.426944444444444 min, pttd 5.712239583333334 min, detect rate 2 min 0.734375, 5 min 0.78125, 264 false-alarm events, 6.194517226545697 per camera-hour.

**Temporal comparison on val** (each `metrics_val.json`, 64 fires, 5116 frames). The grouped table is `runs/tables_val.md`.

| run | F1 | precision | recall | threshold | TTD min | alarm mean TTD min | detect 2 min | FA / camera-hour |
|---|---|---|---|---|---|---|---|---|
| none T1 | 0.6703983337672481 | 0.5043086564825695 | 0.999611801242236 | 0.82 | 0.0 | 0.0 | 1.0 | 1.50170114582926 |
| lstm T2 | 0.6709256844850066 | 0.5051040439733019 | 0.9988354037267081 | 0.75 | 0.0 | 0.0 | 1.0 | 1.50170114582926 |
| gru T2 | 0.670225231089702 | 0.5042115572967679 | 0.9992236024844721 | 0.87 | 0.0 | 0.0 | 1.0 | 1.50170114582926 |
| cfc T2 | 0.6697867914716589 | 0.5035183737294762 | 1.0 | 0.05 | 0.0 | null | 0.0 | 0.0 |
| cfc T4 | 0.6697867914716589 | 0.5035183737294762 | 1.0 | 0.05 | 0.0 | 18.833333333333332 | 0.015625 | 0.3284971256501506 |

D-Fire test mAP@50 (`runs/det-yolo11s-dfire-s0/smokesentry_meta.json`, `val_test`, finished 17:34 PT, 60 epochs, `batch=16`, `workers=0`, imgsz 640): overall 0.7911953026333179, smoke class 0.8510541069394435. Overall precision 0.7832188283361232, recall 0.729899531053742, mAP50-95 0.4602616501712637. Smoke precision 0.8313119877731784, recall 0.7975381925422667, mAP50-95 0.5341406325679967. Fire mAP50 0.7313364983271924. On disk: 17221 train images and 4306 test images, from Hugging Face `hanvithSai/gavin-dfire-raw` because the author OneDrive link returns 403.

**Grad-CAM** on the 309 boxed positive check frames. Grad-CAM hit rate 0.032362459546925564 (random baseline 0.00811980621957972), heatmaps in `runs/xai-gradcam-mnv3l-s0-20261026/heatmaps`. Grad-CAM++ hit rate 0.025889967637540454 (same baseline), heatmaps in `runs/xai-gradcampp-mnv3l-s0-20261026/heatmaps`.

**Difficulties hit so far**
- The Tar index and the label indexes use unquoted `href=` links, so the original folder crawler lists nothing. Label directories return 403 unless the URL ends in `index.html`.
- Public boxes are 9 CSV files, all from 2016. There are no masks, so the encoder has to be MIL. The VOC xml files return 403.
- D-Fire's OneDrive link returns 403 without a Microsoft login. Training used the Hugging Face mirror. Test mAP is in `smokesentry_meta.json`.

**Results (Nov 23)**. Val selects everything; test was scored once per run with the val-tuned threshold and (theta, k). Temporal runs cap the alarm FA rate at `encoder-dinov2s-frozen-s0-20261117` (theta 0.5, k 1). Collapsed seeds are included in the means (Known issues).

**val: temporal heads on `dinov2s-frozen-v1`** (generated from `runs/tables_val.csv`, mean ± std over seeds 0-2)

| config | runs | ROC-AUC | AP | F1 (val-tuned thr) | alarm pTTD min | detect 5 min | FA events | FA / cam-h |
|---|---|---|---|---|---|---|---|---|
| cfc-T2 | 3 | 0.754 ± 0.146 | 0.779 ± 0.177 | 0.732 ± 0.054 | 3.619 ± 3.207 | 0.812 ± 0.163 | 108.333 ± 39.804 | 2.542 ± 0.934 |
| cfc-T4 | 3 | 0.549 ± 0.008 | 0.546 ± 0.009 | 0.670 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 64.000 ± 0.000 | 1.502 ± 0.000 |
| cfc-T8 | 3 | 0.651 ± 0.177 | 0.658 ± 0.200 | 0.714 ± 0.076 | 2.422 ± 4.195 | 0.891 ± 0.189 | 64.000 ± 0.000 | 1.502 ± 0.000 |
| cfc-T8-nots | 3 | 0.649 ± 0.167 | 0.671 ± 0.189 | 0.708 ± 0.065 | 2.691 ± 4.660 | 0.870 ± 0.226 | 56.667 ± 12.702 | 1.330 ± 0.298 |
| gru-T2 | 3 | 0.837 ± 0.008 | 0.876 ± 0.007 | 0.760 ± 0.009 | 5.376 ± 0.789 | 0.719 ± 0.041 | 134.000 ± 12.490 | 3.144 ± 0.293 |
| gru-T4 | 3 | 0.846 ± 0.004 | 0.889 ± 0.001 | 0.781 ± 0.003 | 5.993 ± 1.229 | 0.688 ± 0.054 | 110.333 ± 31.134 | 2.589 ± 0.731 |
| gru-T8 | 3 | 0.866 ± 0.005 | 0.897 ± 0.003 | 0.794 ± 0.007 | 5.309 ± 1.302 | 0.698 ± 0.039 | 75.333 ± 23.861 | 1.768 ± 0.560 |
| gru-T8-max | 3 | 0.870 ± 0.010 | 0.902 ± 0.005 | 0.799 ± 0.006 | 3.224 ± 2.015 | 0.828 ± 0.109 | 106.000 ± 35.369 | 2.487 ± 0.830 |
| gru-T8-mean | 3 | 0.642 ± 0.136 | 0.638 ± 0.153 | 0.689 ± 0.032 | 1.284 ± 2.224 | 0.911 ± 0.153 | 86.000 ± 38.105 | 2.018 ± 0.894 |
| lstm-T2 | 3 | 0.838 ± 0.010 | 0.879 ± 0.008 | 0.764 ± 0.010 | 5.887 ± 0.715 | 0.672 ± 0.031 | 134.333 ± 5.508 | 3.152 ± 0.129 |
| lstm-T4 | 3 | 0.849 ± 0.005 | 0.884 ± 0.004 | 0.773 ± 0.010 | 4.608 ± 1.745 | 0.766 ± 0.083 | 111.333 ± 14.224 | 2.612 ± 0.334 |
| lstm-T8 | 3 | 0.865 ± 0.004 | 0.895 ± 0.002 | 0.783 ± 0.009 | 7.199 ± 0.434 | 0.599 ± 0.018 | 59.333 ± 8.963 | 1.392 ± 0.210 |
| lstm-T8-nodt | 3 | 0.654 ± 0.186 | 0.666 ± 0.207 | 0.714 ± 0.077 | 1.889 ± 3.271 | 0.901 ± 0.171 | 63.667 ± 0.577 | 1.494 ± 0.014 |
| none-T1 | 3 | 0.727 ± 0.191 | 0.754 ± 0.215 | 0.729 ± 0.053 | 3.724 ± 3.246 | 0.797 ± 0.177 | 114.667 ± 44.163 | 2.691 ± 1.036 |

**val: single-frame models** (each run's `metrics_val.json`)

| run | ROC-AUC | AP | F1 (val-tuned thr) | alarm pTTD min | detect 5 min | FA events | FA / cam-h |
|---|---|---|---|---|---|---|---|
| encoder-dinov2s-frozen-s0-20261117 | 0.839 | 0.876 | 0.765 | 3.121 | 0.859 | 203.000 | 4.763 |
| encoder-mnv3l-s0-20261116 | 0.557 | 0.543 | 0.670 | 0.734 | 0.969 | 110.000 | 2.581 |
| det-yolo11s-dfire-figlib-s0-20261116 | 0.734 | 0.761 | 0.671 | 9.182 | 0.609 | 105.000 | 2.464 |

**test: temporal heads on `dinov2s-frozen-v1`** (generated from `runs/tables_test.csv`, mean ± std over seeds 0-2)

| config | runs | ROC-AUC | AP | F1 (val-tuned thr) | alarm pTTD min | detect 5 min | FA events | FA / cam-h |
|---|---|---|---|---|---|---|---|---|
| cfc-T2 | 3 | 0.661 ± 0.096 | 0.693 ± 0.130 | 0.648 ± 0.024 | 3.824 ± 3.343 | 0.819 ± 0.157 | 84.667 ± 24.826 | 2.274 ± 0.667 |
| cfc-T4 | 3 | 0.526 ± 0.011 | 0.527 ± 0.007 | 0.675 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 57.000 ± 0.000 | 1.531 ± 0.000 |
| cfc-T8 | 3 | 0.596 ± 0.124 | 0.605 ± 0.132 | 0.674 ± 0.000 | 1.982 ± 3.433 | 0.883 ± 0.203 | 58.000 ± 1.732 | 1.558 ± 0.047 |
| cfc-T8-nots | 3 | 0.596 ± 0.124 | 0.614 ± 0.148 | 0.672 ± 0.004 | 2.456 ± 4.253 | 0.877 ± 0.213 | 57.333 ± 0.577 | 1.540 ± 0.016 |
| gru-T2 | 3 | 0.721 ± 0.007 | 0.770 ± 0.012 | 0.661 ± 0.006 | 6.174 ± 0.121 | 0.690 ± 0.027 | 135.333 ± 12.702 | 3.634 ± 0.341 |
| gru-T4 | 3 | 0.733 ± 0.006 | 0.782 ± 0.007 | 0.664 ± 0.013 | 6.846 ± 1.292 | 0.632 ± 0.098 | 95.667 ± 23.861 | 2.569 ± 0.641 |
| gru-T8 | 3 | 0.759 ± 0.011 | 0.795 ± 0.009 | 0.697 ± 0.013 | 5.776 ± 1.327 | 0.702 ± 0.030 | 76.000 ± 22.605 | 2.041 ± 0.607 |
| gru-T8-max | 3 | 0.759 ± 0.011 | 0.794 ± 0.019 | 0.691 ± 0.007 | 3.519 ± 2.318 | 0.813 ± 0.071 | 108.000 ± 4.359 | 2.900 ± 0.117 |
| gru-T8-mean | 3 | 0.590 ± 0.097 | 0.581 ± 0.080 | 0.680 ± 0.010 | 0.824 ± 1.427 | 0.947 ± 0.091 | 74.667 ± 30.600 | 2.005 ± 0.822 |
| lstm-T2 | 3 | 0.721 ± 0.008 | 0.773 ± 0.008 | 0.656 ± 0.007 | 6.349 ± 0.259 | 0.684 ± 0.018 | 131.000 ± 32.140 | 3.518 ± 0.863 |
| lstm-T4 | 3 | 0.740 ± 0.010 | 0.790 ± 0.006 | 0.671 ± 0.008 | 4.911 ± 2.132 | 0.766 ± 0.114 | 109.000 ± 21.000 | 2.927 ± 0.564 |
| lstm-T8 | 3 | 0.764 ± 0.004 | 0.795 ± 0.004 | 0.674 ± 0.005 | 7.817 ± 0.463 | 0.596 ± 0.000 | 75.667 ± 4.041 | 2.032 ± 0.109 |
| lstm-T8-nodt | 3 | 0.603 ± 0.125 | 0.612 ± 0.148 | 0.683 ± 0.015 | 2.333 ± 4.040 | 0.883 ± 0.203 | 65.667 ± 15.011 | 1.763 ± 0.403 |
| none-T1 | 3 | 0.640 ± 0.131 | 0.678 ± 0.157 | 0.649 ± 0.023 | 4.292 ± 3.789 | 0.778 ± 0.196 | 109.333 ± 47.290 | 2.936 ± 1.270 |

**test: single-frame models** (each run's `metrics_test.json`)

| run | ROC-AUC | AP | F1 (val-tuned thr) | alarm pTTD min | detect 5 min | FA events | FA / cam-h |
|---|---|---|---|---|---|---|---|
| encoder-dinov2s-frozen-s0-20261117 | 0.724 | 0.762 | 0.670 | 4.560 | 0.789 | 181.000 | 4.861 |
| encoder-mnv3l-s0-20261116 | 0.493 | 0.504 | 0.672 | 0.018 | 1.000 | 74.000 | 1.987 |
| det-yolo11s-dfire-figlib-s0-20261116 | 0.646 | 0.690 | 0.553 | 12.298 | 0.509 | 79.000 | 2.122 |

D-Fire detector box mAP on the 9 check fires (`runs/det-yolo11s-dfire-figlib-s0-20261116/check_box_map.json`, 609 frames, D-Fire weights, no FIgLib training): mAP50 0.2601835513657589, mAP50-95 0.06568873724288532, precision 0.36056343618715064, recall 0.33980582524271846.

**Second encoder: E2 on `mnv3l-v2`, val only** (30 runs on Kaggle 2x T4, `scripts/run_e2.py` from main `cccaccd`, baseline `encoder-mnv3l-s0-20261116`; generated from `runs/sweep_manifest_mnv3l-v2.csv` on Drive, mean ± std over seeds 0-2). No run reaches the working bar: the weak encoder, not the temporal head, limits these runs. Not scored on test.

| config | runs | val AP | val ROC-AUC |
|---|---|---|---|
| cfc T2 | 3.0 | 0.524 ± 0.006 | 0.537 ± 0.001 |
| cfc T4 | 3.0 | 0.523 ± 0.017 | 0.522 ± 0.025 |
| cfc T8 | 3.0 | 0.529 ± 0.009 | 0.526 ± 0.016 |
| gru T2 | 3.0 | 0.554 ± 0.011 | 0.562 ± 0.001 |
| gru T4 | 3.0 | 0.547 ± 0.013 | 0.550 ± 0.017 |
| gru T8 | 3.0 | 0.585 ± 0.007 | 0.612 ± 0.012 |
| lstm T2 | 3.0 | 0.529 ± 0.005 | 0.531 ± 0.011 |
| lstm T4 | 3.0 | 0.545 ± 0.004 | 0.555 ± 0.008 |
| lstm T8 | 3.0 | 0.584 ± 0.011 | 0.605 ± 0.007 |
| none T1 | 3.0 | 0.534 ± 0.015 | 0.539 ± 0.017 |

**Latency (A-9, Nov 23)** (`runs/latency/latency_ayush-ws-{cuda,cpu}_20261124*.json` on Drive; `python -m smokesentry.encoder.latency`, 50 warm-up / 200 timed, one frame = 45 tiles, forward pass only; RTX 5080 Laptop GPU and Intel Core Ultra 9 275HX CPU, commit `cccaccd`). Mean ± sd ms per frame:

| model | GPU | CPU |
|---|---|---|
| MobileNetV3-Large encoder | 9.630582261085511 ± 0.99 | 143.83158350246958 ± 20.52 |
| DINOv2 ViT-S/14 encoder | 50.62651704788208 ± 2.04 | 872.206147502875 ± 47.02 |
| DINOv2 + GRU T8 head + transformer (`temporal-gru-dinov2s-frozen-v1-T8-s0-20261123`) | 51.41511972427368 ± 1.55 | 880.8458699972834 ± 48.48 |

**A-10 / A-11 deliverables (Nov 23).** Replay checked on the 3 demo fires from the real files (80/81/80 frames, 45 tile scores, detector boxes, val-tuned theta 0.3 k 1); backup recording `demo/smokesentry_demo_backup.mp4` (52 s) and screenshots on Drive. Ayush's report section: Drive `report/A-11_ayush_data_evaluation_app.{md,docx}`. Ayush's slides (team HTML format): repo `ayushgawai/smokesentry-talk`, https://raw.githack.com/ayushgawai/smokesentry-talk/main/deck.html (presenter view `presenter.html`, script and Q&A in `talk.js`); Mansi adds the other parts there.

**Data facts (verified Nov 16, A-1)** (`runs/sprint-audit-20261116/data_facts.json` on the workstation, C1 and C3 validators). 524 indexed sequences, 41447 frames, positive share 0.5066952976089946; per split identical to the frames table above. The split CSV lists 526 sequences (177 train, 193 test2); `20200831_FIRE_wc-n-mobo-c` has no offset-bearing filenames and `20250123_GilmanFire_tdllns-mobo-c` is a 150-byte archive, so 524 are usable. The 9 check sequences and 609 check frames are confirmed. All 524 `mnv3l-v1` C4 files match C1 frame ids, offsets and labels.

**Cloud false-alarm rate (Nov 24, provisional).** `cloud_fa_rate` = share of pre-ignition frames of the 47 cloudy fires (tags in `data/splits/cloud_tags_v1.csv`, Claude-assisted, 23 val + 24 test) whose p_smoke is at or above the run's val-tuned frame threshold; 'clear' is the same rate on the other 74 fires. Healthy runs only, mean ± std over seeds, from `runs/*/metrics_*.json` and `preds_*.parquet`. Per run: `cloud_fpr_per_run.csv` (Naman's machine, `_drive_runs/rescore/`).

| config | healthy runs | val cloudy | val clear | test cloudy | test clear |
|---|---|---|---|---|---|
| encoder-dinov2s-frozen | 1 | 0.301 | 0.152 | 0.437 | 0.244 |
| gru-T8-max | 3 | 0.149 ± 0.049 | 0.086 ± 0.009 | 0.353 ± 0.046 | 0.232 ± 0.017 |
| gru-T8 | 3 | 0.198 ± 0.009 | 0.134 ± 0.006 | 0.353 ± 0.028 | 0.280 ± 0.021 |
| lstm-T8 | 3 | 0.115 ± 0.027 | 0.080 ± 0.007 | 0.255 ± 0.041 | 0.179 ± 0.012 |
| lstm-T4 | 3 | 0.199 ± 0.090 | 0.136 ± 0.061 | 0.364 ± 0.129 | 0.238 ± 0.092 |
| gru-T4 | 3 | 0.136 ± 0.026 | 0.096 ± 0.024 | 0.334 ± 0.073 | 0.229 ± 0.035 |
| none-T1 | 2 | 0.179 ± 0.058 | 0.143 ± 0.035 | 0.366 ± 0.066 | 0.243 ± 0.073 |
| det-yolo11s-dfire-figlib | 1 | 0.192 | 0.213 | 0.235 | 0.264 |

Reading: every DINOv2-based model fires more on cloudy lead-ins than on clear ones (single-frame encoder 0.437 against 0.244 on test, about 1.8 times); the temporal heads are lower on both, with the same gap (GRU T8 with the max aggregator 0.353 against 0.232; LSTM T8 0.255 against 0.179). The detector does not show the gap (0.235 against 0.264). Test rates are higher than val rates for every model. This is a frame-level rate at each model's own threshold, not alarm events, and the thresholds differ between models, so compare the cloudy/clear ratio within a model, not the levels across models. Provisional until the independent 20-fire agreement check (Naman) is in: the tags are model-assisted.

**N-5 decision memo (Nov 24): continue, do not write the negative-result report.** Question: does the temporal study have a result worth reporting, or should the report say the encoder carries everything? Sources are the Drive `runs/` folder of 2026-11-24 (`metrics_{val,test}.json`, all recomputed from `preds_*.parquet`) and the N-3/N-4/N-7 tables above.

Evidence for continuing:
1. The single-frame DINOv2 encoder works: val AP 0.876, ROC-AUC 0.839, F1 0.765 against 0.670 for always-positive (the sprint working bar). On test it is AP 0.762, ROC-AUC 0.724.
2. A window helps. GRU T8, GRU T8 with the max aggregator and LSTM T8 reach test AP 0.794 to 0.795 (3 healthy seeds each), about +0.033 over the single-frame run; the 95% CI over fires excludes zero (+0.004 to +0.060). T4 and the T=1 head do not, so the window is the cause.
3. The alarm is earlier at the same cost. With (theta, k) chosen on val under the single-frame baseline's FA cap, GRU T8 with the max aggregator alarms 3.5 min after ignition on test, against 6.7 min for the single-frame encoder, with 2.90 against 4.38 false-alarm events per camera-hour.

What is not supported, and the report must say so:
- MobileNetV3 collapsed (val AP 0.54), and E1 with three encoders was not run; the encoder comparison is one seed each of `mnv3l-v2` and `dinov2s-frozen-v1` (M-6 proxy).
- CfC (the liquid model) collapsed in 8 of 12 DINOv2 runs and in no case beat GRU or LSTM; there is no evidence that CfC helps.
- E3 and E4 are weak evidence: 3 seeds, many collapsed. Only two things are shown: dt stabilises LSTM training, and the mean aggregator is unstable.
- Every model drops from val to test (GRU T8 AP 0.897 to 0.795); test has 57 fires. False alarms per camera-hour are higher on test than val.
- Alarm metrics alone mislead: an always-alarm model scores pTTD 0. The alarm stays on for 39% (val) and 53% (test) of the pre-ignition frames at the chosen point.
- No claim about cloud false alarms yet: tags exist (PR #33, not merged) but `cloud_fa_rate` is still null; rescore with `run_eval --rescore` after the merge.

Why not the negative-result report: the plan's reason to switch was a model that does not clear the bar. This one does, and the temporal gain is measurable, if modest. The honest framing is a modest, uncertain gain from a window of frames, a null result for CfC, and an encoder-limited system.

Risks and owners: (a) selection on val with 3 seeds is noisy (Naman, say so in the report); (b) Ayush to confirm #26 on the real DINOv2 checkpoint; (c) cloud FA rate after #33 (Mansi, then Naman rescoring); (d) the report draft is due Wed Nov 25 (Naman N-8).

**N-4 and N-7 (Nov 24).** Tool: `python -m smokesentry.eval.ablations --runs-root <runs>`; every table, the per-seed pairs and the grid are in `n4/*.md` and `*.csv` (on Naman's machine; upload to Drive `runs/n4/`). A run is collapsed when its val ROC-AUC is below 0.70 (constant output); means are over healthy seeds and the counts are shown.

Main table (test numbers at the operating points fixed on val in A-9):

| model | runs | healthy | val_ap | val_auc | test_ap | test_auc | test_f1_val_thr | test_alarm_pttd_min | test_detect_5min | test_fa_per_camera_hour |
|---|---|---|---|---|---|---|---|---|---|---|
| encoder-dinov2s-frozen | 1 | 1 | 0.876 | 0.839 | 0.762 | 0.724 | 0.670 | 4.56 | 0.79 | 4.86 |
| det-yolo11s-dfire-figlib | 1 | 1 | 0.761 | 0.734 | 0.690 | 0.646 | 0.553 | 12.30 | 0.51 | 2.12 |
| none-T1 | 3 | 2 | 0.877 ± 0.007 | 0.836 ± 0.012 | 0.769 ± 0.003 | 0.715 ± 0.000 | 0.636 ± 0.007 | 6.44 ± 1.04 | 0.67 ± 0.05 | 3.64 ± 0.51 |
| gru-T8-max | 3 | 3 | 0.902 ± 0.005 | 0.870 ± 0.010 | 0.794 ± 0.019 | 0.759 ± 0.011 | 0.691 ± 0.007 | 3.52 ± 2.32 | 0.81 ± 0.07 | 2.90 ± 0.12 |
| gru-T8 | 3 | 3 | 0.897 ± 0.003 | 0.866 ± 0.005 | 0.795 ± 0.009 | 0.759 ± 0.011 | 0.697 ± 0.013 | 5.78 ± 1.33 | 0.70 ± 0.03 | 2.04 ± 0.61 |
| lstm-T8 | 3 | 3 | 0.895 ± 0.002 | 0.865 ± 0.004 | 0.795 ± 0.004 | 0.764 ± 0.004 | 0.674 ± 0.005 | 7.82 ± 0.46 | 0.60 ± 0.00 | 2.03 ± 0.11 |
| lstm-T4 | 3 | 3 | 0.884 ± 0.004 | 0.849 ± 0.005 | 0.790 ± 0.006 | 0.740 ± 0.010 | 0.671 ± 0.008 | 4.91 ± 2.13 | 0.77 ± 0.11 | 2.93 ± 0.56 |
| gru-T4 | 3 | 3 | 0.889 ± 0.001 | 0.846 ± 0.004 | 0.782 ± 0.007 | 0.733 ± 0.006 | 0.664 ± 0.013 | 6.85 ± 1.29 | 0.63 ± 0.10 | 2.57 ± 0.64 |
| gru-T2 | 3 | 3 | 0.876 ± 0.007 | 0.837 ± 0.008 | 0.770 ± 0.012 | 0.721 ± 0.007 | 0.661 ± 0.006 | 6.17 ± 0.12 | 0.69 ± 0.03 | 3.63 ± 0.34 |
| lstm-T2 | 3 | 3 | 0.879 ± 0.008 | 0.838 ± 0.010 | 0.773 ± 0.008 | 0.721 ± 0.008 | 0.656 ± 0.007 | 6.35 ± 0.26 | 0.68 ± 0.02 | 3.52 ± 0.86 |
| cfc-T2 | 3 | 2 | 0.881 ± 0.000 | 0.838 ± 0.001 | 0.768 ± 0.011 | 0.716 ± 0.007 | 0.635 ± 0.011 | 5.74 ± 0.65 | 0.73 ± 0.01 | 2.65 ± 0.25 |
| cfc-T8 | 3 | 1 | 0.889 | 0.855 | 0.758 | 0.739 | 0.674 | 5.95 | 0.65 | 1.61 |

Single-frame comparison on test (AP of the temporal head minus AP of the single-frame DINOv2 run; healthy seeds; 2000 bootstrap resamples of the 57 test fires):

| split | config | healthy_seeds | d_ap | ci_low | ci_high | ci_excludes_zero |
|---|---|---|---|---|---|---|
| test | gru-T8-max | 3 | 0.032 | 0.007 | 0.056 | True |
| test | gru-T8 | 3 | 0.033 | 0.004 | 0.059 | True |
| test | lstm-T8 | 3 | 0.033 | 0.005 | 0.060 | True |
| test | lstm-T4 | 3 | 0.027 | -0.002 | 0.053 | False |
| test | gru-T4 | 3 | 0.020 | -0.008 | 0.044 | False |
| test | none-T1 | 2 | 0.006 | -0.022 | 0.027 | False |

E3 and E4 pairs (variant minus reference, same seed; 'collapsed' counts the 3 seeds):

| pair | reference | variant | seeds | ref_collapsed | var_collapsed | both_healthy | d_val_ap_both_healthy | d_test_ap_both_healthy | d_val_ap_all_seeds |
|---|---|---|---|---|---|---|---|---|---|
| E3 CfC without timespans | cfc-T8 | cfc-T8-nots | 3 | 2 | 2 | 0 | — | — | 0.013 |
| E3 LSTM without the dt feature | lstm-T8 | lstm-T8-nodt | 3 | 0 | 2 | 1 | 0.007 | -0.015 | -0.229 |
| E4 mean aggregator | gru-T8 | gru-T8-mean | 3 | 0 | 2 | 1 | -0.088 | -0.130 | -0.260 |
| E4 max aggregator | gru-T8 | gru-T8-max | 3 | 0 | 0 | 3 | 0.005 | -0.001 | 0.005 |

Reading. (1) The temporal heads at T=8 beat the single-frame encoder: about +0.03 test AP, and the 95% CI over fires excludes zero for GRU T8, GRU T8 with the max aggregator and LSTM T8 (+0.032 to +0.033, CI from +0.004 to +0.060); LSTM T4, GRU T4 and 'none' (the cached-feature head with T=1) do not exclude zero, so the gain comes from the window, not from retraining the head. The CI covers fire sampling only, not the 3 seeds. (2) E3 is inconclusive for CfC: the reference and the ablation both collapse in 2 of 3 seeds. For LSTM, removing the dt feature collapses 2 of 3 seeds against 0 of 3 with it; the one healthy no-dt seed is level (+0.007 val AP), so dt acts on stability, not accuracy, on this evidence (n = 3). (3) E4: the max aggregator matches the transformer (val AP +0.005, test AP -0.001, 3 of 3 healthy) and is simpler; the mean aggregator collapses in 2 of 3 seeds, so it is unstable here, not necessarily worse. (4) Do not rank CfC: it collapses in 8 of 12 DINOv2 runs. No result here is significant over seeds; there are only 3.

**N-3: alarm operating points chosen on val (Nov 24).** Tool: `python -m smokesentry.eval.operating_points`; outputs `operating_points_val.csv`, `operating_points_summary.csv`, `n3_results.md` (in `_drive_runs/n3` on Naman's machine; upload to Drive `runs/n3/`). Healthy runs only (14 of 45 runs are collapsed: 13 temporal heads and `encoder-mnv3l`; list in `n3_results.md`). Selected configurations at the baseline-cap budget (theta, k and the point chosen on val; test scored at that point):

| config | healthy runs | theta | k | val pTTD min | val detect 5 min | val FA/h | val alarm-on share pre-ignition | test pTTD min | test detect 5 min | test FA/h | test alarm-on share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gru-T8-max | 3 | 0.30 | 1.3 | 3.22 ± 2.01 | 0.83 | 2.49 | 0.39 | 3.52 ± 2.32 | 0.81 | 2.90 | 0.53 |
| encoder-dinov2s-frozen | 1 | 0.50 | 1.0 | 4.40 | 0.78 | 3.50 | 0.19 | 6.74 | 0.61 | 4.38 | 0.31 |
| lstm-T4 | 3 | 0.19 | 1.7 | 4.61 ± 1.75 | 0.77 | 2.61 | 0.28 | 4.91 ± 2.13 | 0.77 | 2.93 | 0.44 |
| gru-T8 | 3 | 0.30 | 1.0 | 5.31 ± 1.30 | 0.70 | 1.77 | 0.18 | 5.78 ± 1.33 | 0.70 | 2.04 | 0.34 |
| none-T1 | 2 | 0.45 | 1.0 | 5.59 ± 0.52 | 0.70 | 3.28 | 0.16 | 6.44 ± 1.04 | 0.67 | 3.64 | 0.29 |
| gru-T4 | 3 | 0.35 | 1.0 | 5.99 ± 1.23 | 0.69 | 2.59 | 0.16 | 6.85 ± 1.29 | 0.63 | 2.57 | 0.31 |
| lstm-T8 | 3 | 0.15 | 1.0 | 7.20 ± 0.43 | 0.60 | 1.39 | 0.10 | 7.82 ± 0.46 | 0.60 | 2.03 | 0.22 |
| det-yolo11s-dfire-figlib | 1 | 0.06 | 1.0 | 9.18 | 0.61 | 2.46 | 0.21 | 12.30 | 0.51 | 2.12 | 0.25 |

Reading: at the same val budget the best temporal head (GRU T8 with the max aggregator over tiles, chosen on val) alarms 3.2 min after ignition on val and 3.5 min on test, against 4.4 and 6.7 for the single-frame DINOv2 encoder, with fewer false-alarm events on test (2.90 against 4.38 per camera-hour); the seed std is 2.0 to 2.3 min on 3 seeds and 57 test fires, so treat gaps under about 2 min as noise. The alarm is on for 39% (val) and 53% (test) of the pre-ignition frames at that point, so FA events understate how long the alarm stays on. FA/camera-hour is higher on test than val for every config. Details and the FA <= 2 and FA <= 1 rows: `n3_results.md`.

**Team Drive `SmokeSentry/`** (https://drive.google.com/drive/folders/1vn7XEc-CghEaomRcss9RIXQyFxxSISfK): `index/` (C1, C3, stats), `raw/figlib_labels/csv/`, `features/dinov2s-frozen-v1/` (306 npz + sha + meta.json), `runs/` (encoder, detector and all 42 temporal runs, `sweep_manifest.csv`, `tables_{val,test}.*`), `frames/` (two zips for Mansi), `cloud_tagging/`. `features/mnv3l-v1/` is in the Nov 16 private backup; `mnv3l-v2` is on the workstation and in the Mac staging folder.
