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
- PR #18 (M-5, `python -m smokesentry.encoder.latency`) is merged into main (merge commit `adfa0c7`, 2026-11-22): inference-only latency benchmarks writing `runs/latency_{machine}_{yyyymmdd}.json`. No production CPU or GPU numbers exist yet; the numbers measure the model forward only (no tiling or image decode). Commands: `scripts/run_latency.md` (Next steps 6).
- PR #15 is merged into main (merge commit `3bcd426`, 2026-11-22): `test_run_e2` no longer depends on the date.
- PR #13 is merged into main (merge commit `f819674`, 2026-11-22): `scripts/run_e2.py` (N-2) plans and runs the E2/E3/E4 temporal sweeps on val and writes `runs/sweep_manifest.csv` (`--dry-run` first); the N-6 collapse fallbacks are config flags, all off by default (`scripts/run_fallbacks.md`). Ayush: this unblocks A-7 (commands in Next steps 9).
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
| Naman Chheda | repo setup (12.1), NC-1–NC-3 starter, smoke test + CONTEXT.md; sprint N-1, N-2, N-6 | `nc/context-m4-m5` | N-1, N-2, N-6 done. Merged and reviewed: PR #2 (`b3aee63`), #13 (`f819674`), #15 (`3bcd426`), #14 (`0d240ec`), #17 (`2a0d65d`, rule 13), #16 (`970dd0d`) and #18 (`adfa0c7`). Next: N-5 decision memo (needs Ayush's A-5 result), N-3/N-4/N-7 after the A-7 sweep, N-9 design doc v1.2, CODEOWNERS and protecting `main`. No reviews owed right now |
| Ayush Gawai | AG-0, AG-2–AG-7, real-data runs for the status report | main | data, encoder, temporal, Grad-CAM, and D-Fire test mAP are done (FOR THE REPORT). No commits, comments or PR updates since 2026-11-16 (last recorded: A-5 `mnv3l-v2` at 8 epochs). Now unblocked: `git pull` main (PRs #2, #13, #14, #15 are merged), post the A-5 result, run `scripts/run_diagnostics.md` (a)–(e), the A-7 sweep (Next steps 9) and the DINOv2 steps (Next steps 11). His PRs #3–#10 are stacked on `nc/diagnostics`: retarget each to main, in order |
| Manav Patel | M-1–M-8 | `manav/m7-reproducibility` | M-3/M-4/M-5 merged. M-7 complete on this branch (base `cccaccd`): (1) earlier fresh-clone + fake path PASS (pytest 255, smoke_test ~497 s; README/SMOKE_TEST updates). (2) Real MobileNet artifact reproduced from Ayush’s shared Drive via authenticated browser: run `encoder-mnv3l-s0-20261116` (`config.yaml` name `mnv3l`, train git `839838f`); local `run_eval` on val with θ=0.05,k=1 bit-matches Ayush `metrics_val.json` (F1 0.6704684317718942); held-out test with the same OP bit-matches `metrics_test.json` (F1 0.6717329757115184). Artifacts kept outside git under local `$SMOKESENTRY_DATA` (not committed). DINOv2 production reload still open as PR #26 (not used here). Next: M-2/M-6 when scheduled. |
| Mansi Verma | MV-1–MV-3; sprint S-1–S-9 | `mv/s4-s5-s6-detector-xai-cloud` | YOLO11s finished 60 epochs (`det-yolo11s-dfire-s0`); test mAP is in FOR THE REPORT. Code for S-4, S-5 and S-6 is done on this branch (`detector.predict --smoke-test`; Grad-CAM demo-fire and run-id fixes, `explain.pointing_table`; `notebooks/cloud_tagging.ipynb`). Detector option A (Decisions). Waiting on Drive uploads: `mnv3l-v2` run (H9), processed frames of the 9 check, 3 demo and 121 val/test fires, and the box CSVs, to run S-5 and tag S-6 (Next steps 7b, 7c). Next: S-7 references, S-9 report section, S-8 deck |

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
- Val results collapse to always-positive. Val positive share is 0.5035, so always-positive F1 = 0.6698, which equals the CfC runs. Thresholds hit the 0.05 search floor. cfc-T2 frame recall is 1.0 but its alarm never fires. Diagnostics are next.
  - 2026-10-27: the never-firing alarm is an eval bug (θ grid 0.30–0.90 above every score; fixed in `nc/diagnostics`, so rescoring changes θ/k and alarm numbers). The collapse itself is not diagnosed yet: run `scripts/run_diagnostics.md` and record ROC-AUC/AP and the linear probe.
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
- `load_encoder_run` rebuilds encoders with `pretrained=False` before loading `best.pt`. For DINOv2 that builds the offline stub; a production hub checkpoint may not load for Grad-CAM/extract that need the real backbone (documented in README; not patched in M-7).
- The GPU machine's login and IP were removed from this file on 2026-10-27, but they are still in the pre-squash commits of PR #1 on GitHub.

## Change log
Rows marked `PR #1 · <sha>` were rebased onto main and squash-merged in PR #1; the sha is the
rebased commit, listed under the PR's Commits tab.

| Date | Author | Commit | What changed |
|---|---|---|---|
| 2026-11-23 | Manav Patel | pending | M-7: record real MobileNet artifact reproduction. From Ayush shared Drive (browser session; artifacts outside git): `encoder-mnv3l-s0-20261116` + C1 `index/frames.parquet`. Command: `python -m smokesentry.eval.run_eval --run runs/encoder-mnv3l-s0-20261116 --split val --threshold 0.05 --theta 0.05 --k 1 --data-root $SMOKESENTRY_DATA --force` on `manav/m7-reproducibility` @ `e02c336` (macOS, CPU, project venv). Val F1/AP/alarm bit-identical to Ayush metrics; test with same OP also bit-identical. No model code change; no Drive files committed. Fresh-clone clause already recorded in `e02c336`. |
| 2026-11-23 | Manav Patel | e02c336 | M-7: fresh-clone reproducibility on base `cccaccd`. Disposable clone + new venv (macOS, Python 3.12.2): install PASS, fake data PASS, ruff PASS, pytest 255 PASS, `scripts/smoke_test.py` all steps PASS (~497 s). README + `docs/SMOKE_TEST.md` updated (3.11+, ruff, E1/latency pointers, fake-vs-real, DINOv2 `load_encoder_run`/`pretrained=False` caveat). Real Drive reproduction deferred (done in the following M-7 commit). No metrics invented; no model code changed. |
| 2026-11-22 | Naman Chheda | pending | Merged `main` (be7cd41: PR #16, #17, #18, #19) into `mv/s4-s5-s6-detector-xai-cloud` so PR #20 is conflict-free. Only CONTEXT.md conflicted: kept Mansi's S-4, S-5, S-6 rows and Next steps 7, 7b, 7c, and main's other rows; did not edit the "Last updated" line. No code changes in this merge. Naman approved PR #20 at `b1d3ec8`. |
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
2. Naman: PRs #2, #13, #14, #15, #16, #17 and #18 are merged. Next: ask Ayush for the A-5 result and Mansi for her status; then N-5 (below).
3. Ayush: `git pull` main, then run `scripts/run_diagnostics.md` (a)–(e) on the GPU machine and copy every number, with its source file, into FOR THE REPORT. None of the val results go in the status report as a model comparison until (a) and (b) are in. Post the A-5 retrain result.
4. Naman: commit the v1.1 design doc, then sync the repo to it (httpx, CI triggers, rule 7 wording, windows dt, CfC timespans, pTTD horizon, baseline cap, detector p_tiles, cloud_tags format, run-id format).
5. Naman: replace the CODEOWNERS placeholders with real usernames and protect `main` (PRs only, 1 approval, CI must pass).
6. Manav: M-7 complete on `manav/m7-reproducibility` (PR #24): fresh-clone/fake PASS and real MobileNet `encoder-mnv3l-s0-20261116` val/test rescore bit-matched Ayush Drive metrics. DINOv2 reload remains PR #26 (unmerged; not required for this MobileNet check). Next: M-2/M-6/M-8 as scheduled. Ayush: confirm E1 (`run_e1.py`) and GPU latency (`scripts/run_latency.md`, `--device cuda --machine ayush-gpu`). Manav owns `smokesentry/encoder/` and `configs/encoder/`.
7. Mansi (S-4 → Ayush A-8): detector option A (D-Fire weights, no FIgLib fine-tune). On the GPU machine, for each split in val, test, check: `python -m smokesentry.detector.predict --weights runs/det-yolo11s-dfire-s0/weights/best.pt --run runs/det-yolo11s-dfire-s0 --split <split>`, then `python -m smokesentry.eval.run_eval --run runs/det-yolo11s-dfire-s0 --split val --tune-on-val` (val only; test once in A-9). Check first on CPU: `python -m smokesentry.detector.predict --smoke-test`. Upload `runs/det-yolo11s-dfire-s0/` (C6, C5, C8) to Drive and post HANDOFF H13.
7b. Mansi (S-5, CPU is enough): after H9 (`mnv3l-v2` encoder run on Drive) and H14 (demo fires), each command runs Grad-CAM and Grad-CAM++: `python -m smokesentry.explain.gradcam --encoder-run runs/<encoder-mnv3l-v2 run> --split check --positives-only --xai-run-id xai-check-mnv3l-v2` (pointing on the boxed check frames; writes `runs/xai-check-mnv3l-v2-gradcam` and `-gradcampp`), then `python -m smokesentry.explain.gradcam --encoder-run runs/<same> --split test --fires <3 demo fires> --xai-run-id xai-demo-mnv3l-v2` (C7 for the app), then `python -m smokesentry.explain.pointing_table --runs runs/xai-check-mnv3l-v2-gradcam runs/xai-check-mnv3l-v2-gradcampp --out runs/xai-check-mnv3l-v2-table`. Upload the xai runs to Drive and post HANDOFF H15 (Ayush A-10).
7c. Mansi (S-6): tag the 64 val + 57 test fires in `notebooks/cloud_tagging.ipynb` (4 pre-ignition frames per fire as one contact sheet; needs the processed frames of those fires). It writes `data/splits/cloud_tags_v1.csv` (fire_id, split, cloudy 0/1, notes), which `run_eval` already reads (`cloud_fa_rate`); rescore existing runs with `run_eval --rescore`. Naman: tag the 20 fires in `agreement_fires.csv` without looking at Mansi's tags. The CSV PR needs all four approvals (protected path).
8. All: status report by Wed Oct 28, 4:59 pm PT; every number from a C8 file or `docs/data_stats.md`.
9. Ayush (A-7; PR #13 is merged, so `git pull` main first): `python scripts/run_e2.py --encoder-id <encoder> --experiment e2 --baseline-run runs/<encoder run> --dry-run`, read the plan, then run it with `--seeds 0`, then `--seeds 1 2`; `--experiment e3` and `e4` take the best e2 configuration from `runs/sweep_manifest.csv`. A failed run is recorded and the sweep carries on. If the heads still collapse, `scripts/run_fallbacks.md` tries each N-6 flag (always with `run_tag`).
10. Naman (N-5): once Ayush posts the A-5 result and the DINOv2 probe, decide with the team whether to continue the temporal study or switch to the honest negative-result report (sprint plan section 10). The plan's Nov 18, 9 pm gate has already passed.
11. Ayush (DINOv2, PR #14 is merged; `git pull` main first): `python -m smokesentry.encoder.init_backbone --config dinov2s_frozen`, then `extract_features --run <that init run> --encoder-id dinov2s-frozen-v1 --baseline-splits val --batch-frames 4`, then `train_head_on_cache --encoder-id dinov2s-frozen-v1 --config dinov2s_frozen --backbone-run <that init run>` (`--backbone-run` is required; never use the offline stub for real runs). Check D=384 in the cache, upload the run and cache artifacts to Drive for Manav, and record only C8 metrics. No quality claim until those exist.
12. Ayush (E1; PR #16 is merged, `git pull` main first): `python scripts/run_e1.py --dry-run`, read the plan (nine jobs, caches `*-e1`), then run it without `--dry-run`. It trains, extracts and scores on val only and skips finished jobs. Copy the numbers from `metrics_val.json` into FOR THE REPORT with their source file; no quality claim before that.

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
