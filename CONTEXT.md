# SmokeSentry — Project Context
_Last updated: 2026-11-16 (Ayush Gawai) — commit e4d12c3_

<!--
How to update (AGENTS.md rule 11): every commit that changes anything outside this file must also
change this file. "commit <sha>" above is the commit you built on (a commit cannot contain its own
sha). In the Change log, write `pending` for your own commit; the next commit replaces it with the
real short sha. Results are copied from runs/*/metrics_*.json only, never typed from memory.
-->

## Current state
- Nov 16: A-1/A-2/A-3 verified on the GPU. Old models have weak ranking signal; no working temporal comparison yet. PR #2 remains unmerged; use the isolated `ag/final-sprint` checkout. A-5 seed 0 has completed eight epochs and continues on GPU; A-8 detector prediction runs independently on CPU. A-6 waits for both stages. No final retrained C8 exists yet.
- Fake data: `python scripts/smoke_test.py` passes every step from a fresh clone (docs/SMOKE_TEST.md); CI runs tests + the rule-11 check on every push and PR.
- Real data (2026-10-26, on the GPU machine (Ayush's workstation; ask Ayush for access); runs and index live only there): FIgLib download/index/stats, MIL encoder, five temporal val runs, Grad-CAM on the check set, YOLO11s on D-Fire all finished.
- Problem: the val results collapse to always-positive (Known issues), so they do not compare models yet. Diagnostics tooling + training fixes are in PR `nc/diagnostics`; the GPU runs are `scripts/run_diagnostics.md`.
- PR #1 (real data) was squash-merged into main on 2026-10-27.
- Open: masks are not public (encoder is MIL); design doc in the repo is still v1.0 (the v1.1 file has not been committed, so the v1.1 sync is waiting).

## Deadlines
| What | When |
|---|---|
| Status report (PDF) | Wed Oct 28, 4:59 pm PT |
| Code freeze | Wed Nov 18 |
| Final presentation | Wed Dec 2 |

## Who is doing what right now
| Person | Task IDs | Branch | Status |
|---|---|---|---|
| Naman Chheda | repo setup (12.1), NC-1–NC-3 starter, smoke test + CONTEXT.md | `nc/diagnostics` | PR open: C8 diagnostics, `--rescore`/`--plots`, alarm-sweep fix, linear probe, training fixes D–G, `scripts/run_diagnostics.md`. Waiting on the v1.1 design doc file for the doc sync |
| Ayush Gawai | A-1–A-11 final sprint | `ag/final-sprint` | A-1–A-3 verified; A-4 private snapshot backed up; A-5 GPU and A-8 CPU active; A-6/A-7 queued; A-9 safeguards and A-10 replay plumbing tested; A-11 drafts prepared. Final results, team access/review and visual recording pending. |
| Manav Patel | MP-1–MP-3 | — | status-report MIL run is `encoder-mnv3l-s0-20261026` (early stop epoch 6, best val F1 in the table below) |
| Mansi Verma | MV-1–MV-3 | — | YOLO11s finished 60 epochs (`det-yolo11s-dfire-s0`). Test mAP is in FOR THE REPORT |

## Results so far
Numbers are copied from `runs/*/metrics_*.json` only, never typed from memory.

| run_id | split | F1 | TTD min | notes |
|---|---|---|---|---|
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
- Nov 16: `temporal/train.py` returns a detached zero loss if an entire training batch is masked as early positives; backward then fails. This was reproduced during operator review. It belongs to Naman's temporal component and was not edited here. The queued sweep records per-run failures and continues; it does not silently fabricate completed seeds.
- Nov 16: training resume matching omits some configuration/cache identity fields. Keep run configurations fixed and use distinct ablation tags. Encoder smoke tests need their own runs root because same-day smoke/full run names collide; the current operators isolate them.
- Nov 16: four legacy temporal validation operating points exceed their recorded baseline FA cap. `choose_operating_point` falls back to minimum FA when the sweep has no feasible candidate. Treat them as diagnostic/infeasible, never final alarm selections; N-3 must settle feasible points before A-9.
- Nov 16: the browser access host is unavailable, so real replay visual QA and the 60-second UI recording are not verified. Real C1/C5/JPEG HTTP and WebSocket replay passed for all three provisional fires. Final C6/C7 and a working new model are still required.
- Val results collapse to always-positive. Val positive share is 0.5035, so always-positive F1 = 0.6698, which equals the CfC runs. Thresholds hit the 0.05 search floor. cfc-T2 frame recall is 1.0 but its alarm never fires. Diagnostics are next.
  - 2026-10-27: the never-firing alarm is an eval bug (θ grid 0.30–0.90 above every score; fixed in `nc/diagnostics`, so rescoring changes θ/k and alarm numbers). The collapse itself is not diagnosed yet: run `scripts/run_diagnostics.md` and record ROC-AUC/AP and the linear probe.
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
- The GPU machine's login and IP were removed from this file on 2026-10-27, but they are still in the pre-squash commits of PR #1 on GitHub.

## Change log
Rows marked `PR #1 · <sha>` were rebased onto main and squash-merged in PR #1; the sha is the
rebased commit, listed under the PR's Commits tab.

| Date | Author | Commit | What changed |
|---|---|---|---|
| 2026-11-16 | Ayush Gawai | pending | A-4: archived current CPU-parallel operator commands, dual-marker GPU barrier and copier with SHA manifest; verified private Drive metadata. Updated eight-epoch status; no new final metrics. |
| 2026-11-16 | Ayush Gawai | e4d12c3 | A-8: verified real detector CPU inference and started it in parallel with encoder training; protected GPU release with a two-stage barrier and reordered off-host collection. |
| 2026-11-16 | Ayush Gawai | cc6b331 | A-6: pretrained frozen DINO passed actual CPU MIL smoke on Windows; official weights cached; full GPU job remains queued. Recorded remaining temporal/resume hazards without editing other owners' code. |
| 2026-11-16 | Ayush Gawai | caa4a3d | A-11: prepared a source-linked report draft, four editable slides and speaking script; rendered/validated the deck; final model results and team review remain pending. |
| 2026-11-16 | Ayush Gawai | 0bf4dc6 | A-4: archived provisional replay fixture and reviewed queue identity, selection and dependency-install guards; documented retry checks. |
| 2026-11-16 | Ayush Gawai | 177bbc5 | A-4: verified and uploaded old GPU artifacts to private Drive with chunk manifests and restore guide; recorded durable model queue and off-host copier. Team access and new-result uploads remain incomplete. |
| 2026-11-16 | Ayush Gawai | 4949161 | A-10: fix saved-alarm replay behavior, missing-file handling and input validation; add real-shape/JS regressions and README steps; verify 241 real replay messages. Browser/final overlays remain pending. |
| 2026-11-16 | Ayush Gawai | d2c36a2 | A-9: reuse frozen validation operating points on held-out splits; regression tests and quickstart/smoke-test callers; full CPU checks pass. Final real test evaluation remains gated. |
| 2026-11-16 | Ayush Gawai | 4929dc1 | A-3: recorded train/validation linear-probe diagnostics and the below-0.55 decision-rule branch; identified M-3/N-2/N-6 handoffs. |
| 2026-11-16 | Ayush Gawai | 4e2a532 | A-2: rescored all six old validation runs with diagnostics and plots; preserved prior metrics and generated C8-derived summary. |
| 2026-11-16 | Ayush Gawai | 84e61e2 | A-1: verified C1/C3 and all 524 real feature caches; reconciled 526 split rows versus 524 usable sequences; logged sprint execution checklist and unresolved handoffs. |
| 2026-10-27 | Naman Chheda | pending | scripts/run_diagnostics.md: GPU-machine steps for Ayush (rescore v1 val runs, linear probe, mnv3l-v2 encoder, temporal T4 heads with temporal_input=both, val eval with plots) and where each number goes in FOR THE REPORT. |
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
1. Let the durable A-5 GPU job finish its prescribed seed-0 training, validated `mnv3l-v2` extraction and validation scoring. Logs: GPU `logs/sprint-a5.*`; status: `runs/sprint-audit-20261116/a5_state.json`.
2. Finish off-host backup and metadata verification. The new Drive folder is private; team-folder destination and teammate download confirmations remain unresolved.
3. Naman/Manav/Mansi: review PR #2; N-2/N-3/M-3/M-5/S-5/S-6 are pending handoffs. Do not merge on behalf of teammates or invent approvals/cloud labels.
4. A-8 is running on CPU alongside A-5; A-6 waits for both: D-Fire weights only, full val/check/test C5/C6, check box AP; no check training and no test C8.
5. Use only validation for model/threshold/alarm decisions. Final test C8 waits for model freeze and N-3 operating points; keep report results DRAFT until then.
6. Complete A-10 visual replay and recording when browser access and final overlays are available. Review A-11 drafts with Naman and Mansi.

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

## Data facts (verified Nov 16)

Source: GPU `runs/sprint-audit-20261116/data_facts.json`, generated against C1 and C3 validators on branch `ag/final-sprint`, base `839838f`. C1 SHA-256: `b6d3ec960b5795bc087db8b62eaac40039b5123541cfcc020fc2b06079f3c4f4`.

| split | indexed sequences | frames | positive frames | positive share |
|---|---|---|---|---|
| check | 9 | 609 | 309 | 0.5073891625615764 |
| omitted | 26 | 2017 | 1040 | 0.5156172533465543 |
| test | 57 | 4488 | 2284 | 0.5089126559714795 |
| test2 | 192 | 15440 | 7846 | 0.508160621761658 |
| train | 176 | 13777 | 6946 | 0.5041736227045075 |
| val | 64 | 5116 | 2576 | 0.5035183737294762 |

- Total: 524 indexed sequences, 41447 frames, positive share 0.5066952976089946. All processed paths exist. All 524 `mnv3l-v1` C4 files pass validation and exactly match C1 frame IDs, offsets and labels.
- The split CSV lists 526 sequences: 177 train and 193 test2; the index has 176 and 192 respectively. `20200831_FIRE_wc-n-mobo-c` has no offset-bearing filenames; `20250123_GilmanFire_tdllns-mobo-c` has a 150-byte archive. Both directories exist, so there are 526 raw directories but only 524 usable indexed sequences. No split file was changed.
- The earlier 525 raw-folder audit is superseded by this direct count; directory existence does not establish usable frames. The 9 check sequences and 609 check frames are confirmed.

## Final sprint execution (Ayush, Nov 16)

- [x] A-1: validate real C1/C3/C4, reconcile sequence counts.
- [x] A-2: rescore six old validation runs; preserve original metrics and generate plots/table.
- [x] A-3: record the completed `mnv3l-v1` probe and decision rule.
- [ ] A-4: old artifacts are checksum-verified locally and uploaded to a verified private Drive backup; team-folder access/download confirmation remains unverified.
- [ ] A-5: isolated fake-data smoke test, then PR #2 MobileNetV3 seed 0 recipe, validate/cache `mnv3l-v2` and score val; use the probe decision rule before more seeds.
- [ ] A-6/A-7/A-8: durable GPU jobs are queued using existing public module entry points. No other owner's source was edited. A-7 encoder-family choice remains provisional.
- [ ] A-9: freeze validation settings before any held-out scoring. Final model list and N-3 operating points are dependencies; no test model selection.
- [ ] A-10: real replay HTTP/WebSocket verification passed; final overlays, browser acceptance and backup recording remain pending.
- [ ] A-11: source-linked report section and four editable slides are drafted and backed up; final results and peer review remain pending.

The original Mac checkout's three untracked PDFs and Windows checkout's modified pre-commit hook are preserved. Execution uses separate Mac and Windows worktrees. The GPU branch was transferred via a Git bundle because noninteractive Windows Git credential storage failed. No protected files are edited and PR #2 is not merged without the required human reviews.

## GPU diagnostics (verified Nov 16, validation only)

A-2 complete locally and on the GPU. Sources below are the rescored C8 files; original metrics are retained in `runs/sprint-audit-20261116/original_metrics/`. Rescoring intentionally reruns validation alarm selection using PR #2 and its baseline false-alarm cap. The encoder baseline has no cap.

| C8 source | ROC-AUC | AP | F1 at 0.5 | always-positive F1 | alarm theta | k | FA/camera-hour |
|---|---|---|---|---|---|---|---|
| `runs/encoder-mnv3l-s0-20261026/metrics_val.json` | 0.5150943598082849 | 0.5188002535290561 | 0.009252120277563608 | 0.6697867914716589 | 0.05 | 1 | 2.9564741308513556 |
| `runs/temporal-cfc-mnv3l-v1-T2-s0-20261026/metrics_val.json` | 0.5210490842177337 | 0.5044397460998544 | 0.6697867914716589 | 0.6697867914716589 | 0.9 | 1 | 0.0 |
| `runs/temporal-cfc-mnv3l-v1-T4-s0-20261026/metrics_val.json` | 0.5243640570743875 | 0.5225976575089711 | 0.6697867914716589 | 0.6697867914716589 | 0.9 | 3 | 0.3284971256501506 |
| `runs/temporal-gru-mnv3l-v1-T2-s0-20261026/metrics_val.json` | 0.5307523719861105 | 0.5346698831650254 | 0.6697867914716589 | 0.6697867914716589 | 0.8 | 1 | 1.50170114582926 |
| `runs/temporal-lstm-mnv3l-v1-T2-s0-20261026/metrics_val.json` | 0.5149935656820072 | 0.5324149618029667 | 0.6697867914716589 | 0.6697867914716589 | 0.7 | 1 | 1.50170114582926 |
| `runs/temporal-none-mnv3l-v1-T1-s0-20261026/metrics_val.json` | 0.5602839811463785 | 0.5575122785871699 | 0.6697867914716589 | 0.6697867914716589 | 0.75 | 1 | 1.50170114582926 |

A-2 plots are in each run's `plots_val/`; the generated tables are `runs/tables_val.csv` and `.md`. All five temporal models still equal always-positive F1 at 0.5. No model comparison is claimed.

## Linear probe decision (A-3, Nov 16)

Source: `runs/probe-mnv3l-v1-20261116/probe_val.json`; train only fit, validation only scoring.

| pooling | train ROC-AUC | val ROC-AUC | val AP |
|---|---|---|---|
| max | 0.8516979047813185 | 0.5475667273927716 | 0.5445827096989113 |
| mean | 0.8919004198395528 | 0.5692629114295495 | 0.559722646609635 |

The max-pool probe is below the sprint rule's 0.55 boundary: features carry weak transferable signal. C1/C3/C4 alignment checks passed. Proceed with the prescribed PR #2 seed-0 encoder retrain; prioritize DINOv2 frozen once M-3 is available. N-6 fallback flags and N-2 sweep launcher are not present in the fetched branches. This is the execution recommendation; no teammate approval or group-chat post is claimed.

## Held-out evaluation safeguard (A-9 code, Nov 16)

`run_eval` now loads the threshold and alarm theta/k from the same run's saved validation C8 for test/test2/check without rerunning validation tuning. Explicit flags override the saved values; without validation C8 all three flags are required. Held-out `--tune-on-val` is rejected. The fake quickstart and end-to-end caller now generate validation metrics before held-out scoring. This fixes the sprint A-9 bare command silently using config defaults. Actual A-9 final scoring is still gated on the final model list and N-3 operating points; no real test C8 was generated.

Verified: `ruff check .` passed; `pytest -q` reported 168 passed in 71.19 s; `python scripts/smoke_test.py --skip-pytest --keep --report runs/smoke-validation.md` passed every step in 240 s on isolated fake data, including train/predict/eval, frozen alarm parity, detector, explanations, app HTTP/WebSocket and deterministic reruns. The pytest step was skipped only in that final smoke run because the full suite had just passed separately.

## Real replay integration (A-10, Nov 16)

- Code: run-specific validation alarm defaults for timeline/WebSocket; reset defaults on run switch; reject unsafe IDs/invalid parameters; return clear missing-frame errors; show async/image errors in the page. Nested NumPy C6 boxes already worked and remain unchanged.
- Verification: 168 CPU tests and Ruff pass; end-to-end fake smoke passes; `runs/sprint-audit-20261116/real_replay_api_check.json` records real C1/C5/JPEG requests and all 241 WebSocket messages across three fires. Images are 1040 x 1856, tile vectors have length 45. This fixture uses the legacy collapsed encoder only to verify replay plumbing, not to claim a final model.
- Candidates chosen from processed images and C1 gaps before model-output inspection: `20190930_FIRE_om-s-mobo-c` (developing plume), `20180827_Holyflareup_sp-e-mobo-c` (pre-ignition low cloud), `20190716_Riverfire_rm-w-mobo-c` (120-second interval). Agent visual selection, pending team confirmation.
- Final C6/C7, best-model selection, browser visual QA and 60-second UI recording remain incomplete. CUA returned “The browser access host is unavailable”; HTTP/WebSocket checks do not replace visual verification.

## Artifact backup (A-4, verified Nov 16)

The accessible account had no discoverable team SmokeSentry folder. Created [private SmokeSentry backup](https://drive.google.com/drive/folders/1rvTKekOHFrF5ZgKQZ_5N_aa0RIkPb4RD), owned by the connected Gmail account. No sharing permissions changed. **A-4 team access is incomplete:** Manav/Naman download confirmations and the intended shared-folder destination are still unresolved.

The old snapshot contains all legacy run folders/checkpoints/Grad-CAM files, C1/C3/stats, configs, committed split CSV, all 524 `mnv3l-v1` feature files plus SHA sidecars and metadata, raw box CSVs, and a processed-frame manifest with the exact preprocess command. JPEGs are excluded from the large snapshot. All 11 feature archives and the run/index archive passed local SHA-256 transfer and archive CRC checks. All 524 sidecars match the actual legacy encoder checkpoint SHA-256. Drive readback verified uploaded IDs, sizes and parent folder; no Drive download/hash roundtrip or teammate restore is claimed.

The bridge has a 100 MB per-file limit, so archives are divided into pieces below that limit with SHA-256 manifests. The restore guide describes reassembly. The metadata supplement includes annotation CSVs and exact GPU operator scripts. The v3 operation archive is the current source snapshot: it binds caches to checkpoint paths and hashes, fixes the three-seed T-column selection, and disables optional COCO JSON evaluation that could auto-install another dependency. The Mac worktree and backup staging were moved from temporary folders to persistent sibling folders `smokesentry-final-sprint` and `SmokeSentry-Sprint-20261116`.

Each row is one uploaded artifact. Date and owner identify the authorized task, with execution by the coding agent. New GPU training results are not included in this old snapshot.

| date | owner | artifact / id | bytes | Drive path |
|---|---|---|---|---|
| 2026-11-16 | Ayush / agent | `runs-index-configs-20261116.zip.001` / `1uSkBFsnSxFhVU1-j5WPE3L_DzMEfHo6c` | 94371840 | [file](https://drive.google.com/file/d/1uSkBFsnSxFhVU1-j5WPE3L_DzMEfHo6c/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `runs-index-configs-20261116.zip.002` / `1e-08_eJW6KZOv4iqUMjg9iAFiVr0QGRs` | 72310591 | [file](https://drive.google.com/file/d/1e-08_eJW6KZOv4iqUMjg9iAFiVr0QGRs/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `runs-index-configs-parts.json` / `112LZQUaaMdD06CItc-WrWKgvpdrGRc4d` | 495 | [file](https://drive.google.com/file/d/112LZQUaaMdD06CItc-WrWKgvpdrGRc4d/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `probe_val.json` / `1c99dd1Hdio6aNhul7n__8v9GtZTRZw0_` | 996 | [file](https://drive.google.com/file/d/1c99dd1Hdio6aNhul7n__8v9GtZTRZw0_/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part01.zip.001` / `1l2mqy2NaR4pHJqrOsPZz3mvmEFuVmNZs` | 94371840 | [file](https://drive.google.com/file/d/1l2mqy2NaR4pHJqrOsPZz3mvmEFuVmNZs/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part01.zip.002` / `19XPisvXZaRQKd3xCeWKTQj72FmluqsFq` | 94371840 | [file](https://drive.google.com/file/d/19XPisvXZaRQKd3xCeWKTQj72FmluqsFq/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part01.zip.003` / `1igvSEi9jCattdEpJcMiudX26dVbTOySb` | 94371840 | [file](https://drive.google.com/file/d/1igvSEi9jCattdEpJcMiudX26dVbTOySb/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part01.zip.004` / `1k0XMt6hCbMhZ0Go_nEYaRsqpYCEHcuYZ` | 8632278 | [file](https://drive.google.com/file/d/1k0XMt6hCbMhZ0Go_nEYaRsqpYCEHcuYZ/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part01.zip.parts.json` / `1ngrm-NhXyydrJs7XmwmUSetDc2u6gbFK` | 827 | [file](https://drive.google.com/file/d/1ngrm-NhXyydrJs7XmwmUSetDc2u6gbFK/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part02.zip.001` / `1wixDRRvbX7LeJgYHPx_KCJdr91yVr_fX` | 94371840 | [file](https://drive.google.com/file/d/1wixDRRvbX7LeJgYHPx_KCJdr91yVr_fX/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part02.zip.002` / `1PfTLWLs4SaBMjDTDLgC3xQPIGk4CtqRf` | 94371840 | [file](https://drive.google.com/file/d/1PfTLWLs4SaBMjDTDLgC3xQPIGk4CtqRf/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part02.zip.003` / `183i86rIeYxK-r1rK1_3PshvTNPK4LxcV` | 94371840 | [file](https://drive.google.com/file/d/183i86rIeYxK-r1rK1_3PshvTNPK4LxcV/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part02.zip.004` / `1dJKbKf31qfjpPAwnF7YdGLCaLAjdAp-e` | 32467538 | [file](https://drive.google.com/file/d/1dJKbKf31qfjpPAwnF7YdGLCaLAjdAp-e/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part02.zip.parts.json` / `1_ylmmH_UnKNi3gf0uTJmGhcd7fj6X4DI` | 828 | [file](https://drive.google.com/file/d/1_ylmmH_UnKNi3gf0uTJmGhcd7fj6X4DI/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part03.zip.001` / `1ed5ADAXb-_QDTn4Y303NQYotGB-y41r6` | 94371840 | [file](https://drive.google.com/file/d/1ed5ADAXb-_QDTn4Y303NQYotGB-y41r6/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part03.zip.002` / `1dQlGbJtQOXery5k0fR-lOCb5vS_JxiNG` | 94371840 | [file](https://drive.google.com/file/d/1dQlGbJtQOXery5k0fR-lOCb5vS_JxiNG/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part03.zip.003` / `1w-boRoVmz2hJ0vdAfVttUqG2Yqu5mwYG` | 94371840 | [file](https://drive.google.com/file/d/1w-boRoVmz2hJ0vdAfVttUqG2Yqu5mwYG/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part03.zip.004` / `1tJ13nZuyqTK8yD_-oJ4CFdizPd1kBj6F` | 21775595 | [file](https://drive.google.com/file/d/1tJ13nZuyqTK8yD_-oJ4CFdizPd1kBj6F/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part03.zip.parts.json` / `1tQ4JHUUrJy5fKmYGRKHoCH9KOUsnLD7X` | 828 | [file](https://drive.google.com/file/d/1tQ4JHUUrJy5fKmYGRKHoCH9KOUsnLD7X/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part04.zip.001` / `1HKMM-Dk1WHdl3p50fsLwS7BcOmHTXjGZ` | 94371840 | [file](https://drive.google.com/file/d/1HKMM-Dk1WHdl3p50fsLwS7BcOmHTXjGZ/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part04.zip.002` / `1Knlu9_fX2ZF-GIxZIuvqjqFt7QvL9DFl` | 94371840 | [file](https://drive.google.com/file/d/1Knlu9_fX2ZF-GIxZIuvqjqFt7QvL9DFl/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part04.zip.003` / `1QX6Y5xSHGtrbz97p99RHmTH91d1Jq8Rp` | 94371840 | [file](https://drive.google.com/file/d/1QX6Y5xSHGtrbz97p99RHmTH91d1Jq8Rp/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part04.zip.004` / `1FEK8uyeYuwHrs5iKjo0EhLLRwsQD17kk` | 22042337 | [file](https://drive.google.com/file/d/1FEK8uyeYuwHrs5iKjo0EhLLRwsQD17kk/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part04.zip.parts.json` / `11i-iLjfszKaYuGTLtOjmCGqLWeJ631Nd` | 828 | [file](https://drive.google.com/file/d/11i-iLjfszKaYuGTLtOjmCGqLWeJ631Nd/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part05.zip.001` / `178LYSsiFVD39w6HZivawF3PjLi4Wf_Zb` | 94371840 | [file](https://drive.google.com/file/d/178LYSsiFVD39w6HZivawF3PjLi4Wf_Zb/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part05.zip.002` / `1Zc52Pcxs3r6usLEVNwUeiyCuhJP-XFh-` | 94371840 | [file](https://drive.google.com/file/d/1Zc52Pcxs3r6usLEVNwUeiyCuhJP-XFh-/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part05.zip.003` / `1_MLcRauvz70zB67h2oBEkizh-9g49rOw` | 94371840 | [file](https://drive.google.com/file/d/1_MLcRauvz70zB67h2oBEkizh-9g49rOw/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part05.zip.004` / `1qa6joI3RuwmCL7U5QGTAvTvWAznbAn40` | 19598631 | [file](https://drive.google.com/file/d/1qa6joI3RuwmCL7U5QGTAvTvWAznbAn40/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part05.zip.parts.json` / `1LPdPdsQAosdaFgKS7OJcdzYugaADLUOV` | 828 | [file](https://drive.google.com/file/d/1LPdPdsQAosdaFgKS7OJcdzYugaADLUOV/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part06.zip.001` / `1dwTNF7P5V8Yqf0XYkIEj1iDHaIjqP_2c` | 94371840 | [file](https://drive.google.com/file/d/1dwTNF7P5V8Yqf0XYkIEj1iDHaIjqP_2c/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part06.zip.002` / `1ZR-PVQrNrGTxBlVnG0QE8Pjmc1wSqCCu` | 94371840 | [file](https://drive.google.com/file/d/1ZR-PVQrNrGTxBlVnG0QE8Pjmc1wSqCCu/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part06.zip.003` / `1pZK_xJSM69XNz00fuo6BjYQrJLVELjbC` | 94371840 | [file](https://drive.google.com/file/d/1pZK_xJSM69XNz00fuo6BjYQrJLVELjbC/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part06.zip.004` / `12AZzC5gzzY2wJSVrO_iI5frnnSKF0KNc` | 9037223 | [file](https://drive.google.com/file/d/12AZzC5gzzY2wJSVrO_iI5frnnSKF0KNc/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part06.zip.parts.json` / `18YzyRh8VzGMvgatASeQodUMTTJj9IdJ_` | 827 | [file](https://drive.google.com/file/d/18YzyRh8VzGMvgatASeQodUMTTJj9IdJ_/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `ayush_report_section_DRAFT.md` / `1BzpW1RSUgi7AoDgp9m5WQ4eB4i0GLKdt` | 11064 | [file](https://drive.google.com/file/d/1BzpW1RSUgi7AoDgp9m5WQ4eB4i0GLKdt/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `ayush_slides_DRAFT.md` / `1FwmNn1jSW2E_vw3RZMs5HC1phcKnboOP` | 5613 | [file](https://drive.google.com/file/d/1FwmNn1jSW2E_vw3RZMs5HC1phcKnboOP/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part07.zip.001` / `1FhJgDv_uWalZBiKWdLtblJmInrb3xhoE` | 94371840 | [file](https://drive.google.com/file/d/1FhJgDv_uWalZBiKWdLtblJmInrb3xhoE/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part07.zip.002` / `13J2ypPVz5jgqobIbd6gFo3FeBb4rBpzH` | 94371840 | [file](https://drive.google.com/file/d/13J2ypPVz5jgqobIbd6gFo3FeBb4rBpzH/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part07.zip.003` / `1owMzO2rr5ZtCw1GcNbMw_smW09ebhTRV` | 94371840 | [file](https://drive.google.com/file/d/1owMzO2rr5ZtCw1GcNbMw_smW09ebhTRV/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part07.zip.004` / `1LREzl5IR5O5-N7bPKUc21gI4_TUHGctx` | 12696806 | [file](https://drive.google.com/file/d/1LREzl5IR5O5-N7bPKUc21gI4_TUHGctx/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part07.zip.parts.json` / `1igYv4hxU7uwKSadao9YH2WR7zSVDD7Iw` | 828 | [file](https://drive.google.com/file/d/1igYv4hxU7uwKSadao9YH2WR7zSVDD7Iw/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part08.zip.001` / `1EOVrK7_6ntdqGmwtItcYIRvejMMbXBep` | 94371840 | [file](https://drive.google.com/file/d/1EOVrK7_6ntdqGmwtItcYIRvejMMbXBep/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part08.zip.002` / `1Le2XNRoi-r4VVkOb-pb55VqpSQiKq0ah` | 94371840 | [file](https://drive.google.com/file/d/1Le2XNRoi-r4VVkOb-pb55VqpSQiKq0ah/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part08.zip.003` / `1wacv6l8bOyxlfaAkLNzIh03Mk64Kz36N` | 94371840 | [file](https://drive.google.com/file/d/1wacv6l8bOyxlfaAkLNzIh03Mk64Kz36N/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part08.zip.004` / `1ruFfC9iG81QTxH0v5-mPPZ1SEIxyzM-p` | 22225083 | [file](https://drive.google.com/file/d/1ruFfC9iG81QTxH0v5-mPPZ1SEIxyzM-p/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part08.zip.parts.json` / `1LXVFyLsB0YWuQ0LzK76EvHLeojZ1LnjM` | 828 | [file](https://drive.google.com/file/d/1LXVFyLsB0YWuQ0LzK76EvHLeojZ1LnjM/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part09.zip.001` / `1a7tK8PiAJVmkEmMBOYxav0yYsTi4cUO_` | 94371840 | [file](https://drive.google.com/file/d/1a7tK8PiAJVmkEmMBOYxav0yYsTi4cUO_/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part09.zip.002` / `1BilQ4rD5VjuGvUxsPn8KrTXD1BYf5baU` | 94371840 | [file](https://drive.google.com/file/d/1BilQ4rD5VjuGvUxsPn8KrTXD1BYf5baU/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part09.zip.003` / `148NCo3aiZRFDTGpm475U_SBl-Jbvkeek` | 94371840 | [file](https://drive.google.com/file/d/148NCo3aiZRFDTGpm475U_SBl-Jbvkeek/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part09.zip.004` / `1cw6l3r3jmUMmE0dUuT7mpT-eoor6O_Vp` | 24765180 | [file](https://drive.google.com/file/d/1cw6l3r3jmUMmE0dUuT7mpT-eoor6O_Vp/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part09.zip.parts.json` / `1ha7Ujzp4t6HoaBNugFCY9XqgcPw4AT0B` | 828 | [file](https://drive.google.com/file/d/1ha7Ujzp4t6HoaBNugFCY9XqgcPw4AT0B/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part10.zip.001` / `18D3XavKCkVxQjqfMJjOPkrOAF3ySy3iq` | 94371840 | [file](https://drive.google.com/file/d/18D3XavKCkVxQjqfMJjOPkrOAF3ySy3iq/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part10.zip.002` / `186Vo7Hbj6XqGTMEYRhzpaQ_Bozhb1GEj` | 94371840 | [file](https://drive.google.com/file/d/186Vo7Hbj6XqGTMEYRhzpaQ_Bozhb1GEj/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part10.zip.003` / `1V_8VzrlfUHsgUZtFE15eP_LuMwwb4Mxd` | 94371840 | [file](https://drive.google.com/file/d/1V_8VzrlfUHsgUZtFE15eP_LuMwwb4Mxd/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part10.zip.004` / `1BUCW7zLHFivS78u1RqcdLYoYpcsxPqDx` | 28245388 | [file](https://drive.google.com/file/d/1BUCW7zLHFivS78u1RqcdLYoYpcsxPqDx/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part10.zip.parts.json` / `1yofPiMJePbrx_ZKc2eMTIgF0XTUNd-Xr` | 828 | [file](https://drive.google.com/file/d/1yofPiMJePbrx_ZKc2eMTIgF0XTUNd-Xr/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part11.zip.001` / `1fLhq2OkjifWpSKzhZpJ3JuAmQEqpc8mN` | 94371840 | [file](https://drive.google.com/file/d/1fLhq2OkjifWpSKzhZpJ3JuAmQEqpc8mN/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part11.zip.002` / `15f7_3lgJCvhU8W6h_vgTJNbZorBy5URg` | 56076269 | [file](https://drive.google.com/file/d/15f7_3lgJCvhU8W6h_vgTJNbZorBy5URg/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `features-mnv3l-v1-part11.zip.parts.json` / `1XaYHa7QxCUqV1T9R2JqGhInlQzSy2TJO` | 486 | [file](https://drive.google.com/file/d/1XaYHa7QxCUqV1T9R2JqGhInlQzSy2TJO/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `RESTORE_GUIDE.md` / `1waG6RPZFM1Mo7TysJ5etBrmd_BDa0lap` | 2599 | [file](https://drive.google.com/file/d/1waG6RPZFM1Mo7TysJ5etBrmd_BDa0lap/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `ayush_slides_DRAFT.pptx` / `1yikehZLBss0qD8NTOpmYPllBaI233W7f` | 646598 | [file](https://docs.google.com/presentation/d/1yikehZLBss0qD8NTOpmYPllBaI233W7f/edit?usp=drivesdk&ouid=104188004537407613399&rtpof=true&sd=true) |
| 2026-11-16 | Ayush / agent | `metadata-supplement.zip` / `173umSeM00BPx4xFqiV6wIBpMjBNEeTEE` | 254301 | [file](https://drive.google.com/file/d/173umSeM00BPx4xFqiV6wIBpMjBNEeTEE/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `backup_integrity_check.json` / `1cNh0JTYWxbDn0_4Ky_Iw-N-PttZyAEhX` | 204 | [file](https://drive.google.com/file/d/1cNh0JTYWxbDn0_4Ky_Iw-N-PttZyAEhX/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `queued-operations-20261116.zip` / `1mpIKpXVnca2Ti1XYUvTUntqtg7a9UBkn` | 7745 | [file](https://drive.google.com/file/d/1mpIKpXVnca2Ti1XYUvTUntqtg7a9UBkn/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `data_facts_verified_20261116.json` / `1P9W3HBjiPGxXm9mFe9Gs-5Bp35awXshD` | 2561 | [file](https://drive.google.com/file/d/1P9W3HBjiPGxXm9mFe9Gs-5Bp35awXshD/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `queued-operations-20261116-v2.zip` / `112mlXmKAVawi0AT4LdwmA19JbUgNpra_` | 7813 | [file](https://drive.google.com/file/d/112mlXmKAVawi0AT4LdwmA19JbUgNpra_/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `demo-fixture-provisional.zip.001` / `1TeyVISaHgDZssnm-XNzCX0nL1z_SbKb4` | 94371840 | [file](https://drive.google.com/file/d/1TeyVISaHgDZssnm-XNzCX0nL1z_SbKb4/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `demo-fixture-provisional.zip.002` / `1YfFgMB35cXHMZwC5w81UpHbwitK5rOlw` | 15436509 | [file](https://drive.google.com/file/d/1YfFgMB35cXHMZwC5w81UpHbwitK5rOlw/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `demo-fixture-provisional.zip.parts.json` / `1mZ7Ri6spb5fkz9o71OyhW91sMyPjk1X5` | 572 | [file](https://drive.google.com/file/d/1mZ7Ri6spb5fkz9o71OyhW91sMyPjk1X5/view?usp=drivesdk) |
| 2026-11-16 | Ayush / agent | `queued-operations-20261116-v3.zip` / `1tJWNAy1utWxqaVF4cc9EWROC8cp2wkQx` | 8170 | [file](https://drive.google.com/file/d/1tJWNAy1utWxqaVF4cc9EWROC8cp2wkQx/view?usp=drivesdk) |

## Durable GPU queue (running/queued, not finished results)

- A-5: `python -m smokesentry.encoder.train --config mnv3l supervision=mil batch_frames=4 num_workers=0 seed=0`, from base `839838f`; up to 20 epochs, AP selection, patience 6 and min-positive offset 180 s from the existing config. CUDA fake-data MIL smoke passed first in a separate run root. The full run is `encoder-mnv3l-s0-20261116`; it will extract validated `mnv3l-v2` and score validation only.
- A-8 follows A-5: existing D-Fire weights, no FIgLib training, predictions for val/check/test, then check-only box AP using public CSV annotations. Output run is `det-yolo11s-dfire-figlib-s0-20261116`. This uses a small operator adapter around existing conversion functions because the conversion CLI's annotation loader is unimplemented. No detector source was edited and no test C8 is queued.
- A-6 frozen follows A-8: existing `--config dinov2s_frozen` image-based MIL trainer, seed 0, batch 4, workers 0, same PR #2 training recipe. It smoke-tests first, trains the existing head on real images, then writes `dinov2s-frozen-v1`, validation C8 and a linear probe. This is slower than M-3's planned cache-head optimization but does not require changing Manav's modules. FT4 and further encoder seeds remain pending.
- A-7 follows A-6: the operator driver uses existing temporal train/predict/eval functions, with a checked 30-configuration E2 command list (10 configurations x 3 temporal seeds). It proceeds only if an encoder meets the sprint's continuation gate (ROC-AUC above 0.5 and fixed F1 differing from the exact always-positive result). This continuation gate does not establish a working model. E3/E4 wait for the leading three-seed E2 group to meet the separate ROC-AUC 0.75/AP 0.65 ranking screens. The encoder choice uses available seed-0 validation AP and is explicitly provisional until the E1 seed comparison. It then selects E3/E4 settings using three-seed validation AP and can run the best four settings on another qualifying cache. It writes `runs/sweep_manifest.csv`, records failed and infeasible-alarm runs, and never scores test. If no encoder passes, it records the honest-negative-result fallback instead of spending GPU time on an unsupported comparison. This does not claim N-2's official launcher is merged or that seed noise is known.
- Status is in `runs/sprint-audit-20261116/a5_state.json`, `a8_state.json`, `a6_state.json`, `a7_state.json`; logs and exit markers are in the GPU project's `logs/sprint-a*.{out.log,err.log,exit}`. Jobs survive SSH disconnects, and a process-scoped idle-sleep request remains active until the queue ends. It does not change display or global power settings. A reboot would require restarting unfinished commands; training checkpoints support resume.
- A separate Mac copier waits for each completed stage and copies run folders, successful-stage feature caches, logs and status off-host into `future-output/` in the backup staging folder. It prevents Mac idle sleep while active and retries transfer disconnects. Its success/failure/negative-exit self-checks passed. New outputs are **not automatically uploaded to Drive**; the current Drive snapshot is explicitly the old artifacts plus drafts. Do not run a second copy of the GPU jobs while the recorded queue is alive.

Windows had a broken Torchvision install whose compiled operators would not import. A fresh copy of the same required `torchvision==0.29.1+cu130` was installed in an isolated operator dependency directory, preserving the old environment. CUDA NMS and MobileNet construction passed there. Torch is `2.14.1+cu130`. Windows CPU verification with GPU hidden passed Ruff and 156 tests for the A-9 code snapshot; Mac verification and GitHub CI additionally cover the A-10 app changes (168 tests).

Operator review additionally verified the cache/encoder checkpoint binding and the actual three-seed DataFrame selection on controlled examples. The Mac copier was checked against successful and negative stage exits, transfer disconnects and SSH poll timeouts; established SSH sessions now have keepalives and a timeout/retry path. The provisional replay fixture (two chunks plus manifest) supplies the three real-fire JPEG/C1/legacy-C5 sequences for integration checks, with no final performance or overlay acceptance claim.

## Report and slides draft (A-11, Nov 16)

- [Data/evaluation/replay report section DRAFT](https://drive.google.com/file/d/1BzpW1RSUgi7AoDgp9m5WQ4eB4i0GLKdt/view?usp=drivesdk), with tables generated from the six legacy C8 files, probe JSON and verified data audit. Every relative source link resolves in the audit bundle. It explains allocation versus indexed counts, weak supervision, ranking/fixed/tuned F1, false-alarm counts and denominators, pTTD, cap infeasibility, and replay acceptance limits.
- [Four editable slides DRAFT](https://drive.google.com/file/d/1yikehZLBss0qD8NTOpmYPllBaI233W7f/view?usp=drivesdk), with two native tables, editable text, source notes and an unaltered HPWREN frame labeled as a saved still. All four exported/imported slide renders were inspected; package/layout checks passed. No PowerPoint application check is claimed. A speaking script of approximately 100–115 seconds accompanies the outline.
- Local artifacts are `runs/sprint-audit-20261116/ayush_report_section_DRAFT.md`, `ayush_slides_DRAFT.md`, `ayush_slides_DRAFT.pptx`, authoring source and four PNG renders in the persistent final-sprint worktree. Presentation SHA-256: `1588a99bfc8c80ac4b7f7b04424590f9386cfd9b5602cfb518e0a21d80c3d02e`.
- The document connector was unavailable, so the report is an editable Markdown draft rather than a native collaborative doc. It is not the final assembled/submitted report. Model results, final operating points, test scoring, cloud labels, latency evidence, Naman/Mansi review and demo acceptance remain pending. The Drive folder remains private.

## Frozen-DINO preflight (A-6, Nov 16)

The actual pretrained `dinov2s_frozen` MIL trainer passed a Windows CPU smoke test on `$SMOKESENTRY_DATA/fake`, in isolated `runs/sprint-smoke-a6-cpu-preflight/`. Command: `python -m smokesentry.encoder.train --config dinov2s_frozen --data-root <data-root>/fake --runs-root runs/sprint-smoke-a6-cpu-preflight --smoke-test supervision=mil batch_frames=4 num_workers=0`, with CUDA hidden and two CPU threads. It completed in 55.23 seconds and downloaded the official DINOv2 ViT-S/14 repository/weights into Torch Hub cache. No xFormers dependency was added; the built-in fallback passed. Fake validation AP is undefined on the four-negative smoke subset and is not reported as a real result.

The updated Windows replay app also passed all 17 app tests in 29.22 seconds and Ruff after deployment of `caa4a3d`. The source code matches the tested Mac/CI branch. This does not replace the still-queued full frozen-DINO training or real validation results. The A-5 operator's fixed-F1 screening flag is explicitly provisional and cannot measure seed noise or establish a final working model; the temporal driver uses C8 values and verified cache/checkpoint identity directly.

## Morning progress (A-8, Nov 16 around 11:35 PT)

Seven real A-5 epochs have completed; training continues under the prescribed AP/patience rule. Epoch durations are approximately 72–78 minutes. Interim training logs show weak validation separation; no final retrained C8 is available yet, so no model-success claim is made.

A real-image detector CPU preflight passed twice on four validation images, confirming actual smoke/fire class names and C6 conversion. To use spare host capacity, A-8 now runs on the workstation CPU in parallel with A-5 (`CUDA_VISIBLE_DEVICES=-1`, two configured operator threads), retaining the fixed confidence/image size/seed and all validators. This is prediction/evaluation only, not detector training. No official latency value is inferred from this small operational check.

A-6 now waits for **both** A-5 completion and A-8 completion, so finishing the parallel CPU stage cannot start a second GPU training job prematurely. The actual two-marker condition passed a controlled check. A-7 still follows A-6. The Mac copier now collects A-8 first, then A-5/A-6/A-7, to copy the independently completed detector outputs promptly. These changes supersede the earlier purely sequential order. Browser access was retried after the status request and still returned “The browser access host is unavailable.”

## Operator snapshot refresh (A-4, Nov 16 around noon PT)

Current remote operator Python and command files, process-scoped sleep guard, and local copier are archived in `queued-operations-20261116-v4.zip` with a per-file SHA-256 manifest. ZIP CRC passes. Private Drive file metadata matches 10,883 bytes and the expected parent folder: [v4 snapshot](https://drive.google.com/file/d/1WmP0CwH7pyoQtZE9VqUXvUi_MDaRUJGT/view?usp=drivesdk). Archive SHA-256: `9ba285ba80edc1b1a08190cb148209dd6694d42206062715f187b946299dc1fa`. This supersedes v3 for restart instructions. The ledger now has 71 verified uploads totaling 3,460,548,526 bytes; no cloud download/hash roundtrip or teammate access is claimed. Eight A-5 epochs are complete and training continues. Detector inference remains active on CPU. No new final C8 is available.
