# SmokeSentry — Project Context
_Last updated: 2026-10-26 03:40 PT (Naman Chheda) — commit 710db97_

<!--
How to update (AGENTS.md rule 11): every commit that changes anything outside this file must also
change this file. "commit <sha>" above is the commit you built on (a commit cannot contain its own
sha). In the Change log, write `pending` for your own commit; the next commit replaces it with the
real short sha. Results are copied from runs/*/metrics_*.json only, never typed from memory.
-->

## Current state
- Works: full starter pipeline on fake data (C1→C8, app, detector, Grad-CAM); `python scripts/smoke_test.py` passes all steps in a fresh GitHub clone (docs/SMOKE_TEST.md, 2026-10-26); CI green on main.
- Running: nothing on real data yet; no real FIgLib, D-Fire or checkpoint exists in the repo or runs/.
- Blocked: real tile labels (masks not public → MIL decision below, not yet implemented in `encoder/train.py`), split file is header-only, FIgLib downloader does not read the HPWREN Tar index.
- Design doc in the repo is still v1.0; the decisions below are not in it yet.

## Deadlines
| What | When |
|---|---|
| Status report (PDF) | Wed Oct 28, 4:59 pm PT |
| Code freeze | Wed Nov 18 |
| Final presentation | Wed Dec 2 |

## Who is doing what right now
| Person | Task IDs | Branch | Status |
|---|---|---|---|
| Naman Chheda | repo setup (12.1), NC-1–NC-3 starter, smoke test + CONTEXT.md | main | starter code merged; NC-4 waits for the mnv3l-v1 feature cache |
| Ayush Gawai | AG-0, AG-2–AG-5, AG-7 | — | starter code for these is on main; real-data progress not reported here yet (Ayush: please update) |
| Manav Patel | MP-1–MP-3 | — | starter code on main; MP-3 (real training) not reported yet (Manav: please update) |
| Mansi Verma | MV-1–MV-3 | — | starter code on main; D-Fire training not reported yet (Mansi: please update) |

## Results so far
Numbers are copied from `runs/*/metrics_*.json` only, never typed from memory.

| run_id | split | F1 | TTD min | notes |
|---|---|---|---|---|
| — | — | — | — | No real-data runs yet. Fake-data smoke runs are not results and are not listed. |

## Decisions log
| Date | Decision | Why |
|---|---|---|
| 2026-10-26 | Ablation runs (E3/E4) set `run_tag=...`; it goes into the run_id before the seed | Without it, e.g. CfC with and without timespans at the same T/seed/day get the same run_id and the second silently overwrites the first |
| 2026-10-26 | Every commit updates CONTEXT.md (AGENTS.md rule 11), enforced by `.githooks/pre-commit` and CI | One shared, current memory for four people and their agents |
| 2026-10-26 | Weak supervision with MIL (image labels; frame score from the tiles, e.g. max over tile logits) for the tile encoder | SmokeyNet's FIgLib masks are not public (logged by Naman; design doc fallback 3) |
| 2026-10-26 | Our own fire-level split instead of SmokeyNet's list | The SmokeyNet split list is unreachable (logged by Naman). Split stays by fire, never by frame |
| 2026-10-26 | Check set = the 9 fires with public boxes | Only these have boxes for the pointing game and detector box mAP (logged by Naman; v1.0 says 10 fires) |
| 2026-10-26 | Design doc v1.1 will carry the fixes found while building the starter code (see Known issues) | Keep the doc the source of truth; v1.1 is not in the repo yet |
| 2026-10-26 | CfC receives timespans as `[B*45, T, d]` instead of `[B*45, T]` | ncps 1.0.1 squeezes `timespans[:, t]`, so `[B*45, T]` crashes; same values, broadcast over units (`temporal/models.py`) |

## Known issues / open questions
- Design doc v1.0 disagrees with the decisions above (split source, 10 vs 9 check fires, MIL) and lacks AGENTS.md rule 11 in section 13.1. Needs v1.1.
- `encoder/train.py` trains only on frames with known tile labels (C3 source 0/1/2). With no masks that is negatives only, so MIL training must be added before MP-3.
- `data/splits/figlib_split_v1.csv` is header-only; `data/download_figlib.py` crawls per-fire folders and does not support the HPWREN Tar index; it has never been run against the real site.
- Doc v1.0 code issues fixed in our code, to fold into v1.1: `windows.py` ignored `dt_clip` and gave dt = 0 to the first real frame after padding; the CfC timespans shape; the detector data YAML needs a machine-specific path (we render a template into `$SMOKESENTRY_DATA/yolo/`); run-id examples disagree (`mnv3l-v1` vs `mnv3l`).
- `.github/CODEOWNERS` still has placeholders (@ayush-gh, ...).
- `httpx` (needed by the app tests) is only installed transitively via ultralytics; Ultralytics downloads `Arial.ttf` on first training even with plots off.
- `run_eval` checks C5 coverage against the C1 of `--data-root`; pass `--data-root` for fake runs.
- CI warns that `actions/checkout@v4` and `actions/setup-python@v5` target the deprecated Node.js 20; bump them when newer majors are available. CI does not run `scripts/smoke_test.py` (tests only).
- Smoke test does not cover: real FIgLib/D-Fire data, pretrained weights, GPU, the app page in a browser (docs/SMOKE_TEST.md "Not tested").

## Change log
| Date | Author | Commit | What changed |
|---|---|---|---|
| 2026-10-26 | Naman Chheda | pending | docs/SMOKE_TEST.md: clean-clone results (all steps a-j pass from a fresh GitHub clone; step k skipped), the bugs fixed, and what is not tested. |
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
1. Everyone: `git pull`, `git config core.hooksPath .githooks`, read this file, run `python scripts/smoke_test.py`.
2. Naman: replace the CODEOWNERS placeholders with real usernames and protect `main` (PRs only, 1 approval, CI must pass).
3. Ayush: commit the fire-level split and the 9-fire check set to `data/splits/figlib_split_v1.csv`; record the D-0 answers in `docs/data_notes.md`; add Tar-index support to the downloader.
4. Manav: add MIL (image-label) training to `encoder/train.py`, then MP-3 (mnv3l seed 0) and MP-4 (`mnv3l-v1` cache).
5. Mansi: download D-Fire, `prepare_dfire`, MV-2 stage-1 training.
6. Naman: design doc v1.1 PR with the decisions and fixes above; NC-4 (none-T1, LSTM-T2) once `mnv3l-v1` exists.
7. All: status report by Wed Oct 28, 4:59 pm PT; every number from a C8 file.

## How to run
```bash
pip install -r requirements.txt && pip install -e .   # in a Python 3.11 venv (README "Setup")
git config core.hooksPath .githooks                    # enable the rule-11 commit check
python scripts/smoke_test.py                           # end-to-end check on temporary fake data
```
Data lives in `SMOKESENTRY_DATA` (set in `.env`, absolute path; fake data in `<that>/fake`).
Run artifacts (checkpoints, C5–C8) go to `runs/{run_id}/` in the repo folder, git-ignored; share
checkpoints via the team Drive folder `SmokeSentry/checkpoints/{run_id}/`.
