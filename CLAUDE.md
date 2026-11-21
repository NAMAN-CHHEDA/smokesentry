# AGENTS.md -- rules for AI coding agents in the SmokeSentry repo

## Project
SmokeSentry detects wildfire smoke in HPWREN camera frames (FIgLib dataset).
Pipeline: frame -> 45 tiles (224px, stride 204) -> tile encoder -> cached features
-> temporal model per tile (none/LSTM/GRU/CfC) -> cross-tile transformer -> p(smoke)
-> alarm rule. Detector (YOLO11s) and Grad-CAM only feed the app.
The full design is docs/SYSTEM_DESIGN.html. Read the sections named in your task first.

## Hard rules
1. Never change smokesentry/contracts.py, smokesentry/data/tiling.py, smokesentry/paths.py,
   data/splits/*, or docs/ unless the human explicitly asks in this session.
2. Only edit files inside the folder of the task's owner (see .github/CODEOWNERS)
   plus tests/ and configs/ for that component.
3. All paths come from smokesentry.paths (env var SMOKESENTRY_DATA). No absolute paths.
   Use pathlib so code runs on Windows, macOS and Linux.
4. No magic numbers in code: tile geometry comes from tiling.py; hyperparameters come
   from configs/*.yaml (OmegaConf).
5. Every file written for another stage must pass its validator in contracts.py.
6. Seed everything with smokesentry.utils.seed_everything(seed).
7. Never download data from library code; only from smokesentry/data/download_*.py.
8. Never invent results, metrics or citations. Results only come from
   runs/{run_id}/metrics_{split}.json produced by smokesentry.eval.run_eval.
9. Never tune anything on the test split. Use val.
10. Ask before adding a dependency that is not in requirements.txt.
11. Every commit that changes anything outside CONTEXT.md must also update CONTEXT.md in the
    same commit: add a Change log entry, and update Current state, Who is doing what,
    Results, Decisions, Known issues and Next steps where they changed. Read CONTEXT.md
    before starting any task.
12. When you finish a feature end to end, merge a PR into main, or create something
    teammates need to do their own work (a new script, command, config key, file format,
    workflow or rule), record it in CONTEXT.md in that same PR. Say what it is, the exact
    command to use it, who has to know and what they should do next, and update Current
    state, Who is doing what and Next steps. A merge is an entry too: put its merge commit
    sha in the Change log in the next commit (a commit cannot contain its own sha). Put
    CONTEXT.md changes in the PR branch; never push them straight to main.

## Code style
- Python 3.11, type hints on public functions, short docstrings that state tensor shapes.
- Prefer small functions; no notebooks in the import path.
- Every module gets a test in tests/ that runs on CPU on the fake data in under 1 minute.

## Before you say you are done
- ruff check .            (must pass)
- pytest -q               (must pass)
- Run the module once with --smoke-test on $SMOKESENTRY_DATA/fake.
- If teammates need to know about it, CONTEXT.md says so (rule 12).
- Summarize: files changed, what you ran, anything you were unsure about.
