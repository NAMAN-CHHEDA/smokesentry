## Task ID

Closes: <!-- e.g. NC-2 -->

## What changed

<!-- 2-5 bullets. Keep PRs under ~400 changed lines. -->

-

## How tested

<!-- Paste the output of the commands you ran. -->

```
ruff check .

pytest -q

```

Smoke test run (if the module has one): <!-- command + last lines of output -->

## Contracts touched

- [ ] No
- [ ] Yes: `contracts.py`, `tiling.py`, `paths.py`, `data/splits/*` or `docs/` changed. All four
      of us must approve, and `docs/SYSTEM_DESIGN.html` is updated in this same PR.

## Checklist

- [ ] No data, checkpoints, `.parquet`, `.npz` or `.env` committed
- [ ] No numbers typed into the report or README by hand (they come from C8 files)
- [ ] Nothing tuned on the test split
