# FIgLib dataset statistics (task AG-6)

Written for: the team, for the status report's data section.

All numbers are copied exactly from CONTEXT.md "FOR THE REPORT", which copied them from script
output on the GPU machine (Ayush's workstation; ask Ayush for access) on 2026-10-26. Do not edit
them by hand; re-run the scripts and copy the new output.

- **Split counts:** stdout of `python -m smokesentry.data.make_split` (526 folders on the HPWREN
  Tar index). The split itself is committed as `data/splits/figlib_split_v1.csv`.
- **Frame counts:** `index/stats.json` in that machine's data root, written by
  `python -m smokesentry.data.stats`.

## How the split was made

The split is by fire, not by frame; the rule is in `smokesentry/data/make_split.py`:

1. **omitted:** the camera name ends in `-m` (monochrome), or the folder name has no parseable
   year.
2. **check:** the fire has public HPWREN-BB boxes (the CSV label index). The same fire's other
   cameras go to check too. Never trained on.
3. **test2:** sequences from 2022 onward. Never trained or tuned on.
4. **train / val / test:** every other (2016–2021) fire is assigned by SHA-256 of its fire key
   with seed 255, at 60/20/20. The fire key is the folder name minus the camera, so all cameras
   of one fire share a split.

## Sequences per split

| split | sequences |
|---|---|
| train | 177 |
| val | 64 |
| test | 57 |
| check | 9 |
| test2 | 193 |
| omitted | 26 |

## Frames per split

From `index/stats.json` (2026-10-26). 524 fires had at least one indexed frame. Two sequences
from the table above are absent here:

- `20200831_FIRE_wc-n-mobo-c` (train): no usable filenames.
- `20250123_GilmanFire_tdllns-mobo-c` (test2): the tarball was 150 bytes.

| split | fires | frames | positive frames | positive share | fires with missing frames |
|---|---|---|---|---|---|
| train | 176 | 13777 | 6946 | 0.5041736227045075 | 47 |
| val | 64 | 5116 | 2576 | 0.5035183737294762 | 10 |
| test | 57 | 4488 | 2284 | 0.5089126559714795 | 15 |
| check | 9 | 609 | 309 | 0.5073891625615764 | 3 |
| test2 | 192 | 15440 | 7846 | 0.508160621761658 | 15 |
| omitted | 26 | 2017 | 1040 | 0.5156172533465543 | 8 |

**Overall:** 41447 frames, positive share 0.5066952976089946, and 98 fires with at least one
missing frame.

## Figures

Both are on the GPU machine, not in git:

- `index/figures/frames_per_split.png`
- `index/figures/missing_frames.png`

Copy them into the report from there.

## Notes for the report

- **This split differs from SmokeyNet's.** Its fires and counts differ, for example 177 / 64 / 57
  versus SmokeyNet's 144 / 64 / 62. So our numbers are not directly comparable to SmokeyNet's
  published F1 and TTD; say so next to any comparison.
- **The split is nearly balanced.** Positive share is about 0.50 in every split. A model that
  calls every frame smoke would score F1 = 2p / (1 + p). On val that is 0.6697867914716589,
  computed from val's positive share. Report it as the trivial baseline next to every F1.
