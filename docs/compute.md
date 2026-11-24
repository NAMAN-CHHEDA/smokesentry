# Backup compute: Colab (task S-1, owner Mansi)

The GPU workstation (Ayush) is the main machine. This page is the backup so any teammate can run
a temporal head when that machine is busy or unreachable. Temporal heads train on cached C4
features only, so a free or Pro Colab GPU is enough; encoder training and feature extraction stay
on the workstation.

SJSU HPC: `scripts/hpc/train_temporal.sbatch` is a template only. Nobody on the team has
confirmed an HPC account with GPU quota (sprint plan Q4), so Colab is the documented path.

## What you need
- A Google account with Colab (free works; Pro gives longer sessions and faster GPUs).
- Edit or view access to the team Drive folder `SmokeSentry/` (Ayush shares it). In Drive:
  right-click it > Organize > Add shortcut > My Drive, so Colab sees it at
  `/content/drive/MyDrive/SmokeSentry`.
- On Drive: `SmokeSentry/index/frames.parquet` and `SmokeSentry/features/{encoder_id}/`
  (uploaded by A-4 / A-5). If they are missing, Colab cannot train on real data yet.
- A GitHub fine-grained token with read access to `NAMAN-CHHEDA/smokesentry`
  (GitHub > Settings > Developer settings > Fine-grained tokens). It is typed at a prompt and
  never saved in the notebook.

## Steps
1. Open `scripts/colab_setup.ipynb` in Colab (File > Open notebook > GitHub, or upload it).
2. Runtime > Change runtime type > T4 GPU.
3. Run sections 1 and 2: clone (paste the token) and install.
4. Section 3 mounts Drive and sets `SMOKESENTRY_DATA=/content/data`. Data is read from the VM
   disk, not from Drive, because reading thousands of small files from Drive is slow.
5. Section 4 runs the fake-data check: `make_fake_data.py`, a `--smoke-test` temporal run and
   `pytest`. Stop if anything fails and post the error.
6. Section 5 copies `index/` and `features/{ENCODER_ID}/` from Drive to `/content/data`.
7. Section 6 trains one temporal head and prints the time. Section 6b writes C5 and C8 on val
   (`temporal.predict --split val`, `eval.run_eval --split val --tune-on-val`). Never run test
   here; the held-out evaluation is A-9, once, on the workstation.
8. Section 7 copies `runs/{run_id}/` to `SmokeSentry/runs/` on Drive. Add one line to
   CONTEXT.md (what, run_id, date, who, Drive path). The VM and its `runs/` disappear when the
   runtime stops.

The same commands as plain shell, for any Linux machine with a GPU:

```bash
git clone https://github.com/NAMAN-CHHEDA/smokesentry && cd smokesentry
pip install -r requirements.txt && pip install -e .
export SMOKESENTRY_DATA=$PWD/../data        # holds index/ and features/{encoder_id}/
python scripts/make_fake_data.py
python -m smokesentry.temporal.train --smoke-test --data-root $SMOKESENTRY_DATA/fake encoder_id=fake-mnv3l temporal=cfc T=4
python -m smokesentry.temporal.train encoder_id=mnv3l-v2 temporal=cfc T=4 seed=0
python -m smokesentry.temporal.predict --run runs/<run_id> --split val
python -m smokesentry.eval.run_eval --run runs/<run_id> --split val --tune-on-val
```

## Measured run times
Fill in from section 6 of the notebook; do not estimate.

| date | who | GPU | encoder_id | run | train minutes |
|---|---|---|---|---|---|
| | | | | | |

Checked so far: the fake-data `--smoke-test` temporal run (cfc, T = 4) finishes in seconds on
CPU. No real-data Colab run has been done yet, because the feature caches are not on Drive.

## Done when
Another teammate (not Ayush) follows this page and finishes one real temporal run, and its time
is in the table above.
