#!/usr/bin/env python3
"""CLI wrapper for M-6 E1 / encoder comparison analysis.

One-seed proxy (approved cut-line comparison; default):

python scripts/analyze_e1.py --mode proxy --runs-root runs --out-dir docs/e1_analysis

Broader discovery (not a finished formal 3×3 unless *-e1 metrics exist):

python scripts/analyze_e1.py --mode discover --runs-root runs --out-dir docs/e1_analysis
"""

from __future__ import annotations

from smokesentry.encoder.e1_analysis import main

if __name__ == "__main__":
    main()
