#!/usr/bin/env python3
"""CLI wrapper for M-6 E1 / encoder comparison analysis.

python scripts/analyze_e1.py --runs-root runs --out-dir docs/e1_analysis
"""

from __future__ import annotations

from smokesentry.encoder.e1_analysis import main

if __name__ == "__main__":
    main()
