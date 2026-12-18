#!/usr/bin/env python3
"""Run MixStem from a checkout.

    python run.py            # desktop window (pywebview)
    python run.py --web      # browser only, for development

A shim: the launcher itself lives in :mod:`mixstem.run` so that an app bundle, which has no
repo root to run a loose script from, imports the same entry point.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mixstem.run import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
