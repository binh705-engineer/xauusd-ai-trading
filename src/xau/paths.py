"""Shared paths.

Data, models and reports live in the main checkout's data/ folder so that every
git worktree (used for parallel coding sessions) reads the same files. Override
with XAU_DATA_DIR.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _main_checkout() -> Path:
    try:
        common = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=REPO, capture_output=True, text=True, check=True,
        ).stdout.strip()
        return Path(common).parent
    except Exception:
        return REPO


DATA = Path(os.environ.get("XAU_DATA_DIR", _main_checkout() / "data"))
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
MACRO = DATA / "macro"
ARTIFACTS = DATA / "artifacts"  # trained models, predictions, reports
for _p in (RAW, PROCESSED, MACRO, ARTIFACTS):
    _p.mkdir(parents=True, exist_ok=True)
