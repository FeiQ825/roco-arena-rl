from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SIBLING = ROOT.parent / "roco-arena"
if not os.environ.get("ROCO_ARENA_ROOT") and (SIBLING / "data").exists():
    os.environ["ROCO_ARENA_ROOT"] = str(SIBLING)
if (SIBLING / "src").exists() and str(SIBLING / "src") not in sys.path:
    sys.path.insert(0, str(SIBLING / "src"))


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    return tmp_path_factory.mktemp("roco_rl") / "roco.db"
