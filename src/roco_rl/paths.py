"""Locate the sibling ``roco-arena`` checkout that owns official data and rules."""

from __future__ import annotations

import os
from pathlib import Path


def _valid_root(path: Path) -> bool:
    return ((path / "data").is_dir()
            and (path / "configs").is_dir()
            and (path / "src" / "roco_arena").is_dir())


def ensure_roco_arena_root() -> Path:
    """Set ``ROCO_ARENA_ROOT`` before importing ``roco_arena``.

    Resolution order:
      1. existing ROCO_ARENA_ROOT
      2. cwd and its parents: ``roco-arena`` / ``../roco-arena``
      3. repository sibling: ``../roco-arena`` from this checkout
    """
    env = os.environ.get("ROCO_ARENA_ROOT")
    if env:
        p = Path(env).expanduser().resolve()
        if _valid_root(p):
            return p
        raise RuntimeError(f"ROCO_ARENA_ROOT does not look like roco-arena: {p}")

    candidates: list[Path] = []
    here = Path(__file__).resolve()
    # src/roco_rl/paths.py -> repo root (parents[2]); sibling checkout is ../roco-arena
    repo_root = here.parents[2]
    candidates.extend([
        repo_root / "roco-arena",
        repo_root.parent / "roco-arena",
    ])
    cwd = Path.cwd().resolve()
    candidates.extend([cwd / "roco-arena", cwd.parent / "roco-arena"])
    candidates.extend(p / "roco-arena" for p in cwd.parents)

    seen: set[Path] = set()
    for cand in candidates:
        try:
            cand = cand.resolve()
        except OSError:
            continue
        if cand in seen:
            continue
        seen.add(cand)
        if _valid_root(cand):
            os.environ["ROCO_ARENA_ROOT"] = str(cand)
            return cand
    raise RuntimeError(
        "Cannot find roco-arena checkout. Set ROCO_ARENA_ROOT=/path/to/roco-arena "
        "or clone it next to this repository."
    )
