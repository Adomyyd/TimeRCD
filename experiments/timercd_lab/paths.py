from __future__ import annotations

import os
from pathlib import Path

EXPERIMENTS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENTS_ROOT.parent


def configure_environment() -> None:
    """Make imports and repository-relative assets independent of the launch directory."""
    os.environ.setdefault("MALLOC_ARENA_MAX", "2")
    os.environ.setdefault("MALLOC_TRIM_THRESHOLD_", "131072")
    os.environ.setdefault("MALLOC_MMAP_THRESHOLD_", "131072")


def resolve_repo_path(path: str | os.PathLike[str]) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPO_ROOT / value
