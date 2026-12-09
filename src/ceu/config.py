"""Configuration loading, repository paths and thread caps."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "default.yaml"
RESULTS = ROOT / "results"

_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def set_thread_caps(n: int) -> None:
    """Cap BLAS/OpenMP/pyarrow threads. Call before heavy numeric work.

    Environment variables only take effect for libraries not yet loaded, so
    scripts also export them from the Makefile; threadpoolctl and pyarrow are
    capped at runtime here as well.
    """
    for var in _THREAD_VARS:
        os.environ[var] = str(n)
    try:
        import pyarrow as pa

        pa.set_cpu_count(n)
        pa.set_io_thread_count(n)
    except ImportError:  # pragma: no cover
        pass
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(n)
    except ImportError:  # pragma: no cover
        pass


@lru_cache(maxsize=1)
def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH) as fh:
        return yaml.safe_load(fh)


def path(rel: str) -> Path:
    """Resolve a repository-relative path from the config."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p
