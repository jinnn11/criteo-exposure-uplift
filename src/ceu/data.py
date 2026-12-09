"""Schema, the float64 feature-vector key, and column-selective loaders."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ceu.config import load_config, path

FEATURES: list[str] = [f"f{i}" for i in range(12)]
FLAGS: list[str] = ["treatment", "conversion", "visit", "exposure"]
OUTCOMES: list[str] = ["conversion", "visit", "exposure"]  # post-assignment columns
CSV_COLUMNS: list[str] = FEATURES + FLAGS  # header order in the released file

_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def _mix64_array(z: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer on a uint64 array (a bijection of uint64)."""
    z = z ^ (z >> np.uint64(30))
    z = z * _M1
    z = z ^ (z >> np.uint64(27))
    z = z * _M2
    return z ^ (z >> np.uint64(31))


def _mix64_int(z: int) -> int:
    z &= _MASK64
    z ^= z >> 30
    z = (z * 0xBF58476D1CE4E5B9) & _MASK64
    z ^= z >> 27
    z = (z * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def fv_hash(x: np.ndarray, seed: int = 0) -> np.ndarray:
    """uint64 key of each row of a 2-D array of feature values, hashed as float64.

    The key is a chained splitmix64 hash of the IEEE-754 bit patterns of the
    float64 values, so equal float64 vectors always get equal keys. -0.0 is
    mapped to +0.0 and every NaN to one canonical NaN first. Distinct vectors
    collide with probability about n^2 / 2^65 (checked exactly on the real file
    by ``scripts/01_prepare.py``). Pass float64 values: float32 values merge
    distinct vectors.
    """
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError("fv_hash expects a 2-D array (rows x features)")
    xf = np.array(x, dtype=np.float64, order="C", copy=True)
    xf += 0.0  # -0.0 -> +0.0
    nan = np.isnan(xf)
    if nan.any():
        xf[nan] = np.nan  # one canonical NaN bit pattern
    bits = xf.view(np.uint64)
    n, k = bits.shape
    h = np.full(n, _mix64_int(seed + _GOLDEN), dtype=np.uint64)
    for j in range(k):
        salt = np.uint64(((j + 1) * _GOLDEN) & _MASK64)
        h = _mix64_array(h ^ _mix64_array(bits[:, j] + salt))
    return h


def parquet_path():
    return path(load_config()["data"]["parquet"])


def features_f64_path():
    return path(load_config()["data"]["features_f64"])


def load_columns(columns: Sequence[str], source: str = "main") -> pd.DataFrame:
    """Load only the requested columns from the prepared Parquet file.

    ``source="main"`` reads ``criteo.parquet`` (float32 features, int8 flags,
    uint64 ``fv_key``, int32 ``row_id``); ``source="f64"`` reads the exact
    float64 features used by the audit.
    """
    p = parquet_path() if source == "main" else features_f64_path()
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing; run `make data` first")
    table = pq.read_table(p, columns=list(columns), use_threads=True)
    return table.to_pandas(self_destruct=True)


def load_array(column: str, source: str = "main") -> np.ndarray:
    """Load one column as a numpy array."""
    p = parquet_path() if source == "main" else features_f64_path()
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing; run `make data` first")
    col = pq.read_table(p, columns=[column]).column(0)
    return col.to_numpy()
