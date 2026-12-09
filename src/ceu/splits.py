"""The grouped split: every float64 feature-vector key goes wholly to one split.

Codes per row (file order): 0 = fit (training minus validation), 1 = validation,
2 = evaluation. A key is in evaluation if hash_unit(key, salt) < eval_share; a
training key is in validation if hash_unit(key, salt + 1) < val_share_of_train. Both
are deterministic functions of the key, so identical feature vectors never straddle.
"""

from __future__ import annotations

import numpy as np

from ceu.audit import hash_unit

FIT, VAL, EVAL = 0, 1, 2


def assign_split(
    keys: np.ndarray, salt: int, eval_share: float, val_share_of_train: float
) -> np.ndarray:
    is_eval = hash_unit(keys, salt) < eval_share
    is_val = ~is_eval & (hash_unit(keys, salt + 1) < val_share_of_train)
    return np.where(is_eval, EVAL, np.where(is_val, VAL, FIT)).astype(np.int8)


def straddling_groups(keys: np.ndarray, split: np.ndarray) -> int:
    """Number of feature-vector groups whose rows sit in more than one split."""
    order = np.lexsort((split, keys))
    k, s = keys[order], split[order]
    same_key = k[1:] == k[:-1]
    return int(np.unique(k[1:][same_key & (s[1:] != s[:-1])]).size)
