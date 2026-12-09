"""Unit tests for the float64 feature-vector key and the contract arithmetic."""

import numpy as np
import pytest

from ceu.contract import (
    EXPECTED_COUNTS,
    EXPECTED_DERIVED,
    cell_counts,
    check_contract,
    contract_counts,
    derived_values,
)
from ceu.data import fv_hash


def test_fv_hash_equal_vectors_get_equal_keys():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(1000, 12))
    x2 = np.vstack([x, x[::-1]])
    h = fv_hash(x2)
    assert h.dtype == np.uint64
    assert np.array_equal(h[:1000], h[1000:][::-1])


def test_fv_hash_distinct_vectors_get_distinct_keys():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200_000, 12))
    assert np.unique(fv_hash(x)).size == 200_000


def test_fv_hash_one_ulp_and_column_order_matter():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(5, 12))
    y = x.copy()
    y[0, 7] = np.nextafter(y[0, 7], np.inf)
    z = x[:, ::-1].copy()
    hx, hy, hz = fv_hash(x), fv_hash(y), fv_hash(z)
    assert hx[0] != hy[0]
    assert np.array_equal(hx[1:], hy[1:])
    assert np.all(hx != hz)


def test_fv_hash_canonicalizes_signed_zero_and_nan():
    a = np.zeros((2, 12))
    a[1, 4] = -0.0
    h = fv_hash(a)
    assert h[0] == h[1]
    b = np.ones((2, 12))
    b[0, 2] = np.nan
    b[1, 2] = -np.float64(np.nan)  # different NaN bit pattern
    h = fv_hash(b)
    assert h[0] == h[1]


def test_float32_merges_vectors_that_float64_keeps_apart():
    # Two values one float64 ulp apart round to the same float32.
    v = 12.616364906986497
    x = np.full((2, 12), v)
    x[1, 0] = np.nextafter(v, np.inf)
    assert fv_hash(x)[0] != fv_hash(x)[1]
    x32 = x.astype(np.float32).astype(np.float64)
    assert fv_hash(x32)[0] == fv_hash(x32)[1]


def test_fv_hash_known_values_are_stable():
    # Pinned so a refactor cannot silently change the grouped split.
    x = np.vstack([np.zeros(12), np.arange(12, dtype=np.float64)])
    assert fv_hash(x).tolist() == KNOWN_HASHES


def test_fv_hash_rejects_1d_input():
    with pytest.raises(ValueError):
        fv_hash(np.zeros(12))


def test_spec_counts_reproduce_spec_derived_values():
    derived = derived_values(EXPECTED_COUNTS)
    assert check_contract(EXPECTED_COUNTS, derived) == []
    assert set(EXPECTED_DERIVED) <= set(derived)


def test_check_contract_flags_a_wrong_count():
    counts = dict(EXPECTED_COUNTS)
    counts["exposed_control"] = 1
    assert any("exposed_control" in p for p in check_contract(counts, derived_values(counts)))


def test_cell_counts_and_contract_counts_on_a_toy():
    t = np.array([1, 1, 1, 0, 0, 1], dtype=np.int8)
    d = np.array([1, 0, 0, 0, 0, 1], dtype=np.int8)
    y = np.array([1, 1, 0, 1, 0, 0], dtype=np.int8)
    c = np.array([1, 0, 0, 0, 0, 0], dtype=np.int8)
    cells = cell_counts(t, d, y, c)
    assert sum(cells.values()) == 6
    assert cells["T1D1Y1C1"] == 1 and cells["T0D0Y1C0"] == 1 and cells["T1D1Y0C0"] == 1
    k = contract_counts(cells)
    assert k["treated"] == 4 and k["control"] == 2
    assert k["exposed"] == 2 and k["exposed_and_visit"] == 1 and k["exposed_and_conversion"] == 1
    assert k["visits_treated"] == 2 and k["visits_control"] == 1
    assert k["conversion_without_visit"] == 0


KNOWN_HASHES: list[int] = [1884418509357552987, 13540267740940691175]
