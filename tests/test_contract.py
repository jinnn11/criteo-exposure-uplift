"""Data contract of the released file (DATA.md). Needs `make data`.

Asserts the SHA-256 of the download, the row count, every contract count, the
derived released-file values to their stated precision, the Parquet schema, and
that the stored fv_key and float32 features agree with the exact float64 values.
"""

import hashlib

import numpy as np
import pyarrow.parquet as pq
import pytest

from ceu.config import RESULTS, load_config, path
from ceu.contract import (
    EXPECTED_COUNTS,
    EXPECTED_DERIVED,
    N_ROWS,
    cell_counts,
    contract_counts,
    derived_values,
)
from ceu.data import FEATURES, FLAGS, fv_hash
from ceu.io import read_json

pytestmark = pytest.mark.slow

CFG = load_config()


def _require(p):
    if not p.exists():
        pytest.fail(f"{p} is missing; run `make data` first")
    return p


@pytest.fixture(scope="module")
def flags():
    p = _require(path(CFG["data"]["parquet"]))
    table = pq.read_table(p, columns=FLAGS)
    return {c: table.column(c).to_numpy() for c in FLAGS}


@pytest.fixture(scope="module")
def counts(flags):
    cells = cell_counts(flags["treatment"], flags["exposure"], flags["visit"], flags["conversion"])
    return contract_counts(cells)


def test_raw_file_sha256():
    raw = _require(path(CFG["data"]["raw_file"]))
    h = hashlib.sha256()
    with open(raw, "rb") as fh:
        while block := fh.read(8 << 20):
            h.update(block)
    assert raw.stat().st_size == CFG["data"]["raw_bytes"]
    assert h.hexdigest() == CFG["data"]["raw_sha256"]


def test_row_count(flags):
    assert flags["treatment"].size == N_ROWS == 13_979_592


@pytest.mark.parametrize("key", list(EXPECTED_COUNTS))
def test_counts(counts, key):
    assert counts[key] == EXPECTED_COUNTS[key]


@pytest.mark.parametrize("key", list(EXPECTED_DERIVED))
def test_derived_values(counts, key):
    expected, decimals = EXPECTED_DERIVED[key]
    assert round(derived_values(counts)[key], decimals) == pytest.approx(expected, abs=1e-12)


def test_flags_are_binary(flags):
    for c in FLAGS:
        assert set(np.unique(flags[c]).tolist()) <= {0, 1}


def test_parquet_schema_and_row_ids():
    p = _require(path(CFG["data"]["parquet"]))
    schema = pq.read_schema(p)
    types = {f.name: str(f.type) for f in schema}
    assert all(types[f] == "float" for f in FEATURES)  # float32
    assert all(types[c] == "int8" for c in FLAGS)
    assert types["fv_key"] == "uint64" and types["row_id"] == "int32"
    row_id = pq.read_table(p, columns=["row_id"]).column(0).to_numpy()
    assert np.array_equal(row_id, np.arange(N_ROWS, dtype=np.int32))


def test_fv_key_and_float32_match_exact_features_on_a_random_sample():
    main = pq.read_table(_require(path(CFG["data"]["parquet"])), columns=FEATURES + ["fv_key"])
    f64 = pq.read_table(_require(path(CFG["data"]["features_f64"])), columns=FEATURES)
    rng = np.random.default_rng(CFG["seed"])
    idx = np.sort(rng.choice(N_ROWS, size=200_000, replace=False))
    x64 = np.column_stack([f64.column(f).to_numpy()[idx] for f in FEATURES])
    x32 = np.column_stack([main.column(f).to_numpy()[idx] for f in FEATURES])
    assert np.array_equal(
        fv_hash(x64, CFG["data"]["fv_hash_seed"]), main.column("fv_key").to_numpy()[idx]
    )
    assert np.array_equal(x64.astype(np.float32), x32)


def test_prepare_step_found_no_fv_key_collisions():
    facts = read_json(_require(RESULTS / "contract.json"))["file_facts"]
    assert facts["fv_key_collisions"] == 0
    assert facts["null_values"] == 0 and facts["nan_values"] == 0
    assert facts["rows"] == N_ROWS
