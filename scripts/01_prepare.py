#!/usr/bin/env python
"""Convert the released csv.gz to Parquet and check the data contract.

Outputs
- data/interim/criteo.parquet: row_id (int32, original file order), f0..f11 (float32),
  treatment/conversion/visit/exposure (int8), fv_key (uint64 hash of the float64 features).
- data/interim/features_f64.parquet: row_id and the exact float64 features (audit only).
- results/contract.json: the 16 (T, D, Y, C) cell counts, the contract counts and
  derived values (DATA.md), and file facts (ordering, distinct vectors, fv_key collision check).
- results/manifest.json: provenance (source URL, sizes, SHA-256 of raw and Parquet files).

The CSV is streamed straight from the .gz, so no uncompressed copy is ever written.
"""

from __future__ import annotations

import ceu  # noqa: F401  (sets thread caps before numpy loads)

# isort: split
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from ceu.config import RESULTS, load_config, path, set_thread_caps
from ceu.contract import cell_counts, check_contract, contract_counts, derived_values
from ceu.data import CSV_COLUMNS, FEATURES, FLAGS, fv_hash
from ceu.io import read_json, write_json


def sha256_file(p: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def convert(raw: Path, out_main: Path, out_f64: Path, block_bytes: int, seed: int) -> dict:
    read_opts = pacsv.ReadOptions(block_size=block_bytes, use_threads=True)
    convert_opts = pacsv.ConvertOptions(
        column_types={**{f: pa.float64() for f in FEATURES}, **{c: pa.int8() for c in FLAGS}},
        strings_can_be_null=False,
        quoted_strings_can_be_null=False,
    )
    stream = pa.CompressedInputStream(pa.OSFile(str(raw), "rb"), "gzip")
    reader = pacsv.open_csv(stream, read_options=read_opts, convert_options=convert_opts)
    if reader.schema.names != CSV_COLUMNS:
        raise ValueError(f"Unexpected header {reader.schema.names}")

    main_schema = pa.schema(
        [("row_id", pa.int32())]
        + [(f, pa.float32()) for f in FEATURES]
        + [(c, pa.int8()) for c in FLAGS]
        + [("fv_key", pa.uint64())]
    )
    f64_schema = pa.schema([("row_id", pa.int32())] + [(f, pa.float64()) for f in FEATURES])
    out_main.parent.mkdir(parents=True, exist_ok=True)
    tmp_main = out_main.with_suffix(".parquet.tmp")
    tmp_f64 = out_f64.with_suffix(".parquet.tmp")
    w_main = pq.ParquetWriter(tmp_main, main_schema, compression="zstd")
    w_f64 = pq.ParquetWriter(tmp_f64, f64_schema, compression="zstd")

    keys, keys32, flags = [], [], {c: [] for c in FLAGS}
    offset = nulls = nans = 0
    for batch in reader:
        n = batch.num_rows
        nulls += sum(batch.column(name).null_count for name in CSV_COLUMNS)
        x = np.column_stack([batch.column(f).to_numpy(zero_copy_only=False) for f in FEATURES])
        nans += int(np.isnan(x).sum())
        key = fv_hash(x, seed)
        x32 = x.astype(np.float32)
        key32 = fv_hash(x32.astype(np.float64), seed)
        row_id = pa.array(np.arange(offset, offset + n, dtype=np.int32))
        w_main.write_batch(
            pa.record_batch(
                [row_id]
                + [pa.array(x32[:, j]) for j in range(len(FEATURES))]
                + [batch.column(c) for c in FLAGS]
                + [pa.array(key)],
                schema=main_schema,
            )
        )
        w_f64.write_batch(
            pa.record_batch([row_id] + [batch.column(f) for f in FEATURES], schema=f64_schema)
        )
        keys.append(key)
        keys32.append(key32)
        for c in FLAGS:
            flags[c].append(batch.column(c).to_numpy(zero_copy_only=False).astype(np.int8))
        offset += n
    w_main.close()
    w_f64.close()
    tmp_main.replace(out_main)
    tmp_f64.replace(out_f64)
    return {
        "rows": offset,
        "nulls": nulls,
        "nans": nans,
        "keys": np.concatenate(keys),
        "keys32": np.concatenate(keys32),
        "flags": {c: np.concatenate(v) for c, v in flags.items()},
    }


def exact_collision_check(keys: np.ndarray, f64_path: Path) -> dict:
    """Equal keys must mean equal float64 vectors. Checked on adjacent rows after sorting."""
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    same_key = sk[1:] == sk[:-1]
    differs = np.zeros(same_key.shape, dtype=bool)
    for f in FEATURES:
        col = pq.read_table(f64_path, columns=[f]).column(0).to_numpy() + 0.0
        bits = col[order].view(np.uint64)
        differs |= bits[1:] != bits[:-1]
    collisions = int((same_key & differs).sum())
    return {"adjacent_equal_key_pairs": int(same_key.sum()), "collisions": collisions}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-convert even if outputs exist")
    args = ap.parse_args()

    cfg = load_config()
    set_thread_caps(cfg["threads"])
    dcfg = cfg["data"]
    raw = path(dcfg["raw_file"])
    out_main, out_f64 = path(dcfg["parquet"]), path(dcfg["features_f64"])
    contract_json = RESULTS / "contract.json"

    if (
        not args.force
        and out_main.exists()
        and out_f64.exists()
        and contract_json.exists()
        and not read_json(contract_json).get("contract_violations")
        and read_json(contract_json).get("file_facts", {}).get("fv_key_collisions") == 0
    ):
        print(f"Outputs exist and the contract passed; skipping (use --force). {out_main}")
        return 0

    t0 = time.time()
    if not raw.exists():
        print(f"{raw} is missing; run scripts/download_data.sh first", file=sys.stderr)
        return 1
    raw_sha = sha256_file(raw)
    raw_bytes = raw.stat().st_size
    if raw_sha != dcfg["raw_sha256"] or raw_bytes != dcfg["raw_bytes"]:
        print(f"Raw file hash/size mismatch: {raw_sha} {raw_bytes}", file=sys.stderr)
        return 1
    print(f"SHA-256 verified ({raw_sha}); converting ...", flush=True)

    res = convert(raw, out_main, out_f64, dcfg["csv_block_bytes"], dcfg["fv_hash_seed"])
    t_convert = time.time() - t0
    print(f"Converted {res['rows']:,} rows in {t_convert:.0f}s", flush=True)

    keys, keys32, fl = res["keys"], res["keys32"], res["flags"]
    coll = exact_collision_check(keys, out_f64)
    t, d, y, c = fl["treatment"], fl["exposure"], fl["visit"], fl["conversion"]
    cells = cell_counts(t, d, y, c)
    counts = contract_counts(cells)
    derived = derived_values(counts)
    problems = check_contract(counts, derived)

    first_control = int(np.argmax(t == 0))
    head = first_control  # rows before the first control row are all treated
    uniq, cnt = np.unique(keys, return_counts=True)
    file_facts = {
        "rows": res["rows"],
        "null_values": res["nulls"],
        "nan_values": res["nans"],
        "first_control_row_index": first_control,
        "leading_treated_rows": head,
        "distinct_fv64_in_leading_rows": int(np.unique(keys[:head]).size),
        "distinct_fv32_in_leading_rows": int(np.unique(keys32[:head]).size),
        "distinct_fv64": int(uniq.size),
        "distinct_fv32_hash_based": int(np.unique(keys32).size),
        "rows_in_duplicated_fv64": int(cnt[cnt > 1].sum()),
        "fv_key_collisions": coll["collisions"],
        "fv_key_adjacent_equal_key_pairs": coll["adjacent_equal_key_pairs"],
    }
    contract = {
        "description": "Released-file data contract (see DATA.md). Released-file values only.",
        "cells_TDYC": cells,
        "counts": counts,
        "derived_released_file": derived,
        "contract_violations": problems,
        "file_facts": file_facts,
    }
    write_json(contract, contract_json)

    manifest_path = RESULTS / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    manifest["raw"] = {
        "url": dcfg["raw_url"],
        "file": dcfg["raw_file"],
        "bytes": raw_bytes,
        "sha256": raw_sha,
    }
    manifest["parquet"] = {
        "file": dcfg["parquet"],
        "bytes": out_main.stat().st_size,
        "sha256": sha256_file(out_main),
        "rows": res["rows"],
        "pyarrow": pa.__version__,
        "note": "Parquet bytes depend on the pyarrow version; the contract counts do not.",
    }
    manifest["features_f64"] = {
        "file": dcfg["features_f64"],
        "bytes": out_f64.stat().st_size,
        "sha256": sha256_file(out_f64),
    }
    write_json(manifest, manifest_path)

    # No uncompressed CSV is written by this pipeline; remove one if it was made by hand.
    for stray in path("data/raw").glob("*.csv"):
        stray.unlink()
        print(f"Removed uncompressed copy {stray}")

    print(f"Contract violations: {problems or 'none'}; fv_key collisions: {coll['collisions']}")
    print(f"Done in {time.time() - t0:.0f}s")
    return 1 if problems or coll["collisions"] else 0


if __name__ == "__main__":
    sys.exit(main())
