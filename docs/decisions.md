# Design decisions

Choices made while building the pipeline that the pre-registration does not fix, with the reason for each. Newest entries are appended per build step.

## Step 1 (9 Dec 2026): scaffold, data, pre-registration, descriptive audit

### Environment

- **Python 3.12.15 with uv**, dependencies resolved on 9 Dec 2026 and locked in `uv.lock`: numpy 2.5.5, pandas 3.1.2, pyarrow 26.0.1, scipy 1.18.1, scikit-learn 1.9.1 (pinned `<1.10` so EconML can be added later), lightgbm 4.7.0, statsmodels 0.15.0, matplotlib 3.11.2, pyyaml 6.0.4; dev: pytest 9.2.0, ruff 0.17.6. EconML and scikit-uplift are optional cross-checks and are not installed yet.
- **Five threads everywhere** (LightGBM `num_threads`, BLAS/OpenMP variables, pyarrow's CPU pool). The M3 Pro has 5 performance cores, one thread for each, which leaves the other cores free for other work. `ceu/__init__.py` sets the variables before numpy loads; the Makefile exports them too.
- CI (`.github/workflows/ci.yml`): uv 0.13.0 via pipx, `uv sync --frozen`, ruff check and format check, `pytest -m "not slow"`.

### Data preparation

- **Source:** Criteo's Hugging Face copy, `curl -L`, size and SHA-256 checked before the file is moved into place (`scripts/download_data.sh`). The landing page's own link is dead.
- **No uncompressed CSV is ever written.** `01_prepare.py` streams the `.gz` through pyarrow's CSV reader in 64 MiB blocks. The 311 MB `.gz` is kept so the contract test can re-check its hash; any stray `data/raw/*.csv` is deleted after a successful conversion.
- **Two Parquet files.** `criteo.parquet` holds what models need: `row_id` (int32, original file order), `f0`–`f11` as float32, the four flags as int8, and `fv_key`. `features_f64.parquet` holds the exact float64 features in the same row order, for the audit only: float32 merges distinct values, and threshold indicators such as "f4 above its minimum" must be computed on the exact values.
- **`fv_key` is our own hash, not pandas'.** It is a chained splitmix64 hash of the twelve float64 bit patterns (−0.0 mapped to +0.0, NaNs canonicalized), implemented in numpy in `ceu.data.fv_hash`. The grouped split, the duplicate profile and the cluster bootstrap depend on this key, so it must not change with a pandas version. `01_prepare.py` checks it exactly: after sorting by key, every pair of adjacent rows with equal keys must have bit-identical float64 vectors.
- **Results files of the data step:** `results/contract.json` (the 16 (T, D, Y, C) cell counts, the contract counts and derived values, file facts) and `results/manifest.json` (provenance hashes). The cell counts are sufficient statistics for every marginal quantity, including the S1 Poisson bootstrap.
- **The contract test fails, not skips, when the data is missing.** It is marked `slow`, so CI deselects it; locally, a skipped contract would read as green.

### Pre-registration timing

- `PREREGISTRATION.md` was committed before the local data conversion and before anything in `02_audit.py` was run. This is stricter than required (before `02_audit.py`). It says openly that it follows the public count pre-checks and the reading of public analyses.
