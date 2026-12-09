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
- The pre-registration commit is `db63e78`; `RESULTS.md` will quote it when the report generator exists.

### Descriptive audit (`02_audit.py`, Step 1 parts)

- **One key per part.** `precheck`, `balance`, `row_order`, `duplicates`, `s1` and `c2st` each write their own key of `results/audit.json`, so parts can be re-run alone. `make audit` runs all implemented parts. The audit writes nothing the policy pipeline reads: its only other output is `data/audit_cache/` (C2ST fold predictions).
- **Balance uses the exact float64 features**, one column at a time, on four populations: all rows, non-visitors, visitors, and rows whose float64 feature vector is unique in the file. Statistics: SMD with the pooled-variance denominator, Welch z of the mean difference, and a decile-bin chi-square with Cramér's V.
  - The Welch z treats rows as independent. Duplicated vectors and the file's arm-pure blocks (below) mean the nominal z somewhat overstates precision; the conclusions here rest on z values far beyond any plausible design effect. A cluster-robust variant can be added if a borderline value ever matters.
  - **Point masses get their own bin.** f5 and f11 put so many rows on a single value that all nine decile edges coincide, and plain decile bins collapse to one bin (no test at all). A value sitting on a decile edge and holding at least 1% of rows is therefore its own bin (`ceu.audit.quantile_bins`).
  - log10 p-values use an asymptotic expansion of the chi-square tail where scipy underflows, so huge statistics still get a finite value.
- **Pre-check re-measure** uses the five public thresholds verbatim, on float64 values, and reports both the unpooled z and the pooled-SE z. The public count pre-check used the pooled SE (for example f7 on all rows: pooled 36.3, unpooled 37.8); the shares match the pre-check.
- **C2ST.** LightGBM with the project's default settings (learning rate 0.05, 63 leaves, at least 200 rows per leaf, up to 2,000 rounds, early stopping after 50 rounds) on the float32 features. Five folds grouped by `fv_key` through a seeded hash; early stopping on an inner 10% split of each training fold, also grouped. Folds never follow file order, which matters because the file is stored in arm-pure blocks. Readouts: the AUC of the pooled out-of-fold predictions with DeLong's SE, the Mann–Whitney null SE and z against 0.5, per-fold AUCs, and the out-of-fold log-loss next to the log-loss of a constant predictor at the treated share (the quantity Criteo's Table 3 compares). A 2M-row timing benchmark with learning rate 0.1 came first; the full run used the default settings. A re-run from scratch gave bit-identical AUCs (deterministic LightGBM, fixed seeds). The fold cache stores the settings and is ignored when they change.
- **S1** uses the 16 (T, D, Y, C) cell counts. They are sufficient statistics, and the sum of n Poisson(1) weights is Poisson(n), so drawing one Poisson count per cell is an exact Poisson bootstrap over users (2,000 replicates); delta-method SEs are reported beside it. The sampling-rate box (q = 1, 0.5, 0.1, 0.05) is recomputed as arithmetic and labelled "not a result".
- **Duplicates** are defined on the float64 `fv_key`: a row is flagged if its feature vector occurs more than once in the file. Keep-first deduplication on all columns is computed twice, on float64 and on float32 features, to explain the public duplicate count. The row-level straddle count uses a seeded 70/30 random row split; the primary split is grouped, so nothing straddles it by construction.

### Step 1 data facts not known before the download

- **The file is stored in 13 arm-pure blocks** (12 treatment switches; `results/audit.json` → `row_order`). Before the download, only the first 6,772 rows were known to be treated (verified, together with the float32 count of 6,766 → 6,749 distinct vectors); in fact the first 5,571,799 rows are treated. Blocks differ sharply in visit, exposure and conversion rates and in the pre-check feature shares; the four consecutive blocks from row 12,546,012 up to row 12,985,566 have visit rates below 0.05%. Row order is never used as a feature, fold or split. Whether blocks map to advertiser tests, and what that means for the design-level imbalance, is a Step 2 question. Using block membership in any estimator would be a deviation from the pre-registration and must be labelled as one.
- **Duplicated feature vectors mostly span several blocks.** Of the 1,185,455 duplicated vectors, 426,309 stay inside one block and the rest occur in two to seven blocks (`results/audit.json` → `row_order.duplicated_vectors_by_blocks_spanned`). Criteo's 2021 paper says v2 sub-sampled every test to the same global treatment ratio so that T cannot be recovered from X (`docs/prior_work.md`). The blocks, the C2ST and this duplicate structure are the Step 2 material for checking that claim on the released file.
- **The public duplicate figure is a float32 artifact.** Akash-420bit read the features as float32; our float32 keep-first reproduces their counts exactly. The exact float64 numbers are in `results/audit.json` → `duplicates` (see `docs/prior_work.md`).
- **Design-level imbalance is broader than f6/f7.** In mean terms, several features besides f6 and f7 stay imbalanced among non-visitors, and the C2ST rejects T ⊥ X among non-visitors too (`results/audit.json` → `balance.summary`, `c2st.nonvisitors`). The Result 0 narrative in Step 2 must use the measured pattern, not the public count pre-check.
