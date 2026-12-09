# Progress log

One line per finished step. Design choices are in `docs/decisions.md`; the analysis plan is fixed in `PREREGISTRATION.md`.

- 2026-12-09, Step 1: Scaffolded the repo (uv, Makefile, CI, ruff, config, licenses). Committed PREREGISTRATION.md (db63e78) before the Parquet conversion and the audit (only the download and its checksum came first). `make data`: SHA-256 verified, streamed to Parquet (float32/int8 plus a float64 `fv_key`, no key collisions), contract test green. Descriptive audit in results/audit.json: precheck, balance (4 populations), row order, duplicates, S1, C2ST (all rows, non-visitors). Prior work and literature re-check in docs/prior_work.md. Next: Step 2 (pipeline simulation, effects under every estimator, footprint test, split, nuisances).
