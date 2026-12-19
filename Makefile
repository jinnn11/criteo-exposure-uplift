SHELL := /bin/bash
UV ?= $(shell command -v uv 2>/dev/null || echo /opt/homebrew/bin/uv)
PY := $(UV) run python

# Thread caps: BLAS/OpenMP/LightGBM use at most 5 threads (configs/default.yaml: threads), leaving the other cores free.
THREADS ?= 5
export OMP_NUM_THREADS := $(THREADS)
export OPENBLAS_NUM_THREADS := $(THREADS)
export MKL_NUM_THREADS := $(THREADS)
export VECLIB_MAXIMUM_THREADS := $(THREADS)
export NUMEXPR_NUM_THREADS := $(THREADS)

.PHONY: help setup data audit audit-file sim train fit select score evaluate robust robust-r6 figures demo report all test test-slow lint format fresh-check

help:
	@echo "make setup      uv sync (Python 3.12, locked dependencies)"
	@echo "make data       download + SHA-256 check + Parquet conversion + contract test"
	@echo "make audit      Result 0: audit-file, then sim"
	@echo "make audit-file Result 0 audit on the released file (results/audit.json)"
	@echo "make sim        simulation grid and its second calibration (results/pipeline_sim.json; cached)"
	@echo "make train      fit, then select, then score (below)"
	@echo "make fit        grouped split, nuisance models, learners P5-P8 (results/learners.json)"
	@echo "make select     ITT* on validation, then P9-P11, then tau_c* (results/selection.json)"
	@echo "make score      score the evaluation set once (data/scores/eval_scores.parquet)"
	@echo "make evaluate   H1, H2, R2 and S3 on the evaluation set, 2,000 paired bootstrap replicates"
	@echo "                (results/headline.json, bootstrap_ci.json, r2.json, replication_fl.json)"
	@echo "make robust-r6  R6: two extra split seeds, refitting the headline models (~20 min)"
	@echo "make robust     R1, R3, R5, R7-R9, S4 and the summary table (results/robustness/); cached sums"
	@echo "make figures    figures from results/*.json; reach_share's hexbin also needs data/scores/ (make score)"
	@echo "make demo       docs/data/curves.json for the budget planner in docs/"
	@echo "make report     generated sections of DATA.md, RESULTS.md and README.md from results/*.json"
	@echo "make test       unit tests on synthetic data (pytest -m 'not slow')"
	@echo "make test-slow  tests on the download and on make all's outputs in data/"
	@echo "make lint       ruff check + format check"
	@echo "make all        data, audit, train, evaluate, robust-r6, robust, figures, demo, report"
	@echo "                (everything from an empty data/; scripts/time_make_all.py times each target)"
	@echo "make fresh-check CI's steps on a fresh clone of HEAD (locked install, ruff, fast tests)"

setup:
	$(UV) sync

data:
	bash scripts/download_data.sh
	$(PY) scripts/01_prepare.py
	$(UV) run pytest -q -m slow tests/test_contract.py

audit: audit-file sim

audit-file:
	$(PY) scripts/02_audit.py --parts all

sim:
	$(PY) scripts/02b_pipeline_sim.py
	$(PY) scripts/02b_pipeline_sim.py --variant unequal_arms

train: fit select score

fit:
	$(PY) scripts/03_train.py --parts split,nuisances,learners

# tau_c learners need the ITT choice, so selection and fitting alternate; every step
# refuses to run once the evaluation set has been scored.
select:
	$(PY) scripts/04_select.py --stage itt
	$(PY) scripts/03_train.py --parts tau
	$(PY) scripts/04_select.py --stage tau
	$(PY) scripts/04_select.py --stage boot

score:
	$(PY) scripts/03_train.py --parts score

# Every stage first checks recorded hashes and times of the scored file and the selection,
# and refuses to run from uncommitted code. The bootstrap stage is resumable by chunk.
evaluate:
	$(PY) scripts/05_evaluate.py --stage check
	$(PY) scripts/05_evaluate.py --stage nuisances
	$(PY) scripts/05_evaluate.py --stage sums
	$(PY) scripts/05_evaluate.py --stage aggregate

robust:
	$(PY) scripts/06_robustness.py --part nuisances
	$(PY) scripts/06_robustness.py --part sums --pass full
	$(PY) scripts/06_robustness.py --part sums --pass cluster
	$(PY) scripts/06_robustness.py --part sums --pass dedup
	$(PY) scripts/06_robustness.py --part aggregate
	$(PY) scripts/06_robustness.py --part r9
	$(PY) scripts/06_robustness.py --part summary

robust-r6:
	$(PY) scripts/06b_split_seeds.py --seed-index 1
	$(PY) scripts/06b_split_seeds.py --seed-index 2

figures:
	$(PY) scripts/08_figures.py

demo:
	$(PY) scripts/06_robustness.py --part sums --pass demo
	$(PY) scripts/09_export_demo.py

all: data audit train evaluate robust-r6 robust figures demo report

report:
	$(PY) scripts/make_report.py

test:
	$(UV) run pytest -q -m "not slow"

test-slow:
	$(UV) run pytest -q -m slow

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

# CI's steps (.github/workflows/ci.yml) on a fresh clone of HEAD in a temporary directory:
# locked install, ruff, and the tests that need no downloaded data. Uncommitted changes in
# this working tree are not part of the check.
fresh-check:
	UV=$(UV) python3 scripts/fresh_check.py
