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

.PHONY: help setup data audit audit-file sim train figures report test test-slow lint format

help:
	@echo "make setup      uv sync (Python 3.12, locked dependencies)"
	@echo "make data       download + SHA-256 check + Parquet conversion + contract test"
	@echo "make audit      Result 0: audit-file, then sim"
	@echo "make audit-file Result 0 audit on the released file (results/audit.json)"
	@echo "make sim        release-pipeline simulation grid (results/pipeline_sim.json; resumable)"
	@echo "make train      grouped split and nuisance models (results/splits.json, nuisances.json)"
	@echo "make figures    figures from results/*.json (figures/audit.png)"
	@echo "make report     generated sections of DATA.md from results/*.json"
	@echo "make test       unit tests on synthetic data (pytest -m 'not slow')"
	@echo "make test-slow  tests that need the downloaded data"
	@echo "make lint       ruff check + format check"
	@echo "Planned: learners and selection in train, evaluate, robust, demo, all"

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

train:
	$(PY) scripts/03_train.py

figures:
	$(PY) scripts/08_figures.py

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
