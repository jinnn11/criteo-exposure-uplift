<!-- BEGIN GENERATED: title -->
# Who actually sees the ad? Exposure-aware uplift targeting and a randomization audit on Criteo's 14M-user ad experiment
<!-- END GENERATED: title -->

**Status: in progress.** A draft of the results is in [`RESULTS.md`](RESULTS.md), generated from `results/*.json` by `scripts/make_report.py`; the robustness checks are in [`results/robustness/`](results/robustness/) (one-table summary: [`summary.md`](results/robustness/summary.md)), the figures in [`figures/`](figures/) and a static budget planner in [`docs/`](docs/); their write-up in this README and in `RESULTS.md` is still to come. No result number in this file or in the reports, and no dataset number in this file, is typed by hand: each sits in a generated section that `scripts/make_report.py` writes from `results/*.json`.

## What this project asks

<!-- BEGIN GENERATED: data -->
Criteo's public incrementality dataset (Criteo Uplift Prediction Dataset v2.1) has 13,979,592 users from randomized advertising tests: 85% were assigned to receive ads and 15% were held out, and only 3.6% of the users assigned to ads were shown one (a released-file value: absolute rates depend on a sampling rate Criteo did not publish; see [`DATA.md`](DATA.md)). Source: `results/contract.json`.
<!-- END GENERATED: data -->

This project asks three questions on the released file:

1. **Result 0 (randomization audit).** The released file shows arm imbalance, and several public analyses "correct" the ad's visit lift with covariate adjustment. Criteo subsampled the labels for privacy without saying how; the working assumption, tested by the audit, is that non-visitors were subsampled and visitors kept ([`DATA.md`](DATA.md), caveat 1). Under that assumption the ad's own effect looks like imbalance. How much of the correction is this sampling footprint, and how much is design-level imbalance? The primary estimator is fixed in advance in [`PREREGISTRATION.md`](PREREGISTRATION.md).
2. **Is uplift targeting mostly reach targeting?** What share of the best uplift model's targeting value is reproduced by a model that only predicts who gets shown an ad?
3. **Whom should you target when you pay per exposure?** How many more incremental visits per 1,000 paid exposures does ranking by incremental visits per exposure deliver than standard uplift ranking?

All results are relative comparisons on Criteo's released (subsampled) data, not real-world incrementality.

## Reproduce

```bash
make setup     # uv sync (Python 3.12)
make data      # download from Criteo's Hugging Face copy, SHA-256 check, Parquet conversion, contract test
make audit     # Result 0 audit on the released file
make train     # split, nuisance models, learners, selection on the validation fold, evaluation scores
make evaluate  # H1, H2, R2 and S3 on the evaluation set with a 2,000-replicate paired bootstrap
make robust-r6 # R6: two extra split seeds
make robust    # R1, R3, R5, R7-R9, S4 and the robustness summary table
make figures   # figures/*.png and .pdf, and the 1200x630 thumbnail
make demo      # docs/data/curves.json for the budget planner (open docs/index.html via a local server)
make report    # generated sections of DATA.md, RESULTS.md and README.md from results/*.json
make test      # unit tests on synthetic data
```

## Data and license

- Data: Criteo Uplift Prediction Dataset v2.1 (Diemert et al., AdKDD 2018; Diemert et al. 2021, arXiv:2111.10106), downloaded from <https://huggingface.co/datasets/criteo/criteo-uplift>. The raw file is never committed.
- Data card (source, schema, data contract, sampling caveats): [`DATA.md`](DATA.md).
- Code: MIT ([`LICENSE`](LICENSE)). Derived results: CC BY-NC-SA 4.0 ([`LICENSE-DATA.md`](LICENSE-DATA.md)).
