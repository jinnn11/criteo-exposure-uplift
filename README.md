# Who actually sees the ad? Exposure-aware uplift targeting and a randomization audit on Criteo's 14M-user ad experiment

**Status: in progress.** A draft of the results is in [`RESULTS.md`](RESULTS.md), generated from `results/*.json` by `scripts/make_report.py`; the robustness checks and figures are still to come. No number in this file or in the reports is typed by hand.

## What this project asks

Criteo's public incrementality dataset (Criteo Uplift Prediction Dataset v2.1) has 13,979,592 users from randomized advertising tests: 85% were assigned to receive ads and 15% were held out, and only a small share of the users assigned to ads were actually shown one. This project asks three questions on the released file:

1. **Result 0 (randomization audit).** The released file shows arm imbalance, and several public analyses "correct" the ad's visit lift with covariate adjustment. How much of that correction is the footprint of Criteo's privacy subsampling of non-visitors (which makes the ad's own effect look like imbalance), and how much is design-level imbalance? The primary estimator is fixed in advance in [`PREREGISTRATION.md`](PREREGISTRATION.md).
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
make report    # generated sections of DATA.md and RESULTS.md from results/*.json
make test      # unit tests on synthetic data
```

## Data and license

- Data: Criteo Uplift Prediction Dataset v2.1 (Diemert et al., AdKDD 2018; Diemert et al. 2021, arXiv:2111.10106), downloaded from <https://huggingface.co/datasets/criteo/criteo-uplift>. The raw file is never committed.
- Data card (source, schema, data contract, sampling caveats): [`DATA.md`](DATA.md).
- Code: MIT ([`LICENSE`](LICENSE)). Derived results: CC BY-NC-SA 4.0 ([`LICENSE-DATA.md`](LICENSE-DATA.md)).
