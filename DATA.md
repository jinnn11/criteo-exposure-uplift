# Data card: Criteo Uplift Prediction Dataset v2.1

Every count and rate on this page sits in a generated section, written by `scripts/make_report.py` from `results/*.json`. The prose around them is hand-written and carries no measured values.

## Source and license

- **Dataset:** Criteo Uplift Prediction Dataset v2.1, from Criteo AI Lab. Papers: Diemert, Betlei, Renaudin & Amini (AdKDD 2018) and Diemert, Betlei, Renaudin, Amini, Gregoir & Rahier (2021, [arXiv:2111.10106](https://arxiv.org/abs/2111.10106)).
- **Download:** Criteo's own Hugging Face copy, <https://huggingface.co/datasets/criteo/criteo-uplift>, file `criteo-research-uplift-v2.1.csv.gz`. `scripts/download_data.sh` checks its size and SHA-256 (both in `configs/default.yaml`) and stops on a mismatch; `results/manifest.json` records the hashes of the download and of the local Parquet files. Criteo's former landing page for the dataset (`ailab.criteo.com/criteo-uplift-prediction-dataset/`) and its download link no longer work (checked 19 December 2026).
- **License:** CC BY-NC-SA 4.0 (see [`LICENSE-DATA.md`](LICENSE-DATA.md)). The raw file is never committed; `data/` is git-ignored.

## Schema

The file has 16 columns; the code always selects them by name.

- `f0`–`f11`: dense floats. The 2021 paper describes 4 continuous and 8 categorical features with many levels, hashed and randomly projected, so they have no interpretable meaning.
- `treatment`: assignment, 1 = eligible for ads, 0 = held out.
- `exposure`: 1 if the user was actually shown an ad for the advertiser during the label collection period (the two weeks after assignment). Control users are never exposed.
- `visit`, `conversion`: binary outcomes over the same period. Every conversion is also a visit.

Features were logged at assignment; `exposure`, `visit` and `conversion` are post-assignment and never enter a feature matrix.

**Local copies.** `scripts/01_prepare.py` streams the compressed CSV into `data/interim/criteo.parquet` (features as float32, flags as int8, the original row index, and `fv_key`, a 64-bit hash of the twelve exact float64 feature values) and `data/interim/features_f64.parquet` (the exact float64 features, used by the audit). Duplicate detection, the grouped split and the cluster bootstrap use `fv_key`, never float32 values, because the float32 cast merges distinct feature vectors.

## File order and duplicates

The file is ordered, not shuffled: it is stored in blocks that each hold one arm. Never prototype on its first rows; use seeded random samples. Before the download, only the file's first rows had been inspected; the facts below are measured on the whole file.

<!-- BEGIN GENERATED: file_facts -->
- Rows: 13,979,592; null or NaN values: 0.
- Arm-pure blocks in file order: 13 (12 switches of `treatment`); the first 5,571,799 rows are all treated.
- First 6,772 rows: all treated; 6,766 distinct float64 feature vectors, 6,749 after a float32 cast.
- Distinct float64 feature vectors: 12,353,333; rows whose vector occurs more than once: 2,811,714 (20.1%).

Source: `results/contract.json` → `file_facts`, `results/audit.json` → `row_order`, `duplicates`.
<!-- END GENERATED: file_facts -->

Duplicated feature vectors are real in the exact values, and how they are handled moves results:

<!-- BEGIN GENERATED: duplicates -->
- Rows in a duplicated feature vector: 0.77% of visitors (5,029 of 656,929) and 21.07% of non-visitors (2,806,685 of 13,322,663): duplicated vectors are almost all non-visitor rows.
- Share of rows in duplicated vectors, treated against control: 20.08% against 20.33% on all rows (z -8.3); among non-visitors 21.06% against 21.10% (z -1.2).
- Keep-first deduplication on all columns, as one public repository does (`docs/prior_work.md`), is asymmetric between arms: on the exact values it drops 9.0% of rows, 96.1% of them treated non-visitors, moves the treated share from 85.0% to 83.9% and the difference-in-means visit lift from +27.1% to +38.2%. A float32 cast adds 396,202 more extra copies (31% more).
- This repository never deduplicates keep-first. The split is grouped by `fv_key`, so no feature vector straddles training and evaluation (`results/splits.json`).
- Robustness check R3 has two parts: dropping every row of a duplicated vector, in both arms, and a bootstrap clustered by vector. On the evaluation set the first keeps 79.9% of users, 99.2% of visitors and 78.9% of non-visitors, so it changes the population much as a non-visitor weight does and is read beside R2, not as proof that duplicated rows are artifacts (`RESULTS.md`, Robustness, R3).

Source: `results/audit.json` → `duplicates`, `s1`; `results/robustness/r3_duplicates.json`.
<!-- END GENERATED: duplicates -->

## Data contract

`tests/test_contract.py` (marked `slow`; run by `make data`) asserts the SHA-256 of the download, every count below, the derived values to the precision shown, the Parquet schema, and that the stored key and float32 features match the exact values.

<!-- BEGIN GENERATED: contract -->
| Count | Value |
|---|---|
| Rows | 13,979,592 |
| Treated / control | 11,882,655 / 2,096,937 |
| Treated share | 0.8500001 |
| Exposed users (all treated) / exposed controls | 428,212 / 0 |
| Visitors: all (treated / control) | 656,929 (576,824 / 80,105) |
| Converters: all (treated / control) | 40,774 (36,711 / 4,063) |
| Exposed visitors | 177,510 |
| Exposed converters | 23,031 |
| Converters without a visit | 0 |

| Derived value (released file) | Value |
|---|---|
| Visit rate, treated / control | 4.854% / 3.820% |
| Visit ITT (relative lift) | 1.034 pp (27.1%) |
| Exposure rate among treated | 3.604% |
| Wald effect on the exposed, visits | 28.70 pp |
| Visit rate, exposed / unexposed treated | 41.45% / 3.49% |
| Naive exposed-vs-unexposed gap (naive / Wald) | 37.97 pp (1.32) |
| Implied untreated visit rate of compliers | 12.75% |
| Conversion ITT / Wald effect on the exposed | 0.115 pp / 3.20 pp |

Source: `results/contract.json`. Contract violations found by the data step: 0.
<!-- END GENERATED: contract -->

## Absolute rates depend on a sampling rate Criteo withheld

Criteo negatively sampled the labels before release, at rates it did not publish. If non-visitors were kept at a rate q in both arms, re-weighting them by 1/q gives the values below. This is arithmetic on the released counts, not a result: the absolute ITT and Wald effect move a lot with q, while the relative lift and the naive-to-Wald ratio barely move. No absolute rate in this repository is presented as Criteo's real-world effect.

<!-- BEGIN GENERATED: sampling_rate_box -->
| q (share of non-visitors kept) | Treated exposure rate | Visit ITT | Relative lift | Wald | Naive / Wald |
|---|---|---|---|---|---|
| 1 (file as released) | 3.60% | 1.034 pp | 27.1% | 28.70 pp | 1.32 |
| 0.5 | 2.93% | 0.540 pp | 27.7% | 18.45 pp | 1.32 |
| 0.1 | 2.36% | 0.112 pp | 28.3% | 4.74 pp | 1.32 |
| 0.05 | 2.29% | 0.056 pp | 28.4% | 2.46 pp | 1.32 |

Source: `results/audit.json` → `s1.sampling_rate_box`. Arithmetic on the released counts if non-visitors were kept at rate q in both arms (re-weighted by 1/q). Not a result.
<!-- END GENERATED: sampling_rate_box -->

## Documented caveats

From the Hugging Face card and the 2021 paper:

1. **Labels were negatively sampled, non-uniformly.** The paper says this was done "so that the original incrementality level cannot be deduced". Neither source says which label was sampled, at what rates, or whether the rates differ by test or arm. The working assumption, which the integrity audit probes but cannot confirm, is that non-visitors were subsampled and visitors kept.
2. **Features are hashed and randomly projected**, so there is no feature-level interpretation.
3. **Version 1 had an advertiser leak:** its tests had different treatment ratios, so the unreleased test identity confounded treatment and features. For v2, Criteo sub-sampled every test to the same global treatment ratio. Use v2.1 only.
4. **Exposure and visits share one two-week window**, and the paper says bids react to users' reactions, so a visit can cause a later exposure. The reach model trained only on non-visitors (`PREREGISTRATION.md`, H1) removes that path.
5. **Criteo's randomization check** is a classifier two-sample test that passed in the paper. On the released file, the arms differ in their features; the audit re-runs the check with stronger diagnostics (`results/audit.json` → `c2st`, `balance`).

## Public count pre-check

Before this repository converted the data, public count queries over the full file gave the arm, exposure, visit and conversion counts and the share of users above five feature thresholds by arm (`PREREGISTRATION.md`, section 0). The audit re-measures them on the exact values (`results/audit.json` → `precheck`).

## Integrity audit (Result 0)

If Criteo's privacy subsampling kept visitors and dropped non-visitors (the working assumption in caveat 1 above), users whom the ad persuaded survive mostly in the treated arm, and the ad's own effect shows up as imbalance. The audit measures how much of the usual covariate-adjusted "correction" is that footprint, with estimator rules fixed in advance in [`PREREGISTRATION.md`](PREREGISTRATION.md). The summary below is generated from `results/` by `make report`:

<!-- BEGIN GENERATED: result0 -->
On the released file, the ad's relative visit lift is +27.7% [+26.7, +28.6] with the pre-registered design-based estimator (HT-design), +27.1% [+26.1, +28.0] with the plain difference in means, and +18.5% [+17.7, +19.2] with covariate adjustment (AIPW with the all-rows propensity; the other adjusted estimators give +15.2% to +24.3%), all with 95% paired bootstrap intervals. The paired differences, in points of relative lift, are +0.66 [+0.46, +0.86] for HT-design minus the difference in means, +9.28 [+8.74, +9.83] for HT-design minus AIPW and +8.62 [+8.11, +9.15] for the difference in means minus AIPW.

The share of that adjustment which is the sampling footprint of the ad's own effect depends on how many non-visitors Criteo kept, which it did not publish: it is 106.3% [104.1, 108.5] with plain HT-design, 93.2% [91.1, 95.4] if 1 in 20 non-visitors was kept (r = 20), 63.1% [59.9, 66.0] if 1 in 5 was kept (r = 5), and -18.8% [-26.6, -11.7] if none was dropped (r = 1, although Criteo says labels were negatively sampled). The pre-registered rule quotes the smallest version among the propensity models that pass the balance check (every weighted |z| below 5 among non-visitors); both the LightGBM and the logistic model passed (LightGBM: largest weighted z -1.2 (f4), fold-nested weighted two-sample AUC 0.5010 [0.5006, 0.5014], calibration slope 0.76 over deciles of p (1.00 by logistic recalibration); logistic: largest weighted z -4.3 (f4), fold-nested weighted two-sample AUC 0.5044 [0.5040, 0.5049], calibration slope 0.87 over deciles of p (0.97 by logistic recalibration); the two-sample AUCs and calibration slopes are report-only). The quote is -26.0% [-34.4, -18.5] (logistic propensity, r = 1), read as "near 0%: the imbalance is real confounding, and the adjusted number is the better guide" (`PREREGISTRATION.md`, A1.6 and A2.4).

Every version of the footprint share, with 95% paired bootstrap intervals (the pre-registered quote in bold; r is the assumed weight of a non-visitor, r = 1 meaning none was dropped):

| Propensity | Balance check (largest weighted \|z\|) | Plain HT-design | HT-design R2(c), r = 20 | HT-design R2(c), r = 5 | HT-design R2(c), r = 1 |
|---|---|---|---|---|---|
| LightGBM (primary) | passed (1.2) | 106.3% [104.1, 108.5] | 93.2% [91.1, 95.4] | 63.1% [59.9, 66.0] | -18.8% [-26.6, -11.7] |
| logistic (cross-check, A1.3) | passed (4.3) | 100.9% [98.9, 103.1] | 87.6% [85.4, 89.9] | 56.9% [53.4, 60.1] | **-26.0% [-34.4, -18.5]** |
| less regularized LightGBM (report-only, A1.5) | passed (2.2) | 106.2% [104.1, 108.4] | 93.5% [91.3, 95.7] | 64.0% [60.9, 67.0] | -16.6% [-24.2, -9.6] |
| constant, F_null (A1.4) | failed (31.7) | 114.9% [112.9, 117.1] | 102.0% [100.1, 104.1] | 72.5% [69.8, 75.0] | -7.0% [-14.2, -0.5] |

That reading comes from rule A2.4 alone. Section 9 of `PREREGISTRATION.md` gives the real-confounding reading only to a near-0% share that the simulation fails to reproduce, and it then reports that HT-design and AIPW agree. Neither holds here: the main simulation grid below reproduces a negative r = 1 share (in every simulated release that kept at most 30% of non-visitors) while the true share there is 115.6% to 157.5%, and HT-design and AIPW differ by +9.28 [+8.74, +9.83] points; at r = 1, HT-design sits below AIPW (-1.55 [-2.06, -1.02] points with the LightGBM propensity, -2.13 [-2.66, -1.61] with the logistic one).

In a simulation of Criteo's documented release pipeline with a known lift (calibrated to the released file's rates; 3 or 8 pooled tests, each re-balanced to 85% treated; 2% to 100% of non-visitors kept; 3 simulated releases per cell; means with fitted nuisances, exact expectations with the true models in parentheses), covariate adjustment (AIPW) was biased low by 4.2 to 7.6 points (exact 4.4 to 7.1) whenever non-visitors were subsampled, and the difference in means biased low by 1.0 to 2.4 points (exact 1.1 to 1.8). HT-design was off by -0.8 to +0.5 points when at most 10% of non-visitors were kept; part of that is two errors cancelling, since the exact bias with the true strata propensity is +0.2 to +0.9 and the fitted propensity's own error, seen after correcting at the true rate, is -0.9 to -0.3. At 30% kept it was off by +1.7 to +1.9 points (exact +2.3 to +2.6), and the difference in means, off by -1.5 to -1.0 (exact -1.2 to -1.1), was closer to the truth than HT-design; with none dropped HT-design was off by +5.9 to +6.9 points (exact +6.8 to +7.5). This grid's design-level imbalance is weaker than the file's: its test feature's expected non-visitor |z| is at most 11, while the file's largest non-visitor |z| among its 12 features is 32, and its fitted non-visitor propensity's AUC is at most 0.5020 when non-visitors were subsampled, against 0.5058 for the same model on the file. Its gap between the difference in means and AIPW is at most 5.3 points in any release, against 8.6 on the file.

A second calibration gives one feature a design-level imbalance as strong as the file's strongest: tests enter at arm ratios that rise with their visit rates, and only the pooled release is re-balanced to 85% treated, with the spread set so that the test feature's expected non-visitor z is 32 (all rows: 32 to 43). Its fitted non-visitor propensity has an AUC of 0.5063 to 0.5079 when non-visitors were subsampled, against 0.5058 for the same model on the file. There (3 simulated releases per cell), covariate adjustment (AIPW) was biased low by 4.6 to 6.9 points (exact 4.3 to 7.0) whenever non-visitors were subsampled, and the difference in means off by -1.0 to +0.3 points (exact -0.6 to +0.2). HT-design was off by +0.0 to +0.8 points when at most 10% of non-visitors were kept (exact +0.2 to +0.9; after correcting at the true rate, the fitted version is off by -0.7 to +0.4). At 30% kept it was off by +1.7 to +2.4 points (exact +2.3 to +2.6), and the difference in means, off by -0.2 (exact -0.2 to +0.2), was closer to the truth than HT-design; with none dropped HT-design was off by +6.4 to +7.0 points (exact +6.8 to +7.6). The difference in means sits nearer the truth than in the main grid because two biases offset: with none dropped, where there is no footprint, the design imbalance alone puts it 0.5 to 0.7 points high (exact 0.8 to 0.9), and subsampling pulls it down. Its gap between the difference in means and AIPW was 4.3 to 6.5 points per release with non-visitors subsampled, below the file's 8.6, and its footprint slope was at most 0.89 with fitted models and 1.03 with the true ones, below the file's 1.16. The r = 1 share was -11.5% to 0.5% in the 24 releases that kept at most 30% (negative in 22), while the true share was 84.8% to 122.7%; with none dropped the gap is only 0.7 to 0.9 points and the share carries no information (r = 1: -65.2% to -36.9%; true: -70.2% to 131.7%). The balance check rejected the constant propensity in 30 of 30 releases and passed the fitted LightGBM propensity in 27 of 30.

Source: `results/audit.json` → `effects`, `design_check`, `balance`, `footprint`; `results/pipeline_sim.json` → `cells`, `unequal_arms`. Simulated biases are means over each cell's releases with fitted nuisances unless marked exact; simulated shares, gaps and slopes are per release.
<!-- END GENERATED: result0 -->
