# Results

Every result in this file is written by `scripts/make_report.py` from `results/*.json` into generated sections; the hand-written prose between them states no result of its own. Every value is a relative comparison on Criteo's released (subsampled) data, not Criteo's real-world incrementality. The plan, with its hypotheses, estimators and decision rules, is [`PREREGISTRATION.md`](PREREGISTRATION.md); choices made where it was silent are in [`docs/decisions.md`](docs/decisions.md).

## Setup

<!-- BEGIN GENERATED: setup -->
- Pre-registration: `PREREGISTRATION.md` was first committed at `db63e78` (2026-12-09); later commits to it (the dated amendments under Deviations): `45f7813` (2026-12-09), `1efd0be` (2026-12-09).
- Evaluation set: 4,198,908 users (3,568,822 treated, 630,086 controls; 197,476 visitors; 128,134 exposed), held out from every policy's fit and from the selection (only AIPW-p̂'s evaluation nuisances are cross-fitted on it). p̂_nv is clipped to [0.75, 0.95]; no evaluation user's p̂_nv lies outside it.
- Selected on the validation fold before the evaluation set was scored: ITT* = DR-learner (P8); τc* = per-exposure ratio, floor at the 0.1th percentile of e (validation) (P9_f0.1).
- Order of events, from times and hashes recorded when each step ran (not file times): ITT* selected at 2026-12-10T02:53:28Z, τc* selected at 2026-12-10T02:54:42Z, evaluation set scored once at 2026-12-10T03:02:09Z. Before each evaluation stage, `results/selection.json` still had the SHA-256 recorded at scoring (`04e4a3702840`), the scores file had its recorded SHA-256 (`01f67263ee01`), and every stage ran from committed code (check, nuisances, sums at `e4fcd6b`; aggregate at `8fb382a`; `results/manifest.json` → `evaluation.events`).
- Uncertainty: paired Poisson bootstrap over evaluation users, 2,000 replicates (seed 20261215), the same weight draw for every policy, sets fixed at their full-sample cut points, 95% percentile intervals; ratios are computed within each replicate.

Source: `results/headline.json` → `set`, `selection`, `bootstrap`, `provenance`.
<!-- END GENERATED: setup -->

## Deviations from the pre-registration

- **Amendment 1 (9 December 2026)**, appended to `PREREGISTRATION.md` before any result it governs existed: rules the plan left open. A weighted balance check that p̂_nv must pass before the footprint share F is read, F also computed with the logistic and a constant propensity, numeric reading rules for F, the ten cells that decide whether H2 is robust, the file's arm-pure blocks as exploratory only, and fixed tie-breaks, audit folds, post-stratification bins and P10's floor.
- **Amendment 2 (same day, same step)**: the "both footprint and design-level imbalance" reading of F requires a CI below 100% as well as above 0%.
- The text above the amendments is unchanged from the first commit of `PREREGISTRATION.md`. No other rule was changed.
- **A correction made after the results were seen (10 December 2026): the H1 robustness label, brought in line with section 2.** Section 2 labels a conclusion "not robust" if its direction or significance flips between HT-design and DiM or AIPW-p̂. As first implemented (in code committed before the evaluation ran), the label compared only each share's CI against 0, a test that a share well above 0 passes whatever happens to the shortfall. The first draft's H1 headline also stated how much of ITT*'s value reach does not reproduce, so after a review of that draft the label now also compares the CI of the paired difference reach − ITT* against 0, and the headline no longer states that shortfall as a finding. The added comparison can only turn "robust" into "not robust"; the H1 section below lists the readouts it changed and why. No pre-registered quote, reading rule or number changed (`docs/decisions.md`, review fixes after Step 4).
- One choice goes beyond the plan's minimum: the R2 cells outside the ten A3 cells also use the 2,000-replicate headline bootstrap rather than 500 replicates, so that all of R2 stays paired with the headline (`docs/decisions.md`, Step 4). Planning the sets at each R2 weight r with the R2 cost model e_r is A3's rule, not an added choice.

## Result 0: randomization audit

The primary estimator was fixed before this audit and stays primary whatever it found. The pre-registered quote of the footprint share and its reading are reported verbatim; the context beside them changes no rule.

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

<!-- BEGIN GENERATED: estimator_note -->
On the released file, the paired difference in relative lift between HT-design and the difference in means is +0.66 points [+0.46, +0.86]. That is a measured difference between two estimators on the same data, not a bias that HT-design removes: nothing here shows which of the two is closer to the truth on this file, and the policy results below are reported under HT-design, DiM and AIPW-p̂ side by side.

Source: `results/audit.json` → `effects.paired_differences`.
<!-- END GENERATED: estimator_note -->

## H1: is uplift targeting mostly reach targeting?

R(u) is the share of the best ITT learner's value above random targeting, at a user budget u, that ranking by predicted reach alone reproduces; R_Q is the same share for the Qini. Both are computed for the two pre-registered reach models, ê (trained on all treated users' exposure labels) and ê⁻ (trained on treated non-visitors only), and the headline quotes the smaller. If the 95% CI of a denominator includes 0, the paired difference is reported instead of the ratio.

<!-- BEGIN GENERATED: h1 -->
| Readout | Reach model | HT-design (primary) | DiM | AIPW-p̂ | Label (section 2) |
|---|---|---|---|---|---|
| R(10%) | ê (P4) | 95.7% [93.3, 98.2] | 99.4% [95.8, 103.4] | 94.1% [91.2, 97.1] | not robust |
| R(10%) | ê⁻ (P4b) | 83.9% [81.2, 86.9] | 100.4% [95.8, 105.6] | 86.4% [83.0, 90.0] | not robust |
| R_Q | ê (P4) | 100.0% [97.5, 102.3] | 100.0% [96.9, 103.0] | 99.0% [96.3, 101.5] | robust |
| R_Q | ê⁻ (P4b) | 94.1% [91.7, 96.3] | 100.0% [96.9, 103.1] | 95.1% [92.5, 97.7] | not robust |

*Estimator: as named per column; R2(c) not applied; r = 1; N = 4,198,908 evaluation users; policies selected on the validation fold; user budget u = 10% (R(10%)) and the Qini over u = 1%, ..., 100% (R_Q)*

Paired difference reach − ITT* (per 1,000 users: V(10%) for R(10%), the Qini for R_Q):

| Readout | Reach model | HT-design (primary) | DiM | AIPW-p̂ |
|---|---|---|---|---|
| R(10%) | ê (P4) | -0.33 [-0.53, -0.13] | -0.03 [-0.23, +0.18] | -0.30 [-0.46, -0.15] |
| R(10%) | ê⁻ (P4b) | -1.23 [-1.48, -0.98] | +0.02 [-0.23, +0.29] | -0.70 [-0.90, -0.50] |
| R_Q | ê (P4) | -0.00 [-0.12, +0.10] | -0.00 [-0.12, +0.11] | -0.03 [-0.12, +0.05] |
| R_Q | ê⁻ (P4b) | -0.27 [-0.39, -0.16] | +0.00 [-0.12, +0.11] | -0.15 [-0.24, -0.07] |

*Estimator: as named per column; R2(c) not applied; r = 1; N = 4,198,908 evaluation users; policies selected on the validation fold; the same readouts as the table above*

The label compares two conclusions between HT-design and each of DiM and AIPW-p̂ (`PREREGISTRATION.md`, section 2): that reach reproduces part of ITT*'s value above random (the share's CI against 0, when every estimator's ratio is stable) and whether reach falls short of ITT* (the CI of the paired difference reach − ITT* against 0). A change of direction or of significance in either is "not robust". The second comparison was added after these results were first reported (Deviations).

Not robust: R(10%) with ê (P4), R(10%) with ê⁻ (P4b) and R_Q with ê⁻ (P4b), because the CI of the paired difference reach − ITT* lies below 0 under HT-design but includes 0 under DiM. In every row the share's CI lies above 0 under all three estimators: that reach reproduces part of ITT*'s value holds whichever estimator is used.

**Headline** (HT-design, ITT* = DR-learner): R(10%) = 83.9% [81.2, 86.9] with ê⁻ (P4b) (the smaller of the two reach models); whether reach falls short of ITT* at all is not robust: under DiM the share is 100.4% [95.8, 105.6] and reach − ITT* is +0.02 [-0.23, +0.29]. R_Q = 94.1% [91.7, 96.3] with ê⁻ (P4b) (the smaller of the two reach models); whether reach falls short of ITT* at all is not robust: under DiM the share is 100.0% [96.9, 103.1] and reach − ITT* is +0.00 [-0.12, +0.11].

R(u) at the other user budgets (curve), HT-design:

| User budget u | R(u), ê (P4) | R(u), ê⁻ (P4b) | Denominator's CI excludes 0 |
|---|---|---|---|
| 1.0% | 85.6% [81.1, 90.6] | 53.8% [49.8, 57.9] | yes |
| 2.0% | 89.3% [85.9, 92.8] | 58.8% [55.6, 62.2] | yes |
| 5.0% | 89.4% [86.9, 92.0] | 66.1% [63.4, 68.9] | yes |
| 10.0% | 95.7% [93.3, 98.2] | 83.9% [81.2, 86.9] | yes |
| 20.0% | 96.2% [93.4, 99.1] | 90.8% [87.7, 94.0] | yes |
| 50.0% | 102.0% [98.9, 104.8] | 102.1% [98.8, 105.2] | yes |

*Estimator: HT-design; R2(c) not applied; r = 1; N = 4,198,908 evaluation users; policies selected on the validation fold*

| Policy | V(10%) per 1,000 users | V(10%) − 10% × V(100%) | Qini |
|---|---|---|---|
| random (P0) | 1.12 [0.95, 1.28] | +0.04 [-0.12, +0.20] | -0.05 [-0.20, +0.10] |
| reach ê (P4) | 8.42 [8.06, 8.75] | +7.34 [+7.01, +7.65] | +4.55 [+4.36, +4.74] |
| reach ê⁻ (P4b) | 7.52 [7.22, 7.81] | +6.44 [+6.17, +6.70] | +4.28 [+4.10, +4.45] |
| ITT* (P8) | 8.75 [8.35, 9.11] | +7.67 [+7.31, +8.00] | +4.55 [+4.34, +4.76] |

*Estimator: HT-design; R2(c) not applied; r = 1; N = 4,198,908 evaluation users; policies selected on the validation fold*

Score-only diagnostics (no outcomes): Spearman correlation of ITT*'s score with ê (P4) 0.769 and ê⁻ (P4b) 0.735; overlap (Jaccard) of the top 10% 0.611 and 0.495; share of the variance of log ITT̂* explained by log reach 0.704 and 0.631 (users with ITT̂* > 0: 99.7%).

Source: `results/headline.json` → `h1`.
<!-- END GENERATED: h1 -->

## H2: whom to target when you pay per exposure?

G(b) is the difference in incremental visits per 1,000 paid exposures between ranking by estimated incremental visits per exposure (τc*) and ranking by ITT uplift (ITT*), with the budget b a share of the planned exposures Σ ê over the evaluation set. Amendment 1 (A3) fixes the ten cells that decide whether G(10%) is robust and the reading for each way it can fail.

<!-- BEGIN GENERATED: h2 -->
At an exposure budget of 10% of planned exposures (HT-design, r = 1, sets planned with ê), τc* (P9_f0.1) delivers 527.63 [464.77, 595.99] incremental visits per 1,000 paid exposures and ITT* (P8) 553.27 [521.93, 582.91]: **G(10%) = -25.64 [-88.19, +46.85]**, a relative gain of -4.6% [-15.9, +8.6].

| At b = 10%, HT-design | τc* | ITT* |
|---|---|---|
| Incremental visits per 1,000 paid exposures | 527.63 [464.77, 595.99] | 553.27 [521.93, 582.91] |
| Incremental visits per 1,000 users | 1.91 [1.68, 2.16] | 2.05 [1.92, 2.16] |
| Realized exposures (Σ h^D) | 15,180 [14,918, 15,440] | 15,524 [15,259, 15,781] |
| Share of users targeted | 48.9% [48.8, 48.9] | 0.6% [0.6, 0.6] |

*Estimator: HT-design; R2(c) not applied; r = 1; N = 4,198,908 evaluation users; policies selected on the validation fold; sets planned with ê (primary)*

The ten cells that decide robustness (Amendment 1, A3), each with the full bootstrap:

| Cell | Estimator | r | Sets | G(10%) per 1,000 paid exposures | CI excludes 0 |
|---|---|---|---|---|---|
| `ht_r1` | HT-design | 1 | ê (primary) | -25.64 [-88.19, +46.85] | no |
| `ht_r5` | HT-design | 5 | e_r at r = 5 | -20.94 [-43.35, +3.05] | no |
| `ht_r20` | HT-design | 20 | e_r at r = 20 | -5.79 [-12.40, +1.06] | no |
| `htc_r1` | HT-design R2(c) | 1 | ê (primary) | -50.85 [-122.52, +29.25] | no |
| `htc_r5` | HT-design R2(c) | 5 | e_r at r = 5 | -19.10 [-42.13, +5.58] | no |
| `htc_r20` | HT-design R2(c) | 20 | e_r at r = 20 | -5.48 [-12.08, +1.44] | no |
| `aipw_r1` | AIPW-p̂ | 1 | ê (primary) | +14.60 [-43.18, +78.46] | no |
| `aipw_r5` | AIPW-p̂ | 5 | e_r at r = 5 | -20.47 [-47.60, +6.87] | no |
| `aipw_r20` | AIPW-p̂ | 20 | e_r at r = 20 | -5.69 [-14.40, +3.23] | no |
| `dim_r1` | DiM | 1 | ê (primary) | +182.44 [+113.84, +257.66] | yes |

*Estimator: as named per row; R2(c) applied only in the `htc` rows; r = as named per row; N = 4,198,908 evaluation users; policies selected on the validation fold*

**Reading (Amendment 1, A3): not robust.** The ten CIs do not all exclude 0 with one sign, not all of them include 0, and the HT-design R2(a) point estimate keeps its sign from r = 1 to r = 20. CI above 0: `dim_r1`; CI includes 0: `ht_r1`, `ht_r5`, `ht_r20`, `htc_r1`, `htc_r5`, `htc_r20`, `aipw_r1`, `aipw_r5`, `aipw_r20`. The null reading, and with it a bound on the gain, does not apply.

Incremental visits per 1,000 paid exposures behind the four r = 1 cells (b = 10%, sets planned with ê): ITT* (P8): 553.27 [521.93, 582.91] under HT-design, 352.31 [307.75, 396.43] under HT-design R2(c), 347.64 [313.88, 378.63] under AIPW-p̂ and 328.32 [289.90, 362.75] under DiM; the other three estimators give 328.32 to 352.31 against HT-design's 553.27. τc* (P9_f0.1): 527.63 [464.77, 595.99] under HT-design, 301.46 [232.76, 375.05] under HT-design R2(c), 362.24 [306.67, 419.70] under AIPW-p̂ and 510.76 [448.22, 577.38] under DiM; the other three estimators give 301.46 to 510.76 against HT-design's 527.63.

R2(c)'s corrected propensity lies outside [0.75, 0.95], so the clip changes it, for these shares of users (scores only):

| r | Sets | ITT*'s set at b = 10% | τc*'s set at b = 10% | All evaluation users | Largest value on ITT*'s set |
|---|---|---|---|---|---|
| 1 | planned with ê | 2.3% (613 of 26,913) | 0.0095% (195 of 2,052,653) | 0.016% (672 of 4,198,908) | 0.976 |
| 2 | planned with e_r | 0.61% (207 of 33,929) | 0.0028% (59 of 2,089,519) | 0.0053% (223 of 4,198,908) | 0.968 |
| 5 | planned with e_r | 0.012% (5 of 43,421) | 0.000093% (2 of 2,157,267) | 0.00014% (6 of 4,198,908) | 0.954 |
| 10 | planned with e_r | 0% (0 of 48,656) | 0% (0 of 2,193,414) | 0% (0 of 4,198,908) | 0.944 |
| 20 | planned with e_r | 0% (0 of 52,078) | 0% (0 of 2,208,224) | 0% (0 of 4,198,908) | 0.935 |

*Estimator: HT-design R2(c); R2(c) applied; r = as named per row; N = 4,198,908 evaluation users; policies selected on the validation fold; sets planned with ê at r = 1, as in the rule cells, and with e_r at the other r*

HT-design R2(a) point estimate of G(10%) by r: 1: -25.64, 2: -32.62, 5: -20.94, 10: -11.69, 20: -5.79 (r = 1 is the primary cell, sets planned with ê; the other r use sets planned with e_r).

| Exposure budget b | G(b) | Relative gain |
|---|---|---|
| 1.0% | -451.91 [-749.39, -150.66] | -60.8% [-99.6, -20.9] |
| 2.0% | -265.20 [-466.47, -58.40] | -36.7% [-63.2, -7.9] |
| 5.0% | -128.05 [-234.21, -13.84] | -20.1% [-36.1, -2.2] |
| 10.0% | -25.64 [-88.19, +46.85] | -4.6% [-15.9, +8.6] |
| 20.0% | +38.63 [-0.48, +79.37] | +7.8% [-0.1, +16.3] |
| 50.0% | +33.84 [+15.15, +53.80] | +8.0% [+3.5, +12.8] |

*Estimator: HT-design; R2(c) not applied; r = 1; N = 4,198,908 evaluation users; policies selected on the validation fold; sets planned with ê. Budgets other than 10.0% are report-only: not part of the A3 rule; 5 comparisons with no multiplicity adjustment; not for headline use*

Incremental visits per 1,000 paid exposures by ranking and budget:

| Ranking | b = 1.0% | b = 2.0% | b = 5.0% | b = 10.0% | b = 20.0% | b = 50.0% |
|---|---|---|---|---|---|---|
| random (P0) | 291.82 [138.91, 444.37] | 284.14 [172.71, 391.76] | 327.15 [260.38, 388.67] | 326.07 [279.06, 372.10] | 298.42 [264.94, 331.49] | 301.43 [280.74, 323.50] |
| baseline mu0(x) (P1) | 336.32 [130.38, 549.22] | 451.57 [298.94, 604.58] | 647.50 [543.68, 741.03] | 641.72 [570.63, 711.33] | 608.10 [557.29, 657.33] | 482.90 [457.56, 509.74] |
| response mu1(x) (P3) | 278.41 [117.60, 433.14] | 433.20 [323.80, 541.41] | 564.98 [489.43, 640.24] | 636.20 [579.72, 692.14] | 601.90 [559.28, 642.84] | 481.98 [456.99, 507.00] |
| reach e(x), exposure labels of treated users (P4) | 197.18 [86.33, 303.98] | 290.67 [217.77, 360.86] | 334.78 [290.72, 379.51] | 374.24 [343.61, 403.67] | 393.38 [373.10, 413.71] | 355.46 [340.41, 368.96] |
| reach e_minus(x), exposure labels of treated non-visitors (P4b) | 286.45 [197.15, 361.94] | 276.10 [219.43, 328.48] | 239.69 [203.63, 273.73] | 263.70 [240.13, 286.78] | 281.75 [264.79, 298.58] | 281.69 [269.37, 293.45] |
| DR-learner (P8) | 743.70 [663.76, 817.28] | 723.50 [669.62, 774.07] | 636.95 [598.34, 675.11] | 553.27 [521.93, 582.91] | 495.51 [472.47, 517.50] | 424.35 [406.62, 441.22] |
| per-exposure ratio, floor at the 0.1th percentile of e (validation) (P9_f0.1) | 291.79 [2.80, 573.19] | 458.30 [270.83, 655.03] | 508.90 [410.29, 612.47] | 527.63 [464.77, 595.99] | 534.14 [493.27, 575.78] | 458.19 [435.00, 483.69] |

*Estimator: HT-design; R2(c) not applied; r = 1; N = 4,198,908 evaluation users; policies selected on the validation fold; sets planned with ê*

Other per-exposure rankings and the λ sweep (P11), at b = 10%, minus ITT*:

| Ranking | VPE − VPE(ITT*) |
|---|---|
| per-exposure ratio, floor at the 0.1th percentile of e (validation) (P9_f0.1) (τc*: the primary G(10%)) | -25.64 [-88.19, +46.85] |
| per-exposure ratio, floor at the 1st percentile of e (validation) (P9_f1) | -25.64 [-88.19, +46.85] |
| per-exposure ratio, floor at the 5th percentile of e (validation) (P9_f5) | -25.64 [-88.19, +46.85] |
| per-exposure DR-Wald, floor at the 1st percentile of e (validation) (P10) | -197.80 [-254.57, -141.86] |
| mixed cost, lambda = 0.01 (P11_l0.01) | +50.90 [-1.85, +105.70] |
| mixed cost, lambda = 0.03 (P11_l0.03) | +57.47 [+12.95, +103.53] |
| mixed cost, lambda = 0.1 (P11_l0.1) | +31.96 [-0.91, +65.14] |

*Estimator: HT-design; R2(c) not applied; r = 1; N = 4,198,908 evaluation users; policies selected on the validation fold; sets planned with ê. Rows other than the primary G(10%) are report-only: not part of the A3 rule; 6 comparisons with no multiplicity adjustment; not for headline use; other budgets in `results/headline.json` → `h2.vpe_minus_itt_star_ht_r1`*

Source: `results/headline.json` → `h2`; `results/bootstrap_ci.json` → `policies`.
<!-- END GENERATED: h2 -->

## Every policy on the evaluation set

<!-- BEGIN GENERATED: policy_tables -->
Incremental visits per 1,000 users at a user budget of 10%:

| Policy | HT-design | DiM | AIPW-p̂ |
|---|---|---|---|
| random (P0) | 1.12 [0.95, 1.28] | 1.11 [0.94, 1.27] | 0.75 [0.59, 0.89] |
| baseline mu0(x) (P1) | 7.85 [7.40, 8.32] | 5.23 [4.82, 5.63] | 4.71 [4.32, 5.08] |
| threshold -\|mu0(x) - 0.5\| (P2) | 7.85 [7.40, 8.32] | 5.23 [4.82, 5.63] | 4.71 [4.32, 5.08] |
| response mu1(x) (P3) | 8.48 [8.02, 8.94] | 5.35 [4.93, 5.76] | 5.26 [4.87, 5.63] |
| reach e(x), exposure labels of treated users (P4) | 8.42 [8.06, 8.75] | 6.40 [6.03, 6.72] | 5.58 [5.27, 5.87] |
| reach e_minus(x), exposure labels of treated non-visitors (P4b) | 7.52 [7.22, 7.81] | 6.45 [6.14, 6.74] | 5.18 [4.91, 5.44] |
| S-learner (P5) | 9.00 [8.59, 9.38] | 6.52 [6.14, 6.87] | 5.97 [5.63, 6.30] |
| T-learner (P6) | 8.79 [8.39, 9.19] | 6.24 [5.85, 6.61] | 5.77 [5.42, 6.11] |
| X-learner (P7) | 8.97 [8.57, 9.34] | 6.52 [6.14, 6.88] | 5.94 [5.60, 6.25] |
| DR-learner (P8) | 8.75 [8.35, 9.11] | 6.43 [6.05, 6.78] | 5.88 [5.55, 6.18] |
| per-exposure ratio, floor at the 0.1th percentile of e (validation) (P9_f0.1) | 0.04 [-0.03, 0.10] | 0.02 [-0.05, 0.08] | 0.03 [-0.02, 0.08] |
| per-exposure ratio, floor at the 1st percentile of e (validation) (P9_f1) | 0.04 [-0.03, 0.10] | 0.02 [-0.05, 0.08] | 0.03 [-0.02, 0.08] |
| per-exposure ratio, floor at the 5th percentile of e (validation) (P9_f5) | 0.04 [-0.03, 0.10] | 0.02 [-0.05, 0.08] | 0.03 [-0.02, 0.08] |
| per-exposure DR-Wald, floor at the 1st percentile of e (validation) (P10) | 0.50 [0.39, 0.62] | 0.52 [0.41, 0.63] | 0.40 [0.30, 0.49] |
| mixed cost, lambda = 0.01 (P11_l0.01) | 7.28 [6.91, 7.65] | 5.72 [5.36, 6.08] | 4.65 [4.33, 4.96] |
| mixed cost, lambda = 0.03 (P11_l0.03) | 8.26 [7.88, 8.66] | 6.23 [5.87, 6.59] | 5.46 [5.12, 5.79] |
| mixed cost, lambda = 0.1 (P11_l0.1) | 8.70 [8.30, 9.08] | 6.47 [6.09, 6.84] | 5.83 [5.50, 6.15] |

*Estimator: as named per column; R2(c) not applied; r = 1; N = 4,198,908 evaluation users; policies selected on the validation fold*

Qini (mean over u = 1%, ..., 100% of V(u) − u·V(100%)):

| Policy | HT-design | DiM | AIPW-p̂ |
|---|---|---|---|
| random (P0) | -0.05 [-0.20, +0.10] | -0.04 [-0.20, +0.10] | -0.03 [-0.16, +0.10] |
| baseline mu0(x) (P1) | +4.47 [+4.24, +4.71] | +3.59 [+3.38, +3.80] | +2.93 [+2.74, +3.12] |
| threshold -\|mu0(x) - 0.5\| (P2) | +4.46 [+4.23, +4.69] | +3.59 [+3.38, +3.80] | +2.93 [+2.74, +3.13] |
| response mu1(x) (P3) | +4.59 [+4.37, +4.83] | +3.60 [+3.38, +3.81] | +3.03 [+2.83, +3.22] |
| reach e(x), exposure labels of treated users (P4) | +4.55 [+4.36, +4.74] | +3.74 [+3.55, +3.93] | +3.08 [+2.92, +3.24] |
| reach e_minus(x), exposure labels of treated non-visitors (P4b) | +4.28 [+4.10, +4.45] | +3.74 [+3.57, +3.91] | +2.96 [+2.81, +3.10] |
| S-learner (P5) | +4.65 [+4.43, +4.86] | +3.81 [+3.60, +4.01] | +3.11 [+2.93, +3.30] |
| T-learner (P6) | +4.26 [+4.03, +4.50] | +3.58 [+3.36, +3.80] | +2.83 [+2.63, +3.03] |
| X-learner (P7) | +4.60 [+4.38, +4.82] | +3.84 [+3.62, +4.04] | +3.12 [+2.93, +3.31] |
| DR-learner (P8) | +4.55 [+4.34, +4.76] | +3.74 [+3.54, +3.95] | +3.11 [+2.94, +3.29] |
| per-exposure ratio, floor at the 0.1th percentile of e (validation) (P9_f0.1) | -1.34 [-1.47, -1.21] | -1.23 [-1.36, -1.10] | -1.01 [-1.11, -0.90] |
| per-exposure ratio, floor at the 1st percentile of e (validation) (P9_f1) | -1.34 [-1.47, -1.21] | -1.23 [-1.36, -1.10] | -1.01 [-1.11, -0.90] |
| per-exposure ratio, floor at the 5th percentile of e (validation) (P9_f5) | -1.34 [-1.47, -1.21] | -1.23 [-1.36, -1.10] | -1.01 [-1.11, -0.90] |
| per-exposure DR-Wald, floor at the 1st percentile of e (validation) (P10) | +2.37 [+2.23, +2.51] | +2.18 [+2.05, +2.32] | +1.60 [+1.48, +1.72] |
| mixed cost, lambda = 0.01 (P11_l0.01) | +3.79 [+3.59, +4.01] | +3.39 [+3.19, +3.59] | +2.50 [+2.32, +2.68] |
| mixed cost, lambda = 0.03 (P11_l0.03) | +4.27 [+4.06, +4.49] | +3.67 [+3.47, +3.87] | +2.89 [+2.71, +3.08] |
| mixed cost, lambda = 0.1 (P11_l0.1) | +4.46 [+4.25, +4.68] | +3.75 [+3.55, +3.96] | +3.05 [+2.87, +3.24] |

*Estimator: as named per column; R2(c) not applied; r = 1; N = 4,198,908 evaluation users; policies selected on the validation fold*

Incremental visits per 1,000 paid exposures at an exposure budget of 10%:

| Policy | HT-design | DiM | AIPW-p̂ |
|---|---|---|---|
| random (P0) | 326.07 [279.06, 372.10] | 318.69 [272.16, 362.90] | 221.91 [176.45, 261.57] |
| baseline mu0(x) (P1) | 641.72 [570.63, 711.33] | 232.28 [181.88, 284.79] | 236.81 [184.83, 289.40] |
| threshold -\|mu0(x) - 0.5\| (P2) | 604.72 [534.36, 674.83] | 306.09 [252.70, 363.28] | 308.19 [254.64, 368.39] |
| response mu1(x) (P3) | 636.20 [579.72, 692.14] | 194.63 [154.15, 236.45] | 250.62 [209.43, 291.58] |
| reach e(x), exposure labels of treated users (P4) | 374.24 [343.61, 403.67] | 187.27 [155.82, 219.92] | 231.02 [203.12, 258.52] |
| reach e_minus(x), exposure labels of treated non-visitors (P4b) | 263.70 [240.13, 286.78] | 172.00 [144.08, 199.61] | 199.71 [177.38, 221.24] |
| S-learner (P5) | 534.67 [503.89, 562.81] | 345.94 [311.06, 379.04] | 361.27 [327.62, 392.11] |
| T-learner (P6) | 537.45 [507.61, 567.45] | 323.85 [288.19, 357.92] | 341.45 [309.38, 372.33] |
| X-learner (P7) | 560.21 [529.22, 590.36] | 344.24 [306.99, 378.62] | 357.30 [322.70, 388.39] |
| DR-learner (P8) | 553.27 [521.93, 582.91] | 328.32 [289.90, 362.75] | 347.64 [313.88, 378.63] |
| per-exposure ratio, floor at the 0.1th percentile of e (validation) (P9_f0.1) | 527.63 [464.77, 595.99] | 510.76 [448.22, 577.38] | 362.24 [306.67, 419.70] |
| per-exposure ratio, floor at the 1st percentile of e (validation) (P9_f1) | 527.63 [464.77, 595.99] | 510.76 [448.22, 577.38] | 362.24 [306.67, 419.70] |
| per-exposure ratio, floor at the 5th percentile of e (validation) (P9_f5) | 527.63 [464.77, 595.99] | 510.76 [448.22, 577.38] | 362.24 [306.67, 419.70] |
| per-exposure DR-Wald, floor at the 1st percentile of e (validation) (P10) | 355.47 [304.46, 406.08] | 347.43 [296.95, 397.56] | 247.24 [203.30, 291.75] |
| mixed cost, lambda = 0.01 (P11_l0.01) | 604.17 [551.52, 658.27] | 425.63 [378.89, 474.44] | 383.85 [338.19, 429.52] |
| mixed cost, lambda = 0.03 (P11_l0.03) | 610.74 [564.49, 656.55] | 406.01 [362.10, 448.37] | 377.59 [333.98, 419.03] |
| mixed cost, lambda = 0.1 (P11_l0.1) | 585.23 [544.94, 622.40] | 358.48 [316.40, 396.67] | 359.37 [320.02, 396.19] |

*Estimator: as named per column; R2(c) not applied; r = 1; N = 4,198,908 evaluation users; policies selected on the validation fold; sets planned with ê*

Everyone targeted (V(100%)), incremental visits per 1,000 users: HT-design 10.77 [10.25, 11.32]; HT-design with the logistic p̂_nv 10.49 [9.97, 11.04]; DiM 10.47 [9.96, 11.01]; AIPW-p̂ 7.48 [7.03, 7.94].

Source: `results/bootstrap_ci.json` (all budgets, curves and estimators, including HT-design with the logistic p̂_nv and R2(c) at r = 1).
<!-- END GENERATED: policy_tables -->

## R2: the unknown non-visitor sampling rate

Under the working assumption of `DATA.md`, caveat 1 (visitors kept, non-visitors kept at an unpublished rate q), R2 counts every non-visitor r = 1/q times in both arms: incremental-visit numerators are unchanged, while user counts, exposure counts and budget totals grow with r. R2(a) keeps the policies and p̂_nv as fitted, R2(b) re-derives the T-learner, reach and per-exposure rankings at r without refitting (report-only), and R2(c) corrects HT-design's propensity for the Y = 0 factor at r.

<!-- BEGIN GENERATED: r2 -->
G(10%) = VPE(τc*) − VPE(ITT*) per 1,000 paid exposures when every non-visitor counts r times (sets planned with e_r at each r, including r = 1):

| r | HT-design R2(a) | HT-design R2(c) | AIPW-p̂ | DiM |
|---|---|---|---|---|
| 1 | -17.49 [-82.12, +57.36] | -41.76 [-116.28, +40.39] | +22.41 [-35.28, +88.07] | +189.85 [+120.72, +267.56] |
| 2 | -32.62 [-75.02, +15.35] | -36.46 [-82.43, +14.26] | -21.49 [-66.18, +26.04] | +70.21 [+23.75, +121.53] |
| 5 | -20.94 [-43.35, +3.05] | -19.10 [-42.13, +5.58] | -20.47 [-47.60, +6.87] | +17.94 [-6.32, +44.18] |
| 10 | -11.69 [-23.99, +1.28] | -10.82 [-23.34, +2.38] | -12.96 [-28.65, +3.42] | +6.47 [-7.12, +20.58] |
| 20 | -5.79 [-12.40, +1.06] | -5.48 [-12.08, +1.44] | -5.69 [-14.40, +3.23] | +3.57 [-3.78, +11.14] |

*Estimator: as named per column; R2(c) applied only in the HT-design R2(c) column; r = as named per row; N = 4,198,908 evaluation users; policies selected on the validation fold; sets planned with e_r. The HT-design, HT-design R2(c) and AIPW-p̂ cells at r = 5 and 20 are A3 rule cells (above); the other cells are report-only: not part of the A3 rule; 14 comparisons with no multiplicity adjustment; not for headline use*

R(10%) for the reach models, and the value of targeting everyone, at each r:

| r | R(10%), ê (P4) | R(10%), ê⁻ (P4b) | V(100%) per 1,000 weighted users |
|---|---|---|---|
| 1 | 95.7% [93.3, 98.2] | 83.9% [81.2, 86.9] | 10.77 [10.25, 11.32] |
| 2 | 95.1% [92.8, 97.6] | 84.0% [81.3, 86.9] | 5.51 [5.25, 5.80] |
| 5 | 95.1% [92.8, 97.4] | 83.3% [80.6, 86.2] | 2.24 [2.13, 2.35] |
| 10 | 95.3% [93.0, 97.7] | 82.7% [80.2, 85.6] | 1.12 [1.07, 1.18] |
| 20 | 95.3% [93.0, 97.6] | 82.8% [80.2, 85.6] | 0.56 [0.54, 0.59] |

*Estimator: HT-design R2(a); R2(c) not applied; r = as named per row; N = 4,198,908 evaluation users; policies selected on the validation fold*

R2(b), report-only: per-exposure ranking minus T-learner ranking, both re-derived at r from the training models without refitting, at b = 10%:

| r | HT-design R2(a) | HT-design R2(c) |
|---|---|---|
| 1 | +59.05 [-28.38, +146.41] | -111.62 [-212.12, -12.05] |
| 2 | +92.99 [+36.43, +148.28] | +18.08 [-42.83, +76.34] |
| 5 | +69.55 [+44.12, +95.14] | +54.03 [+27.64, +80.53] |
| 10 | +36.30 [+22.36, +49.52] | +32.17 [+18.26, +45.49] |
| 20 | +20.94 [+13.76, +28.13] | +19.93 [+12.80, +27.14] |

*Estimator: as named per column; R2(c) applied only in the HT-design R2(c) column; r = as named per row; N = 4,198,908 evaluation users; policies selected on the validation fold; sets planned with e_r. All cells are report-only: not part of the A3 rule; 10 comparisons with no multiplicity adjustment; not for headline use*

Source: `results/r2.json` → `by_r` (every budget, policy and estimator).
<!-- END GENERATED: r2 -->

## S3: replication of Fernández-Loría, Hou & Loría

Their values were computed on a random 30% of users; this evaluation set is grouped by feature vector, and the models here stop early on the validation fold, so close but not identical values are expected.

<!-- BEGIN GENERATED: s3 -->
| Ranking | Metric | Replicated | Published | Replicated − published | Within ±0.3 |
|---|---|---|---|---|---|
| baseline (control-trained) (P1) | top 1% | 0.46 [0.33, 0.59] | 0.29 | +0.17 | yes |
| baseline (control-trained) (P1) | top 50% | 10.00 [9.50, 10.53] | 10.23 | -0.23 | yes |
| baseline (control-trained) (P1) | Qini beyond random | 3.59 [3.38, 3.80] | 3.69 | -0.10 | yes |
| threshold (closeness to 50%) (P2) | top 1% | 0.39 [0.25, 0.53] | 0.61 | -0.22 | yes |
| threshold (closeness to 50%) (P2) | top 50% | 10.00 [9.50, 10.53] | 10.23 | -0.23 | yes |
| threshold (closeness to 50%) (P2) | Qini beyond random | 3.59 [3.38, 3.80] | 3.70 | -0.11 | yes |
| X-learner, full pool (P7) | top 1% | 1.74 [1.58, 1.89] | 1.83 | -0.09 | yes |
| X-learner, full pool (P7) | top 50% | 9.93 [9.44, 10.41] | 10.19 | -0.26 | yes |
| X-learner, full pool (P7) | Qini beyond random | 3.84 [3.62, 4.04] | 3.93 | -0.09 | yes |

*Estimator: Fernández-Loría et al.'s difference in means within the top u (control count floored at 1); R2(c) not applied; r = 1; N = 4,198,908 evaluation users; these policies selected on the validation fold; values per 1,000 users.*

Other rankings with the same estimator:

| Ranking | Top 1% | Top 50% | Qini beyond random |
|---|---|---|---|
| random (P0) | 0.11 [0.06, 0.17] | 5.18 [4.82, 5.56] | -0.04 [-0.20, +0.10] |
| response mu1(x) (P3) | 0.61 [0.48, 0.75] | 10.00 [9.49, 10.51] | +3.60 [+3.38, +3.80] |
| S-learner (P5) | 1.72 [1.57, 1.86] | 9.90 [9.41, 10.39] | +3.81 [+3.61, +4.01] |
| T-learner (P6) | 1.59 [1.43, 1.73] | 9.66 [9.19, 10.14] | +3.58 [+3.35, +3.80] |
| DR-learner (P8) | 1.64 [1.48, 1.79] | 9.77 [9.29, 10.28] | +3.74 [+3.54, +3.95] |

Published values: Fernández-Loría, Hou & Loría, When Do Experiments Improve Treatment Prioritization? arXiv:2206.12532 v9, Tables 4 and 8; code github.com/ferlocar/cate-baseline-prioritization (code/empirical/criteo_common.py, uplift_curve). The ±0.3 band is a planning expectation for a split grouped by feature vector, not a test; the published standard errors are those of differences from the authors' own BATE ranking, not of these values.

Source: `results/replication_fl.json`.
<!-- END GENERATED: s3 -->

## Robustness

R1 compares estimators; R2 (above) re-weights non-visitors; R3 drops duplicated feature vectors and clusters the bootstrap; R4 (both reach models) runs through every H1 row; R5 varies the per-exposure learner; R6 refits the headline models on two more split seeds; R7 uses conversions; R8 sweeps the mixed-cost weight λ; R9 applies the release simulation to policy comparisons; R10 is the S3 replication above. Except where a table says otherwise, the checks use the first 500 replicates of the headline draw, so their intervals are paired with the headline's.

<!-- BEGIN GENERATED: robustness -->
Primary readings (HT-design): H1, ê⁻, R(10%): share CI above 0; reach minus ITT* CI below 0; H1, ê, R(10%): share CI above 0; reach minus ITT* CI below 0; H1, ê⁻, R_Q: share CI above 0; reach minus ITT* CI below 0; H1, ê, R_Q: share CI above 0; reach minus ITT* CI includes 0; H2, G(10%): G(10%) CI includes 0. A check holds when every 95% CI sign it reports (above 0, includes 0, below 0) equals the primary one.

| Check | H1, ê⁻, R(10%) | H1, ê, R(10%) | H1, ê⁻, R_Q | H1, ê, R_Q | H2, G(10%) |
|---|---|---|---|---|---|
| R1 DiM | **differs** | **differs** | **differs** | holds | **differs** |
| R1 AIPW-p̂ | holds | holds | holds | holds | holds |
| R1 HT, p = 0.85 | holds | holds | holds | holds | **differs** |
| R1 AIPW, p = 0.85 | holds | holds | holds | holds | holds |
| R1 post-stratified (f6 x f7) | holds | holds | **differs** | holds | **differs** |
| R2 HT-design, r = 5 | holds | holds | n/a | n/a | holds |
| R2 HT-design, r = 20 | holds | holds | n/a | n/a | holds |
| R2(c) corrected HT-design, r = 1, 5, 20 | holds | holds | n/a | n/a | holds |
| R2 AIPW-p̂, r = 5, 20 | n/a | n/a | n/a | n/a | holds |
| R3 duplicates dropped | holds | holds | holds | holds | holds |
| R3 cluster bootstrap | holds | holds | holds | holds | holds |
| R5 floors 1% and 5% (identical sets) | n/a | n/a | n/a | n/a | holds |
| R5 DR-Wald | n/a | n/a | n/a | n/a | **differs** |
| R6 split seed 1 | holds | holds | holds | holds | **differs** |
| R6 split seed 2 | holds | holds | holds | holds | holds |
| R7 conversions | holds | **differs** | **differs** | **differs** | holds |
| Holds under every check | no (12 of 13) | no (11 of 13) | no (7 of 10) | no (9 of 10) | no (11 of 16) |

Where a check differs from the primary HT-design reading:

- H1, ê⁻, R(10%), R1 DiM: reach minus ITT* CI includes 0 (primary: below 0).
- H1, ê, R(10%), R1 DiM: reach minus ITT* CI includes 0 (primary: below 0).
- H1, ê, R(10%), R7 conversions: reach minus ITT* CI includes 0 (primary: below 0).
- H1, ê⁻, R_Q, R1 DiM: reach minus ITT* CI includes 0 (primary: below 0).
- H1, ê⁻, R_Q, R1 post-stratified (f6 x f7): reach minus ITT* CI includes 0 (primary: below 0).
- H1, ê⁻, R_Q, R7 conversions: reach minus ITT* CI includes 0 (primary: below 0).
- H1, ê, R_Q, R7 conversions: reach minus ITT* CI above 0 (primary: includes 0).
- H2, G(10%), R1 DiM: G(10%) CI above 0 (primary: includes 0).
- H2, G(10%), R1 HT, p = 0.85: G(10%) CI below 0 (primary: includes 0).
- H2, G(10%), R1 post-stratified (f6 x f7): G(10%) CI above 0 (primary: includes 0).
- H2, G(10%), R5 DR-Wald: G(10%) CI below 0 (primary: includes 0).
- H2, G(10%), R6 split seed 1: G(10%) CI below 0 (primary: includes 0).

**R1: estimators.** The first 500 replicates of the headline draw, so the intervals are paired with the headline's.

| Estimator | R(10%), ê⁻ | Reach ê⁻ − ITT*, V(10%) | G(10%) per 1,000 paid exposures | V(100%) per 1,000 users |
|---|---|---|---|---|
| HT-design (primary) | 83.9% [81.0, 86.9] | -1.23 [-1.49, -0.98] | -25.64 [-88.41, +47.81] | 10.77 [10.26, 11.34] |
| DiM | 100.4% [95.7, 105.5] | +0.02 [-0.24, +0.28] | +182.44 [+112.45, +255.69] | 10.47 [9.97, 11.01] |
| AIPW-p̂ | 86.4% [83.0, 90.2] | -0.70 [-0.90, -0.49] | +14.60 [-40.79, +78.04] | 7.48 [7.02, 7.94] |
| HT, p = 0.85 | 87.9% [84.9, 90.9] | -0.99 [-1.25, -0.73] | -134.79 [-199.15, -63.48] | 10.46 [9.95, 11.02] |
| AIPW, p = 0.85 | 86.3% [82.9, 90.2] | -0.70 [-0.90, -0.49] | +17.35 [-31.45, +77.25] | 7.47 [7.02, 7.90] |
| post-stratified (f6 x f7) | 92.9% [88.9, 97.4] | -0.39 [-0.64, -0.14] | +146.58 [+77.49, +221.35] | 9.59 [9.06, 10.11] |

*Estimator: as named per row; R2(c) not applied; r = 1; N = 4,198,908 evaluation users; policies selected on the validation fold; user budget 10% (H1), exposure budget 10% planned with ê (H2); 500 replicates*

ITT*'s set at b = 10% holds 26,913 users. Its released visit rates are 52.9% (treated) and 34.7% (control), against 4.9% and 3.8% over all evaluation users; 91.3% of its users, 94.1% of its visitors and 88.3% of its non-visitors are treated. Among a set's non-visitors the odds of being treated are the set's odds times (1 − v1)/(1 − v0): 0.72 on ITT*'s set, 1.00 on τc*'s (2,052,653 users) and 0.99 over all users. Plain HT-design weights every user by the non-visitor propensity (on ITT*'s set its clipped mean is 0.87 over visitors), below that set's treated share, so there it reads 319.13 incremental visits per 1,000 users against DiM's 181.88; on τc*'s set (3.90 against 3.81) and over all users (10.77 against 10.47) the two are much closer (no paired interval is computed for these two gaps).

The set-level factor does not explain R2(c), which moves τc*'s value per paid exposure from 527.63 to 301.46 (the H2 section above) although the factor is 1.00 on that set. R2(c) at r = 1 multiplies each user's propensity odds by (1 − μ̂0)/(1 − μ̂1), and HT-design's sums run over visitors only, so what moves it is that factor averaged over a set's visitors (a post-hoc, report-only diagnostic). Over treated and control visitors it is 1.53 and 1.50 on ITT*'s set, 1.14 and 1.10 on τc*'s set and 1.12 and 1.09 over all users (over non-visitors: 1.42, 1.00 and 1.01). It exceeds 1 over visitors on every set, since visitors sit where μ̂1 exceeds μ̂0 most, and because the ITT is a small difference of two weighted visit totals, a factor this size moves it far: R2(c) reads 195.40 incremental visits per 1,000 users on ITT*'s set (near DiM), 2.19 on τc*'s set and 7.09 over all users. Its drop on τc*'s set is therefore not specific to that set. Source: `results/robustness/r1_estimators.json` → `set_composition`.

**R3: duplicated feature vectors.** Dropping every user whose exact feature vector occurs more than once in the file keeps 3,354,382 evaluation users (79.9%): 99.2% of visitors, 78.9% of non-visitors and 97.8% of exposed users. It is a change of population much like a non-visitor weight below 1, so it is read beside R2, not as proof that duplicated rows are artifacts (`PREREGISTRATION.md`, A6). The cluster bootstrap (one weight per feature-vector group) gives HT-design intervals 0.92 to 1.01 times as wide as the row-level ones.

| Estimator, duplicates dropped | R(10%), ê⁻ | Reach ê⁻ − ITT*, V(10%) | G(10%) |
|---|---|---|---|
| HT-design (primary) | 76.3% [73.4, 78.9] | -2.19 [-2.49, -1.91] | +9.08 [-52.86, +82.63] |
| DiM | 93.5% [88.8, 98.1] | -0.40 [-0.70, -0.11] | +223.44 [+155.14, +298.71] |
| AIPW-p̂ | 80.5% [77.2, 83.7] | -1.18 [-1.42, -0.97] | +35.93 [-18.28, +97.42] |

*Estimator: as named per row; R2(c) not applied; r = 1; N = 3,354,382 evaluation users left after dropping duplicates; policies selected on the validation fold; budgets and cut points recomputed on the users left; 500 replicates*

**R5: per-exposure learners** (the headline draw, 2,000 replicates).

| Per-exposure learner | VPE(10%), HT-design | G(10%), HT-design | G(10%), DiM | G(10%), AIPW-p̂ |
|---|---|---|---|---|
| per-exposure ratio, floor at the 0.1th percentile of e (validation) | 527.63 [464.77, 595.99] | -25.64 [-88.19, +46.85] | +182.44 [+113.84, +257.66] | +14.60 [-43.18, +78.46] |
| per-exposure ratio, floor at the 1st percentile of e (validation) | 527.63 [464.77, 595.99] | -25.64 [-88.19, +46.85] | +182.44 [+113.84, +257.66] | +14.60 [-43.18, +78.46] |
| per-exposure ratio, floor at the 5th percentile of e (validation) | 527.63 [464.77, 595.99] | -25.64 [-88.19, +46.85] | +182.44 [+113.84, +257.66] | +14.60 [-43.18, +78.46] |
| per-exposure DR-Wald, floor at the 1st percentile of e (validation) | 355.47 [304.46, 406.08] | -197.80 [-254.57, -141.86] | +19.11 [-41.27, +76.94] | -100.40 [-150.92, -45.86] |

*Estimator: as named per column; R2(c) not applied; r = 1; N = 4,198,908 evaluation users; policies selected on the validation fold; sets planned with ê*

The three floors of the ratio give identical rows because they select identical sets at every exposure budget. On the validation fold, where the floors were chosen, all 97,421 users whose ê is below the largest floor have a positive ITT* score, so each ordering places them within its first 134,014 users and the orderings are the same after that position, while the smallest budgeted set (1% of planned exposures) already holds 427,031 users. The floor check is therefore uninformative here, and DR-Wald is the only other per-exposure learner that tests H2. Source: `results/validation.json` → `diagnostics` → `p9_floors`.

**R6: two more split seeds**, refitting p̂_nv, ê, ê⁻, the cross-fitted training nuisances, the DR-learner and the ratio's floor with the main run's settings (AIPW-p̂ is left out: it needs the evaluation nuisances).

| Split | Evaluation users | Shared with the main evaluation set | R(10%), ê⁻, HT-design | G(10%), HT-design | G(10%), DiM |
|---|---|---|---|---|---|
| salt 20261301 | 4,194,911 | 30.0% | 83.2% [80.5, 86.2] | -193.53 [-281.44, -118.43] | +18.40 [-68.01, +99.83] |
| salt 20261401 | 4,192,393 | 30.0% | 81.5% [78.7, 84.2] | -26.86 [-95.44, +41.20] | +180.89 [+116.54, +251.32] |

*Estimator: as named per column; R2(c) not applied; r = 1; each seed's own evaluation set; the main run's choices of ITT* and τc*; 500 replicates*

**R7: conversions as the outcome.** Incremental conversions instead of visits; conversions are rarer, so intervals are wide.

| Estimator | R(10%), ê⁻ | R(10%), ê | G(10%) per 1,000 paid exposures |
|---|---|---|---|
| HT-design | 89.5% [82.2, 97.1] | 102.0% [96.3, 108.8] | -8.90 [-20.99, +4.49] |
| DiM | 93.4% [81.6, 106.3] | 96.7% [87.6, 107.4] | +5.84 [-8.49, +21.68] |
| AIPW | 88.0% [79.1, 97.0] | 99.3% [92.4, 107.3] | +0.42 [-13.04, +14.93] |

*Estimator: as named per row; R2(c) not applied; r = 1; N = 4,198,908 evaluation users; policies selected on the validation fold; 500 replicates*

**R8: mixed cost (λ per user plus planned exposures)**, report-only: the best ranking at b = 10% by HT-design point estimate is P11_l0.03 at λ = 0.01; P11_l0.1 at λ = 0.03; P11_l0.1 at λ = 0.1 (`results/robustness/r8_lambda_sweep.json`; the P11 rows of the H2 section above).

**R9: the release simulation applied to policy comparisons.** Exact expectations, no fitting noise; how many of the simulated cells each estimator gets the sign of a known difference right:

| Estimator | ITT ranking − reach ranking, u = 10% | G(10%), non-visitors weighted 1 | G(10%), non-visitors weighted by the true 1/q | Cells |
|---|---|---|---|---|
| HT-design | 20 | 13 | 18 | 20 |
| HT-design R2(c) | 20 | 19 | 20 | 20 |
| DiM | 10 | 16 | 20 | 20 |
| AIPW (true nuisances) | 20 | 19 | 20 | 20 |

Exact expectations on the calibrated release simulation (both calibrations, K in {3, 8}, q in {0.02, 0.05, 0.1, 0.3, 1}); h1: sign of ITT ranking minus reach ranking at u = 10%; h2: sign of G at b = 10% with every non-visitor weighted 1 (r1) or weighted by the true 1/q (true_r).

Source: `results/robustness/` (`summary.json`, `r1_estimators.json`, `r3_duplicates.json`, `r5_tau_learners.json`, `r6_split_seed1.json`, `r6_split_seed2.json`, `r7_conversions.json`, `r8_lambda_sweep.json`, `r9_policy_simulation.json`).
<!-- END GENERATED: robustness -->

## S1: naive comparison against the instrumental-variable estimate

<!-- BEGIN GENERATED: s1 -->
| Released-file value | Visits | Conversions |
|---|---|---|
| Rate, treated | 4.85% [4.84, 4.87] | 0.31% [0.31, 0.31] |
| Rate, control | 3.82% [3.79, 3.85] | 0.19% [0.19, 0.20] |
| ITT (percentage points) | 1.03 [1.01, 1.06] | 0.12 [0.11, 0.12] |
| Relative lift | 27.1% [26.2, 27.9] | 59.4% [54.1, 64.5] |
| Exposure rate among treated | 3.60% [3.59, 3.61] | 3.60% [3.59, 3.61] |
| Wald effect on the exposed (pp) | 28.70 [27.93, 29.44] | 3.20 [3.00, 3.37] |
| Naive gap, exposed − unexposed treated (pp) | 37.97 [37.82, 38.11] | 5.26 [5.19, 5.33] |
| Exposed treated − all controls (pp) | 37.63 [37.49, 37.78] | 5.18 [5.11, 5.25] |
| Naive gap / Wald | 1.32 [1.29, 1.36] | 1.65 [1.56, 1.75] |
| Compliers' rate without the ad | 12.75% [12.02, 13.54] | 2.18% [2.01, 2.37] |

*Whole released file; Poisson bootstrap over users with 2,000 replicates; released-file values, not real-world rates*

The naive comparison of exposed and unexposed treated users overstates the Wald effect because exposure is selected toward active users. Absolute values depend on the withheld sampling rate (DATA.md, sampling-rate box); the naive-to-Wald ratio barely does. These values are a correctness check against published analyses of the file (`docs/prior_work.md`), not a finding.

Source: `results/audit.json` → `s1`.
<!-- END GENERATED: s1 -->

## S2: what covariate adjustment does to the interval

<!-- BEGIN GENERATED: s2 -->
| Estimator | Relative visit lift | 95% CI width of the ITT relative to DiM's |
|---|---|---|
| HT-design (primary) | +27.7% [+26.7, +28.6] | 1.01 |
| HT with p = 0.85 | +27.1% [+26.1, +28.0] | 1.01 |
| CUPAC | +15.2% [+14.5, +15.9] | 0.85 |
| Lin | +19.2% [+18.4, +19.9] | 0.89 |
| AIPW-p̂ | +18.5% [+17.7, +19.2] | 0.90 |
| AIPW, p = 0.85 | +18.3% [+17.6, +19.0] | 0.86 |
| post-stratified (f6 x f7) | +24.3% [+23.4, +25.2] | 1.00 |

*Whole released file; paired bucket bootstrap (Result 0); r = 1 for HT-design*

Adjustment narrows the interval, but on this file it also moves the point estimate (Result 0), so the narrower interval is around a different quantity, not a free precision gain. Source: `results/audit.json` → `effects.s2_ci_width_ratio_vs_dim`.
<!-- END GENERATED: s2 -->

## S4: calibration of the per-exposure ranking

Mean predicted incremental visits per exposure in each decile of τ̂c against the decile's HT-design ratio of incremental visits to exposures on the evaluation set.

<!-- BEGIN GENERATED: s4 -->
| Decile of τ̂c (1 = highest) | Users | Mean prediction | HT-design, within decile |
|---|---|---|---|
| 1 | 419,891 | 1179.99 | 334.20 [-190.72, 953.07] |
| 2 | 419,891 | 834.29 | 141.85 [-244.93, 475.92] |
| 3 | 419,891 | 643.91 | 708.51 [459.43, 986.86] |
| 4 | 419,891 | 525.33 | 534.23 [386.86, 693.79] |
| 5 | 419,890 | 425.96 | 545.42 [481.57, 610.89] |
| 6 | 419,891 | 336.30 | 532.62 [486.12, 573.55] |
| 7 | 419,891 | 257.45 | 401.96 [359.57, 438.30] |
| 8 | 419,891 | 187.98 | 274.09 [235.13, 310.18] |
| 9 | 419,891 | 120.79 | 188.37 [160.82, 219.25] |
| 10 | 419,890 | 33.43 | 71.57 [49.77, 90.00] |

*Unit: incremental visits per 1,000 paid exposures; prediction = the decile's mean of 1000 ITT̂\*/max(ê, f) (τc\*, the selected per-exposure ratio); observed = 1000 Σh^Y/Σh^D within the decile (HT-design); r = 1; 500 replicates. DiM and AIPW-p̂ versions are in the source file*

The mean prediction lies above the decile's 95% interval in 2 deciles, inside it in 2 and below it in 6.

Source: `results/robustness/s4_calibration.json` (drawn in `figures/per_exposure.png`).
<!-- END GENERATED: s4 -->

## Figures

<!-- BEGIN GENERATED: figures -->
- [`figures/overview.png`](figures/overview.png) (vector: `figures/overview.pdf`): Figure 1: (a) the design and release schematic with the reach × per-exposure split; (b) Result 0, the visit lift under each estimator beside each estimator's simulated bias; (c) incremental visits per user against the user budget for the reach and uplift rankings; (d) incremental visits against paid exposures for the uplift and per-exposure rankings.
- [`figures/audit.png`](figures/audit.png) (vector: `figures/audit.pdf`): Result 0 in detail: per-feature balance on all rows, non-visitors and visitors; the footprint test; the lift under every estimator; each estimator's bias in both simulation designs.
- [`figures/reach_share.png`](figures/reach_share.png) (vector: `figures/reach_share.pdf`): R(u) by user budget for both reach models, and the joint distribution of the uplift score and predicted reach.
- [`figures/per_exposure.png`](figures/per_exposure.png) (vector: `figures/per_exposure.pdf`): G(b) by exposure budget for each non-visitor weight r, and the calibration of τ̂c by decile (S4).
- `figures/thumbnail.png`: a small version of the headline results for link previews.

Every figure is drawn by `scripts/08_figures.py` from `results/*.json`, except the hexbin panel of `figures/reach_share.png`, which reads the per-user scores in `data/scores/eval_scores.parquet` (written by `make score`, never committed).
<!-- END GENERATED: figures -->

## Reproduction and tests

<!-- BEGIN GENERATED: reproduction -->
A fresh clone (commit `3204015`) ran every target of `make all` in order from an empty `data/` directory and finished: 17,526.7 s, or 292 min (4.9 hours), on an Apple M3 Pro (11 cores: 5 performance, 6 efficiency; 18 GB; Darwin 25.6.0 (26.6.2)), capped at 5 threads. Another long job shared the laptop during the run, so the times include contention; the table gives the one-minute load average when each target started and ended.

| Target | Seconds | Minutes | Load average, start → end | Size of `data/` after it (GB) |
|---|---|---|---|---|
| `data` | 61.9 | 1.0 | 4.0 → 5.1 | 0.9 |
| `audit-file` | 2,551.1 | 42.5 | 5.1 → 2.9 | 4.4 |
| `sim` | 11,033.8 | 183.9 | 2.7 → 6.5 | 4.4 |
| `fit` | 706.5 | 11.8 | 6.5 → 8.3 | 4.9 |
| `select` | 108.7 | 1.8 | 8.3 → 6.4 | 5.0 |
| `score` | 117.9 | 2.0 | 6.4 → 8.8 | 5.4 |
| `evaluate` | 1,267.4 | 21.1 | 8.8 → 6.3 | 6.1 |
| `robust-r6` | 1,040.5 | 17.3 | 6.3 → 5.2 | 6.6 |
| `robust` | 520.4 | 8.7 | 5.2 → 3.3 | 6.9 |
| `figures` | 7.7 | 0.1 | 3.3 → 2.9 | 6.9 |
| `demo` | 110.6 | 1.8 | 2.9 → 1.7 | 7.3 |
| `report` | 0.2 | 0.0 | 1.7 → 1.7 | 7.3 |

Its 25 results files (the JSON files `make all` writes under `results/` and `docs/data/`), compared value by value with this repository's as committed at `3204015`: 6 identical, 10 differing only in runtime fields, 9 differing only in runtime fields and in the SHA-256 they record of a file whose own differences are runtime fields only. Runtime fields are times, durations, commit hashes and run logs; the recorded hashes that differ are those of `results/selection.json`, and each was checked against that file in both trees. No value differs outside them.

Its regenerated reports against the versions committed at the clone's commit: results/robustness/summary.md identical; README.md identical; RESULTS.md differs in 1 line (line 11; the same numbers apart from recorded times and hashes); DATA.md identical.

Committed here after `3204015`: 3 results files changed in value (`docs/data/curves.json`, `results/robustness/r1_estimators.json`, `results/robustness/summary.json`) and 6 in runtime fields only. These were re-run from committed code in this repository, not on the clone (commits in `docs/decisions.md`).

Tests: 217 passed under the full suite (178 in the CI suite on synthetic data, 39 on the downloaded file), 0 failed. Line coverage of `src/ceu`: 89.4% (full suite), 89.4% (CI suite). Source: `results/test_coverage.json`.

Source: `results/reproduction.json`.
<!-- END GENERATED: reproduction -->

## Limitations

- Rates are released-file rates. Criteo withheld the sampling rate, so per-user and per-exposure values move with it; R2 brackets it but cannot recover it.
- Arm-specific sampling inside a test would bias every estimator, HT-design included, and the file cannot detect it.
- The weight of each advertiser test in the release is not published, so every lift is the lift in the released mix of tests.
- Exposure counts users shown at least one ad, not impressions, and Criteo mostly sells per click; the per-exposure results cover per-exposure pricing only.
- New targeting would change which auctions are won, so reach is not fixed under a new policy. An online test at equal spend is the way to settle the per-exposure question.
- Reading the per-exposure ratio as the effect on users who are shown an ad needs the exclusion restriction (assignment acts only through exposure) and exchangeable arms within each feature vector; the per-exposure ranking itself needs neither.
