<!-- BEGIN GENERATED: title -->
# Who actually sees the ad? Exposure-aware uplift targeting and a randomization audit on Criteo's 14M-user ad experiment
<!-- END GENERATED: title -->

<!-- BEGIN GENERATED: summary -->
On Criteo's released data, a model that only predicts who will be shown an ad reproduces 83.9% [81.2, 86.9] of the best uplift model's gain over random targeting at a 10% user budget under the pre-registered primary estimator, HT-design (100.4% [95.8, 105.6] under the plain difference in means); ranking users by incremental visits per paid exposure shows no gain that holds across estimators; and whether the public covariate-adjusted lift is a correction or an artifact of the publisher's sampling depends on a sampling rate Criteo did not publish.
<!-- END GENERATED: summary -->

**[Try the budget planner](https://jinnn11.github.io/criteo-exposure-uplift/)** · [Full results](RESULTS.md) · [Data card](DATA.md) · [Analysis plan, fixed before any estimate](PREREGISTRATION.md) · [Design decisions](docs/decisions.md)

**Why it matters.** Only a small share of the users assigned to ads are ever shown one, so who sees the ad may drive what an uplift model finds. Uplift benchmarks on this file rank users by the effect of being assigned to ads, not of being shown one, and several public analyses "correct" the ad's lift with covariate adjustment on a file whose labels Criteo negatively sampled.

<!-- BEGIN GENERATED: data -->
Criteo's public incrementality dataset (Criteo Uplift Prediction Dataset v2.1) has 13,979,592 users from randomized advertising tests: 85% were assigned to receive ads and 15% were held out, and only 3.6% of the users assigned to ads were shown one (a released-file value: absolute rates depend on a sampling rate Criteo did not publish; see [`DATA.md`](DATA.md)). Source: `results/contract.json`.
<!-- END GENERATED: data -->

![Figure 1: how the released file was made, the visit lift under each estimator beside its simulated bias, and targeting curves per user and per paid exposure](figures/overview.png)

**Figure 1.** (a) How the released file was made: advertiser tests randomize users to ads or no ads, ad auctions show an ad to few of the treated users, and before release the labels are negatively sampled (read here as subsampling of non-visitors, the dashed box) and each test is re-balanced to the same treated share. Incremental visits per targeted user (ITT) factor into reach times incremental visits per exposed user. (b) Result 0: the relative visit lift on the released file under each estimator, with its 95% interval (left; the dashed line marks the difference in means, DiM, and HT-design is the pre-registered primary estimator), beside the same estimator's bias against the known lift in the release simulation (right; circles for the main grid, triangles for the second calibration, filled marks for simulated settings that dropped non-visitors and open marks for settings that dropped none, each mark the mean bias over a setting's three releases). (c) Incremental visits per 1,000 users of the evaluation set when each ranking targets its top share of users, with 95% bands: the uplift ranking (ITT*), the two reach rankings, the baseline ranking and random targeting; the vertical line marks the 10% user budget. (d) Incremental visits per 1,000 users against paid exposures for the uplift ranking and the per-exposure ranking (τc*), with the 10% exposure budget circled. The red notes give each result's headline numbers.

Every measured value in this README is written from `results/*.json` by `scripts/make_report.py`, and `tests/test_readme_numbers.py` checks each one against the results key it came from. All results are relative comparisons on Criteo's released, subsampled data, not Criteo's real-world incrementality.

## Headline results

Terms used below:

| Term | Meaning |
|---|---|
| ITT | The effect of being assigned to ads (intention to treat), in incremental visits |
| Reach, e(x) and ê⁻ | The chance that a user assigned to ads is shown one; ê⁻ is a reach model trained on treated non-visitors only, so a visit cannot shape its label |
| HT-design | The pre-registered primary estimator: a Horvitz–Thompson sum over visitors, weighted by a treatment propensity fitted only on non-visitors |
| DiM | The plain difference in means |
| AIPW-p̂ | Augmented inverse-propensity weighting, with cross-fitted outcome models and an all-rows propensity |
| r | The assumed weight of each released non-visitor: one over the share Criteo kept, which it did not publish |
| R2(c) | HT-design corrected for its leftover odds factor at an assumed r |
| Footprint share | The part of the drop from covariate adjustment that is the sampling trace of the ad's own effect |
| ITT\* and τc\* | The best uplift ranking and the best per-exposure ranking, both chosen on the validation fold |
| R(b) and R_Q | The share of ITT\*'s gain over random targeting that the reach ranking reproduces at a user budget b, and the same share measured as a ratio of Qini areas |
| G(b) | τc\*'s incremental visits per 1,000 paid exposures minus ITT\*'s, at an exposure budget b |
| A2.4 and A3 | Reading rules that the first amendment added to `PREREGISTRATION.md`: A2.4 reads the footprint share, and A3 names the ten cells that decide whether Result 2 is robust |
| [a, b] | A 95% paired bootstrap interval |

### Result 0: is the covariate-adjusted "imbalance correction" real?

Criteo's released file shows arm imbalance, and several public analyses "correct" the ad's visit lift with covariate adjustment. Criteo subsampled the labels for privacy without saying how; the working assumption here, which the audit probes but the file cannot confirm, is that non-visitors were subsampled and visitors kept. Under that assumption the users an ad persuades survive the sampling in the treated arm but are often dropped from the control arm, so the ad's own effect shows up as imbalance, and adjusting for it subtracts real effect. The primary estimator, HT-design, weights visits by a treatment propensity fitted only on non-visitors, which that footprint barely touches.

<!-- BEGIN GENERATED: result0 -->
| Relative visit lift, released file | HT-design (primary) | DiM | AIPW-p̂ |
|---|---|---|---|
| Estimate, 95% CI | +27.7% [+26.7, +28.6] | +27.1% [+26.1, +28.0] | +18.5% [+17.7, +19.2] |
| HT-design minus this estimator, points | | +0.66 [+0.46, +0.86] | +9.28 [+8.74, +9.83] |

Covariate adjustment lowers the lift by 8.62 [8.11, 9.15] points from the difference in means. How much of that drop is the sampling footprint of the ad's own effect (the footprint share) depends on how many non-visitors Criteo kept, which it did not publish. With the primary LightGBM propensity the share is 106.3% [104.1, 108.5] for plain HT-design, 93.2% [91.1, 95.4] if 1 in 20 non-visitors was kept (r = 20), 63.1% [59.9, 66.0] if 1 in 5 was kept (r = 5), and -18.8% [-26.6, -11.7] if none was dropped (r = 1), although Criteo says the labels were negatively sampled.

The pre-registered quote is the smallest version among the propensity models that pass the balance check: -26.0% [-34.4, -18.5] (logistic propensity, r = 1), which the pre-registered reading rule (A2.4) reads as "near 0%: the imbalance is real confounding, and the adjusted number is the better guide". That reading does not settle the question. The r = 1 version assumes that no non-visitor was dropped, and in the release simulation below (main grid) it was negative in every release that kept at most 30% of non-visitors (-31.2% to -4.2%) while the true share was 115.6% to 157.5%. The pre-registration's fallback for real confounding also expects HT-design and AIPW-p̂ to agree, and they differ by 9.28 [8.74, 9.83] points.

Bias of each estimator's relative lift, in points, in a simulation of Criteo's documented release pipeline with a known lift: 3 or 8 pooled tests, negative sampling of non-visitors, then re-balancing to the released treated share; calibrated to the released file's rates. Each entry is the range, over the grid's cells in that column, of the mean bias over 3 simulated releases per cell, with nuisance models fitted as on the file. The second calibration gives one feature a design-level imbalance among non-visitors as strong as the file's strongest.

| Estimator | Main grid: at most 10% of non-visitors kept | Main grid: 30% kept | Main grid: none dropped | Second calibration: at most 10% of non-visitors kept | Second calibration: 30% kept | Second calibration: none dropped |
|---|---|---|---|---|---|---|
| HT-design (primary) | -0.8 to +0.5 | +1.7 to +1.9 | +5.9 to +6.9 | +0.0 to +0.8 | +1.7 to +2.4 | +6.4 to +7.0 |
| DiM | -2.4 to -1.3 | -1.5 to -1.0 | -0.3 | -1.0 to +0.3 | -0.2 | +0.5 to +0.7 |
| AIPW-p̂ | -7.6 to -5.6 | -5.0 to -4.2 | -0.3 to -0.2 | -6.9 to -5.7 | -4.7 to -4.6 | -0.2 to -0.1 |

Covariate adjustment (AIPW-p̂) was biased low in every cell where non-visitors were subsampled, in both designs. HT-design was not closer to the truth than DiM in every cell, so the simulation does not show that HT-design beats DiM on the released file; the file's HT-design minus DiM difference is a measured difference, not a bias removed. Neither design reproduces the file's gap between DiM and AIPW-p̂: at most 6.47 points in any simulated release, against 8.62 on the file.

Source: `results/audit.json` → `effects`; `results/pipeline_sim.json`.
<!-- END GENERATED: result0 -->

### Result 1 (H1): is uplift targeting mostly reach targeting?

Share of the best uplift model's incremental visits above random targeting that a ranking by predicted reach alone reproduces, at a user budget of 10% (R) and over the whole budget curve (R_Q).

<!-- BEGIN GENERATED: h1 -->
| Share of the uplift model's gain reproduced by reach | Reach model | HT-design (primary) | DiM | AIPW-p̂ | Label |
|---|---|---|---|---|---|
| R(10%) (quoted) | ê⁻ (treated non-visitors only) | 83.9% [81.2, 86.9] | 100.4% [95.8, 105.6] | 86.4% [83.0, 90.0] | not robust |
| R_Q, whole curve (quoted) | ê⁻ (treated non-visitors only) | 94.1% [91.7, 96.3] | 100.0% [96.9, 103.1] | 95.1% [92.5, 97.7] | not robust |
| R(10%) | ê (all treated users) | 95.7% [93.3, 98.2] | 99.4% [95.8, 103.4] | 94.1% [91.2, 97.1] | not robust |
| R_Q, whole curve | ê (all treated users) | 100.0% [97.5, 102.3] | 100.0% [96.9, 103.0] | 99.0% [96.3, 101.5] | robust |

The best uplift model (ITT*, chosen on the validation fold) is the DR-learner. The reach models are LightGBM classifiers trained only on exposure labels; ê⁻ sees only treated users who did not visit, so a visit cannot shape its label, and the headline quotes the smaller of the two. In every row the share lies above 0 under all three estimators: a model that only knows who gets shown ads captures most of the uplift model's value. Whether reach falls short of the uplift model at all is not robust: under DiM the R(10%) share with ê⁻ is 100.4% [95.8, 105.6] and the paired difference reach − ITT* is +0.02 [-0.23, +0.29] incremental visits per 1,000 users.

Source: `results/headline.json` → `h1`.
<!-- END GENERATED: h1 -->

### Result 2 (H2): whom to target when you pay per exposure?

Incremental visits per 1,000 paid exposures when the budget is a share of the exposures a target-everyone policy would buy. Ranking by incremental visits per exposure is return-on-investment ranking with exposure as the cost, not a new rule; the question is whether it beats standard uplift ranking here.

<!-- BEGIN GENERATED: h2 -->
| Incremental visits per 1,000 paid exposures, 10% exposure budget | HT-design (primary) | DiM | AIPW-p̂ |
|---|---|---|---|
| Ranking by incremental visits per exposure (τc*) | 527.63 [464.77, 595.99] | 510.76 [448.22, 577.38] | 362.24 [306.67, 419.70] |
| Ranking by uplift (ITT*) | 553.27 [521.93, 582.91] | 328.32 [289.90, 362.75] | 347.64 [313.88, 378.63] |
| Difference G(10%) | **-25.64 [-88.19, +46.85]** | **+182.44 [+113.84, +257.66]** | **+14.60 [-43.18, +78.46]** |

Reading under the pre-registered rule (Amendment 1, A3): **not robust**. 9 of the 10 rule cells (HT-design, its R2(c) correction and AIPW-p̂, each at r = 1, 5 and 20, and DiM at r = 1) include 0; DiM at r = 1 is the only cell whose CI excludes 0, and it lies above 0. The HT-design point estimate is negative at every assumed sampling rate, so its sign never changes with the rate. The DiM cell lies above 0 because of ITT*'s set, which is small (0.6% of users) and highly reached (55.4% of its treated users were shown an ad, against 3.6% of all treated evaluation users): on it plain HT-design reads 553.27 incremental visits per 1,000 paid exposures, while DiM (328.32), AIPW-p̂ (347.64) and HT-design corrected for its odds factor at r = 1 (352.31) sit close together. Plain HT-design weights every user by the non-visitor propensity, which on that set (mean 0.87 over its visitors) lies below the share of users treated (91.3%). The correction multiplies each user's propensity odds by (1 − μ̂0)/(1 − μ̂1), and since HT-design's sums run over visitors only, what counts is that factor averaged over visitors: 1.53 over the set's treated visitors, against 1.14 on τc*'s set and 1.12 over all users. Because it exceeds 1 on τc*'s set too, the correction also lowers its value (527.63 to 301.46). Which value is right depends on the sampling rate Criteo withheld (RESULTS.md, H2 and R1).

G(10%) also moves with the split (R6: the same learners refit on two more split seeds, each with its own evaluation set). Under HT-design it is -193.53 [-281.44, -118.43] and -26.86 [-95.44, +41.20], and under DiM +18.40 [-68.01, +99.83] and +180.89 [+116.54, +251.32], against -25.64 and +182.44 on the main split. The bootstrap intervals hold the fitted models and the split fixed, so they leave this variation out.

Source: `results/headline.json` → `h2`.
<!-- END GENERATED: h2 -->

## What is new compared with prior work

| Work | What it does | Difference here |
|---|---|---|
| Fernández-Loría, Hou & Loría (2026), arXiv:2206.12532; code at [`ferlocar/cate-baseline-prioritization`](https://github.com/ferlocar/cate-baseline-prioritization) | Compares baseline and CATE prioritization on this dataset, using assignment (ITT) throughout | Adds reach and a per-exposure cost; their table is replicated here as a correctness anchor (S3 in RESULTS.md, R10 in the robustness section) |
| Rahier et al. (2020), arXiv:2008.03235 | Compliance-aware individual effect estimation on the earlier v1 data, with exposure as the compliance proxy | Uses the reach × per-exposure split for decisions and evaluation, not estimation, on v2.1 |
| Diemert (Criteo AI Lab), "Uplift Modeling for Digital Advertising", keynote slides, ECML uplift modeling workshop ([PDF](https://upliftworkshop.ipipan.waw.pl/pdf/ECML_UM_Keynote.pdf)) | Writes conversion as post-exposure uplift times the probability of exposure plus organic conversion (citing Rahier et al.), and describes unpublished work on a bidding heuristic that over-bids where uplift is high and exposure is low | Practitioner precedent for exposure-aware decisions, so exposure-aware targeting is not presented as new here; the slides give no published method or evaluation, and nothing on reach-only ranking, per-exposure ranking or the sampling footprint |
| Zhou et al. (2023), DRP; Ai et al. (2024), rDRP, arXiv:2407.01065; Du, Lee & Ghaffarizadeh (2019) | Return-on-investment ranking: incremental value over incremental cost. On this dataset DRP and rDRP use visits as the cost and conversions as the benefit; Du et al. introduced cost curves | The per-exposure ranking here is the same idea with exposure as the cost. Relative to these papers, the additions are the reach decomposition, the sensitivity of the cost side to the withheld sampling rate, and evaluation on a randomized holdout with paired intervals |
| Public benchmarks: [`ModitMalhotra/uplift-bench`](https://github.com/ModitMalhotra/uplift-bench); Singh (2026), UpliftBench, arXiv:2604.06123 | Uplift learners are hard to tell apart on this file; one finds every model's Qini within noise of a plain response model | Motivates Result 1: how much of the value does reach alone explain? |
| Public analyses that use the exposure column: [`muyicao07/criteo-ab-uplift`](https://github.com/muyicao07/criteo-ab-uplift), [`mehwishahmed/criteo-ad-incrementality`](https://github.com/mehwishahmed/criteo-ad-incrementality), [`omvyas77/uplift`](https://github.com/omvyas77/uplift), [`Akash-420bit/uplift-criteo`](https://github.com/Akash-420bit/uplift-criteo) | Wald and naive gaps, covariate-adjusted lifts presented as the corrected number, exposure rates by score decile, duplicate counts | As far as their READMEs and code show, none ranks by a reach-only model, reports the reach share of uplift value, ranks by visits per exposure, or separates the sampling footprint from design-level imbalance |
| Nyberg, Kuśmierczyk & Klami (2021); Arno et al. (2026), Rank-Learner, arXiv:2602.03517; Diemert et al. (2021), semi-synthetic benchmark; class flipping for uplift on imbalanced RCT data, arXiv:2412.10009 | Undersampling to train uplift models under class imbalance; selective subsampling of the Criteo trial, checked with a treatment classifier | Here the sampling is the publisher's, on the outcome, and the question is what it does to effect estimates and to covariate adjustment |
| Johnson, Lewis & Nubbemeyer (2017), ghost ads, *Journal of Marketing Research*; Gordon, Zettelmeyer, Bhargava & Chapsky (2019), *Marketing Science* | Measuring ad effects with exposure: ghost ads record, in the control group, the users who would have been shown the ad, so exposed users can be compared with their control counterparts; Gordon et al. compare big field experiments at Facebook with observational methods, which often fail to recover the experimental effect | Context for the exposed-versus-unexposed comparison (S1 in RESULTS.md): the released file has no would-have-been-exposed flag for controls, so the effect on exposed users comes from the Wald (instrumental-variable) estimate, shown beside the naive gap |
| Prentice & Pyke (1979); He et al. (2014) | Odds ratios survive outcome-based sampling and risk differences do not; re-calibration after negative downsampling | Background for Result 0 and for the sampling-rate check R2 |

The literature check behind this table is in [`docs/prior_work.md`](docs/prior_work.md). It covers the sources listed there and is not exhaustive.

## Data and integrity audit

The data card, [`DATA.md`](DATA.md), lists the source and license, the schema, the data contract that `make data` checks (`tests/test_contract.py`), Criteo's documented caveats, and the integrity audit. The caveats that shape every result:

- **Labels were negatively sampled at unpublished rates**, so absolute rates are not Criteo's real rates, and anything that counts non-visitors (users targeted, exposures) depends on the unknown rate. The relative lift and the naive-to-Wald ratio barely move with it:

<!-- BEGIN GENERATED: box -->
| Share of non-visitors kept, q | Relative visit lift | Wald effect on the exposed | Naive gap / Wald |
|---|---|---|---|
| 1 (as released) | 27.1% | 28.70 pp | 1.32 |
| 0.5 | 27.7% | 18.45 pp | 1.32 |
| 0.1 | 28.3% | 4.74 pp | 1.32 |
| 0.05 | 28.4% | 2.46 pp | 1.32 |

Source: `results/audit.json` → `s1.sampling_rate_box`. Arithmetic on the released counts if non-visitors were kept at rate q in both arms (re-weighted by 1/q). Not a result.
<!-- END GENERATED: box -->

- **Each test was re-balanced to the same treated share after the sampling**, and the file pools several advertisers' tests whose identity is not released. The arm imbalance that remains among non-visitors fits these design steps rather than the ad's effect (its cause cannot be identified from the file), and a propensity fitted on non-visitors corrects it to the extent the features identify the test.
- **Features are hashed and randomly projected**, so no single feature can be interpreted. Identical feature vectors recur; they are keyed on the exact float64 values and never split across training and evaluation.
- **Exposure is measured in the same two-week window as visits**, and Criteo's paper says bids react to user activity. The reach model ê⁻ is trained on non-visitors only, so a visit cannot shape its label.

**Why HT-design is primary.** Under the working assumption visits are never sampled away, so a Horvitz–Thompson sum over visitors, weighted by each arm's inclusion odds, counts incremental visits whatever the non-visitor sampling rate. Among non-visitors the arm odds show the design with almost no trace of the ad's effect, so a propensity fitted there corrects design-level imbalance without subtracting the effect. The leftover factor makes HT-design's relative lift an odds ratio, which reads high when visit rates are not small; the R2(c) correction removes it at each assumed sampling rate. The all-rows propensity and every outcome-model adjustment (Lin, CUPAC, AIPW) absorb the footprint, because under that assumption the released file's treated share is raised where the ad works.

## Method

- **Questions and estimands.** Result 0 compares the visit lift under the difference in means (DiM), HT-design and the covariate-adjusted family (CUPAC, Lin, AIPW with the all-rows propensity or a constant one, post-stratification), and computes the footprint share. Result 1 compares the incremental visits per user of a reach ranking and the best uplift ranking above random, at a 10% user budget (R) and as the ratio of Qini areas (R_Q). Result 2 compares incremental visits per paid exposure of the per-exposure ranking (incremental visits per exposure, ITT̂ / ê) and the best uplift ranking at an exposure budget of 10% of planned exposures (G).
- **Models.** LightGBM with the settings of Fernández-Loría et al., except the design propensity p̂_nv, which is more heavily regularized, and a logistic regression that cross-checks it. Nuisances: visit models by arm, reach ê (exposure labels of treated users; its loader never reads an outcome column), reach ê⁻ (treated non-visitors only), the design propensity p̂_nv (non-visitors of both arms, heavily regularized) and an all-rows propensity. Learners: S-, T-, X- and DR-learners for the uplift ranking, a ratio learner with floors and a doubly robust Wald learner for the per-exposure ranking, and mixed-cost rankings.
- **Selection and evaluation.** The best uplift learner (highest validation Qini) and the best per-exposure learner (highest validation value per paid exposure) are chosen on a validation fold and written to `results/selection.json`; only then is the evaluation set scored, once. Every evaluation stage checks recorded hashes and times of that order and refuses to run from uncommitted code.
- **Estimators.** Every policy value is reported three ways: HT-design (primary), DiM (prior work) and AIPW with cross-fitted evaluation nuisances and the all-rows propensity (AIPW-p̂). A conclusion whose direction or significance changes between them is labelled "not robust".

<!-- BEGIN GENERATED: method_facts -->
Models are fit on 7,825,381 users, stop early and are selected on a validation fold of 1,955,303 users, and are evaluated once on 4,198,908 held-out users (630,086 of them controls); the split is grouped by exact feature vector, so identical users never straddle it. Intervals come from a paired Poisson bootstrap over evaluation users with 2,000 replicates, the same draw for every policy and estimator. Source: `results/splits.json`, `results/headline.json`.
<!-- END GENERATED: method_facts -->

## Robustness

R1 compares estimators, R2 re-weights non-visitors by an assumed inverse sampling rate r (R2(c) also corrects HT-design's odds factor at r), R3 drops every duplicated feature vector and clusters the bootstrap by feature vector, R5 varies the per-exposure learner, R6 refits the headline models on two more split seeds, and R7 uses conversions as the outcome.

<!-- BEGIN GENERATED: robustness -->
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

A check holds when every 95% CI it reports has the same sign class (above 0, includes 0, below 0) as the primary HT-design estimate; for H1 that is the share and the paired difference reach − ITT*, for H2 the gain G. R4 (both reach models) runs through every H1 row.

R9 asks the release simulation, at exact expectations, whether each estimator gets the sign of a known policy difference right. ITT ranking minus reach ranking: HT-design 20 of 20 cells, R2(c) 20, AIPW with the true nuisances 20, DiM 10. G with every non-visitor weighted as released: HT-design 13, R2(c) 19, AIPW 19, DiM 16; with non-visitors weighted by the true inverse sampling rate: HT-design 18, R2(c) 20, AIPW 20, DiM 20. R8 (mixed cost, report-only) and R10 (the replication of Fernández-Loría et al.: all 9 compared values within the planned 0.3 incremental visits per 1,000 users of the published table, largest difference 0.26) are in RESULTS.md.

Source: `results/robustness/summary.json` (table: `summary.md`).
<!-- END GENERATED: robustness -->

## Limitations

- Rates are released-file rates. Criteo withheld the sampling rate, so per-user and per-exposure values move with it; R2 brackets it but cannot recover it.
- Arm-specific sampling inside a test would bias every estimator, HT-design included, and the file cannot detect it.
- The weight of each advertiser test in the release is not published, so every lift is the lift in the released mix of tests.
- Exposure counts users shown at least one ad, not impressions, and Criteo mostly sells per click; the per-exposure results cover per-exposure pricing only.
- New targeting would change which auctions are won, so reach is not fixed under a new policy. An online test at equal spend is the way to settle the per-exposure question.
- Reading the per-exposure ratio as the effect on users who are shown an ad needs the exclusion restriction (assignment acts only through exposure) and exchangeable arms within each feature vector; the per-exposure ranking itself needs neither.

## Reproduce

```bash
make setup        # uv sync (locked dependencies)
make all          # data, audit, train, evaluate, robust-r6, robust, figures, demo, report
make test         # the CI suite: synthetic data, no download needed
make test-slow    # tests on the download and on make all's outputs in data/
make fresh-check  # CI's steps on a fresh clone of HEAD
```

`make all` downloads the file from Criteo's Hugging Face copy, checks its SHA-256 and builds everything from an empty `data/` directory; `make help` lists the single steps. Python 3.12 with [uv](https://docs.astral.sh/uv/) (CI pins `uv==0.13.0`); CPU only. It also needs git, make, bash and curl. LightGBM needs an OpenMP runtime: on macOS run `brew install libomp` first (LightGBM's macOS wheel loads Homebrew's `libomp.dylib` and does not include one); on Linux it loads `libgomp.so.1` (`apt install libgomp1` where it is missing, as in minimal container images). Work from a git clone, not a ZIP download: the evaluation, robustness and demo stages, and one test of `make test`, read the git commit.

<!-- BEGIN GENERATED: reproduce -->
On a fresh clone of this repository at commit `3204015`, every target of `make all` ran in order from an empty `data/` directory and finished: 17,526.7 seconds of wall-clock time (292 min, 4.9 hours) on an Apple M3 Pro laptop with 11 cores and 18 GB of memory, capped at 5 threads. Seconds per target: `data` 61.9, `audit-file` 2,551.1, `sim` 11,033.8, `fit` 706.5, `select` 108.7, `score` 117.9, `evaluate` 1,267.4, `robust-r6` 1,040.5, `robust` 520.4, `figures` 7.7, `demo` 110.6, `report` 0.2. Another long job shared the laptop during the run, so these times include contention: the one-minute load average, read when each target started and ended, ranged from 1.7 to 8.8, while this run's compute libraries were capped at 5 threads. The largest size of `data/` after a target was 7.3 GB.

All 25 results files of the fresh run matched this repository's as committed at that commit: 6 identical, 10 differing only in runtime fields (times, durations, commit hashes and run logs) and 9 differing only in runtime fields and in the file hash they record for `results/selection.json`, a file whose own differences are runtime fields only. Against the versions committed at that commit, the regenerated `results/robustness/summary.md`, README.md and DATA.md were identical and RESULTS.md differed in 1 line, with the same numbers apart from recorded times and hashes. After that commit, 3 results files changed in value in this repository (`docs/data/curves.json`, `results/robustness/r1_estimators.json` and `results/robustness/summary.json`); they were re-run from committed code here, not on the clone, and the commits are listed in `docs/decisions.md`.

Source: `results/reproduction.json`.
<!-- END GENERATED: reproduce -->

## Demo

A static budget planner, live at <https://jinnn11.github.io/criteo-exposure-uplift/> (source in [`docs/`](docs/)), shows each policy's value at any budget under per-user, per-exposure or mixed pricing, with the assumed non-visitor sampling rate and the estimator as inputs. It reads only aggregates (`docs/data/curves.json`).

<!-- BEGIN GENERATED: demo -->
The planner shows HT-design by default and can switch to DiM, AIPW-p̂ or HT-design R2(c); it marks a recommendation as estimator-sensitive when, under another estimator, the recommended ranking's 95% interval for incremental visits per 1,000 users lies wholly below another ranking's point estimate at the chosen budget. That matters most for rankings that pick few, highly reached users: at r = 1 and a 10% exposure budget, HT-design puts the baseline and response rankings at 641.72 and 636.20 incremental visits per 1,000 paid exposures, while DiM, AIPW-p̂ and R2(c) put them at 157.07 to 250.62. Source: `results/bootstrap_ci.json`.
<!-- END GENERATED: demo -->

To open it locally:

```bash
python3 -m http.server -d docs 8000   # then open http://localhost:8000
```

## Repository map and tests

| Path | What it holds |
|---|---|
| `scripts/` | One script per pipeline step, in run order: download and convert, audit and release simulation, training, selection, evaluation, robustness, figures, demo export, report |
| `src/ceu/` | The package: data and splits, effect estimators, the release simulation, nuisances and learners, policy values and the bootstrap, report generators |
| `results/` | Every number, as JSON; `results/robustness/` holds the robustness checks |
| `figures/` | Figure 1, the audit figure, the reach-share and per-exposure figures, the thumbnail |
| `docs/` | The budget planner, `decisions.md` (design choices, step by step) and `prior_work.md` |
| `tests/` | Unit tests on synthetic data, plus slow tests on the downloaded file |

<!-- BEGIN GENERATED: tests -->
The suite has 217 tests, all passing: 178 run on synthetic data without the download (the CI suite, `make test`), and 39 check the downloaded file, the saved splits and models and the recorded order of selection and scoring (`make test-slow`). Line coverage of `src/ceu` is 89.4% under both the CI suite and the full suite (the slow tests reach no line of it that the CI suite misses); the pipeline scripts are exercised by `make all` rather than by unit tests (11.4% of their lines run under the full suite). Source: `results/test_coverage.json`.
<!-- END GENERATED: tests -->

## Design decisions

The full reasoning, step by step, is in [`docs/decisions.md`](docs/decisions.md).

- I committed the analysis plan, with HT-design as the primary estimator, before I converted the data, and I kept HT-design primary after the audit. So this README prints one pre-registered reading that my own simulation undercuts.
- Where the plan left a rule open, I added a dated amendment before any result it governs existed. One correction came after the results, to the H1 robustness label. RESULTS.md lists it as a deviation, and it could only make the label stricter.
- I defined duplicates by my own hash of the exact float64 features, because a float32 cast merges distinct feature vectors. The split, the cluster bootstrap and R3 all group by that key. The cost is that I maintain the hash and its collision check myself.
- Bids react to user activity, so a visit can trigger a later exposure. That's why I fit a second reach model on treated non-visitors only. It learns from fewer exposed users, and the headline quotes its share, the smaller of the two.
- I picked both learners on a validation fold and scored the evaluation set once. The order is checked from recorded hashes and times, and each evaluation stage refuses to run from uncommitted code. The validation fold also drives early stopping, so its scores run a bit optimistic, and I use them only to choose.
- One set of bootstrap weights is shared by every policy, estimator and sampling weight, so all comparisons are paired, and point estimates and replicates go through the same code. The intervals hold the fitted models and the split fixed; R6 shows what a new split does.
- I tested the estimators on a full-size simulation of Criteo's release pipeline, refitting the nuisance models as on the file, in a main grid and a second calibration. A grid takes hours, so each cell has only three releases, with exact expected biases beside them.
- I report every policy value under three estimators, and I label a result not robust when its direction or significance changes from one estimator or assumed sampling rate to another. That leaves Result 2 unresolved, which a single estimator would have hidden.
- The audit writes nothing that the policy pipeline reads.
- To finish on time I cut the TikZ figure and the EconML DRIV cross-check, so DR-Wald is the only other per-exposure learner I tested. The λ sweep is a table in RESULTS.md, not a figure.

## License and citation

- Code: MIT ([`LICENSE`](LICENSE)), copyright Nathan Sankaran. Derived results (`results/`, `figures/`, `docs/data/`): CC BY-NC-SA 4.0 ([`LICENSE-DATA.md`](LICENSE-DATA.md)). The raw file is never committed or re-hosted.
- Data: Criteo Uplift Prediction Dataset v2.1, from Criteo's Hugging Face copy (<https://huggingface.co/datasets/criteo/criteo-uplift>). Please cite Criteo's papers:
  - Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R. (2018). A Large Scale Benchmark for Uplift Modeling. AdKDD & TargetAd Workshop, KDD.
  - Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R., Gregoir, T., Rahier, T. (2021). A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling. arXiv:2111.10106.
