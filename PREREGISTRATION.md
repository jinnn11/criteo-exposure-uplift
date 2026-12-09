# Pre-registration

Project: exposure-aware uplift targeting and a randomization audit on the Criteo Uplift Prediction Dataset v2.1 (13,979,592 users from randomized advertising tests).

The commit that adds this file is the pre-registration. Its hash is quoted in `RESULTS.md`. Any later change to the analysis plan is listed in `RESULTS.md` under "Deviations from the pre-registration", with the date and the reason; this file is not edited after its first commit except to fix typos.

## 0. When this was written, and what was already known

Written and committed on 9 December 2026.

**This plan is not blind to the data's marginal counts.** It was written *after* a public count pre-check of the released file: Hugging Face dataset-viewer count queries over the full file gave the arm, exposure, visit and conversion counts, and the share of users above five feature thresholds by arm, among all rows, non-visitors and visitors. Those pre-checks showed arm differences on all rows up to |z| ≈ 36, which vanish among non-visitors for three features (f0, f4, f9) but persist among non-visitors for two (f6, f7, |z| ≈ 18). It was also written after reading the READMEs and result files of public analyses of this file, several of which "correct" the visit lift from +27.1% to about +20% with covariate adjustment. The only effect-like numbers known were released-file marginal quantities that follow from the public counts (difference-in-means visit lift +27.1%, ITT 1.034 pp, Wald effect on the exposed 28.70 pp) and the published numbers of those analyses.

The choice of primary estimator was informed by analytic arguments (section 2) and by small uncalibrated toy simulations of the release pipeline run during planning. Those toy numbers are never cited.

**Committed before** this repository converted the data or computed, on the real file: any balance table, classifier two-sample test, duplicate profile, footprint test, propensity or outcome model, any HT-design or covariate-adjusted effect estimate, any uplift or reach learner, and any policy value.

Descriptive-diagnostic settings that feed no estimator (balance-table binning, the two-sample classifier's settings) are recorded in `docs/decisions.md`.

## 1. Data, notation, identification

- Released file: Criteo Uplift Prediction Dataset v2.1 from Criteo's Hugging Face copy (SHA-256 `2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc`). Criteo negatively sampled the labels non-uniformly for privacy and sub-sampled every test to the same 85% treated share; the rates were not released.
- `X`: the 12 features. `T`: assignment, P(T=1) = 0.85 by design. `D`: exposure, with D = 0 whenever T = 0. `Y`: visit (primary outcome). Conversion is secondary.
- `e(x) = P(D=1 | T=1, X=x)` (reach); `μt(x) = P(Y=1 | T=t, X=x)`; `ITT(x) = μ1(x) − μ0(x)`.
- Assumptions: one-sided noncompliance (checked by the data contract: no exposed controls) and exclusion (assignment affects visits only through being shown an ad). Then `ITT(x) = e(x) · τc(x)`, with τc(x) the complier effect.
- On the released file the ratio `ITT(x)/e(x)` is read as **incremental visits per exposed user** (an ROI ratio). Its reading as τc(x) is kept for the textbook check S1.
- Every result is a relative comparison **on the released data**. Absolute rates depend on the withheld sampling rate and are never presented as Criteo's real-world effect.

## 2. Primary estimator: HT-design

Policy values and effects are Horvitz–Thompson sums:

`incremental visits in S = Σ_{i∈S} [ T_i·Y_i / p̂_nv(x_i) − (1 − T_i)·Y_i / (1 − p̂_nv(x_i)) ]`

- `p̂_nv(x)` is the treatment propensity fitted **only on non-visitors** of both arms, on training data only: LightGBM, binary objective, learning rate 0.05, `num_leaves=15`, `min_data_in_leaf=50000`, early stopping after 50 rounds on validation non-visitors' log-loss. It is clipped to [0.75, 0.95] and the clip rate is reported. It is cross-checked with a logistic regression on decile dummies of all 12 features, with both calibration plots reported. It is then applied to the validation and evaluation sets and never sees an evaluation outcome.
- For the audit (Result 0), which estimates effects on the whole file, `p̂_nv` is 5-fold cross-fitted over the whole file.
- Relative lift under HT-design: `Σ T·Y/p̂_nv ÷ Σ (1−T)·Y/(1−p̂_nv) − 1`.

Design grounds, fixed before any estimate:

1. Visits are never sampled away; only non-visitors are. A sum over visitors weighted by each arm's inclusion odds counts the original incremental visits whatever the non-visitor sampling rate, with each test scaled by the share of its rows that survived re-balancing.
2. Within a test, non-visitors' arm odds equal the design odds after any re-balancing, times `(1 − p1)/(1 − p0)`, where p0 and p1 are a user's original visit probabilities without and with the ad. Arm-equal negative sampling does not change these odds, so `p̂_nv` corrects design-level imbalance without subtracting the ad's effect. The leftover factor makes HT-design's relative lift estimate the original odds ratio rather than the risk ratio, so it reads slightly high when original visit rates are not small.
3. The all-rows propensity and every outcome-model adjustment (Lin, CUPAC, AIPW with any propensity) absorb the sampling footprint of the ad's effect, because in the released file P(T=1 | x) is raised where the ad works.

**R2(c) correction of the leftover factor.** At an assumed non-visitor weight r (r = 1/q, the inverse of the share of non-visitors kept), multiply `p̂_nv`'s odds by `(1 − μ_0,r(x)) / (1 − μ_1,r(x))`, where `μ_t,r = μ̂_t / (μ̂_t + r(1 − μ̂_t))` (re-calibration after negative downsampling) and μ̂_t are out-of-fold outcome models.

**Always reported alongside the primary:**

- **DiM**: the difference in means within the set (the estimator of prior work);
- **AIPW-p̂**: covariate-adjusted AIPW with cross-fitted outcome models (3-fold on the evaluation set for policy values; 5-fold for the audit) and the all-rows propensity p̂(x).

**Robustness label.** A conclusion whose direction or significance flips between HT-design and either DiM or AIPW-p̂ is labelled "not robust".

**What HT-design cannot fix**, stated as limitations: arm-specific sampling rates inside a test (not identifiable from the file); the unknown sampling rate itself, for anything that counts users or exposures (bracketed by R2); and the weight of each test ("the lift in the released mix of tests").

## 3. Hypotheses and primary readouts

### Result 0: is the covariate-adjusted "imbalance correction" real?

Question: how much of the released file's arm imbalance is the sampling footprint of the ad's own effect, how much is design-level imbalance, and is the covariate-adjusted correction (+27.1% → about +20%) a correction at all?

Audit outputs (`results/audit.json`): per-feature balance (standardized mean difference, z, decile-bin chi-square) on all rows, non-visitors, visitors and rows whose feature vector is unique in the file; a classifier two-sample test (cross-validated AUC with CI) on all rows and on non-visitors; the footprint test (slope of logit p̂(x) − logit(0.85) on log[(1 − μ̂0(x))/(1 − μ̂1(x))], with a bootstrap CI; supporting evidence only); prognostic-score balance; the duplicate profile on the float64 feature-vector key; the visit ITT and relative lift under DiM, HT-design (plain and R2(c) at r = 1, 5, 20), CUPAC, Lin, AIPW with p̂(x), AIPW with p = 0.85 and post-stratification on f6 × f7 decile bins; and a pipeline simulation with a known truth.

**Primary readouts:**

1. The relative visit lift under **HT-design (plain), DiM and AIPW-p̂**, side by side, with paired Poisson-bootstrap 95% CIs and their paired differences.
2. The **footprint share** `F = (ITT_HT-design − ITT_AIPW-p̂) / (ITT_DiM − ITT_AIPW-p̂)`, with a paired bootstrap CI, computed four ways: plain HT-design and HT-design R2(c)-corrected at r = 1, 5 and 20. **The headline quotes the smallest of the four.**

Reading of F: 100% or more means the whole public correction is footprint (above 100%: the design-based estimate exceeds even DiM, which outcome sampling alone produces); near 0% means the imbalance is real confounding and the adjusted number is the better guide; in between means both are present.

**Pipeline simulation with known truth:** pooled tests with one-sided exposure, negative sampling of non-visitors at test-specific rates equal across arms, then per-test re-balancing to exactly 85% treated; calibrated to the released marginals (visit rates 4.85% / 3.82%, exposure 3.6%, exposed visit rate 41.5%) and to the qualitative imbalance pattern; grid q ∈ {0.02, 0.05, 0.1, 0.3, 1} with 3 or 8 tests; each estimator's bias in the relative lift against the truth with Monte Carlo CIs, including plain HT-design and HT-design corrected at the true q. A claim about the estimators is made only where it holds across the whole grid.

The audit changes the narrative, never the method: HT-design stays primary whatever Result 0 finds.

### H1: is uplift targeting mostly reach targeting?

> On the randomized holdout, what share of the best ITT uplift learner's targeting value is reproduced by ranking users only by predicted reach, from a model trained only on treated users' exposure labels?

- Two reach models, both primary: **ê(x)**, trained on all treated users' exposure labels (its script never loads `visit` or `conversion`); **ê⁻(x)**, trained only on treated **non-visitors** (`visit` is read only as a row filter).
- Value: incremental visits per 1,000 users above random targeting, HT-design. `V_π(u) = (1000/N) · Σ_{i∈S_π(u)} h^Y_i`, `h^Y_i = T_i·Y_i/p̂_nv(x_i) − (1−T_i)·Y_i/(1−p̂_nv(x_i))`, where S_π(u) is the top ⌈uN⌉ evaluation users by score.
- Estimand: `R(u) = [V_reach(u) − u·V(1)] / [V_ITT*(u) − u·V(1)]`, and `R_Q = Q_reach / Q_ITT*`, with the Qini `Q_π = mean over u = 1%, 2%, …, 100% of [V_π(u) − u·V(1)]`.
- **Primary readouts: R(10%) and R_Q, each for ê and ê⁻. For each readout, the headline quotes the smaller of the ê and ê⁻ values.** Other budgets are reported as curves.
- **Ratio stability rule:** if the 95% CI of the denominator `V_ITT*(u) − u·V(1)` includes 0, the paired difference `V_reach(u) − V_ITT*(u)` is reported instead of R. R may exceed 100% and is then reported as measured.
- ITT* is the best ITT learner, selected on the validation fold (section 5).

### H2: whom to target when you pay per exposure?

> When cost is per paid exposure, how many more incremental visits per 1,000 paid exposures does ranking by estimated incremental visits per exposure τ̂c(x) deliver than ranking by ITT uplift?

- Planned exposures `E_all = Σ_i ê(x_i)` over the evaluation set; `S_π(b)` is the shortest prefix of policy π with `Σ ê ≥ b·E_all`.
- `VPE_π(b) = 1000 · Σ_{S_π(b)} h^Y / Σ_{S_π(b)} h^D`, with `h^D_i = T_i·D_i/p̂_nv(x_i)`. DiM version `1000·(ȳ_T − ȳ_C)/d̄_T`; AIPW version `1000 · Σ Γ^Y / Σ Γ^D`. Incremental visits per 1,000 users and realized exposures (Σ h^D) are reported at the same planned budget.
- **Primary readout: `G(10%) = VPE_τc*(10%) − VPE_ITT*(10%)`** at an exposure budget of 10% of `E_all`, with a paired bootstrap CI, plus the relative gain `G(10%)/VPE_ITT*(10%)`. Budgets 1, 2, 5, 20 and 50% are reported as a curve, with the response, baseline, reach and random rankings for comparison.
- **H2 robustness requirement:** G(10%) is called robust only if its sign and significance hold at r = 1, 5 and 20 (R2) **and** under both HT-design and AIPW-p̂ (R1). Otherwise the result is reported as "depends on the unknown sampling rate", with the crossing point.
- τc* is the best τc learner, selected on the validation fold (section 5).

### Secondary results

- **S1, naive vs IV:** the exposed-vs-unexposed and exposed-vs-control gaps against the Wald effect on the exposed, for visits and conversions. A correctness check against published values, labelled released-file values; the naive-to-Wald ratio is the number that travels.
- **S2:** CI widths of the ITT under CUPAC, Lin and AIPW vs DiM and HT-design. Not framed as variance reduction, because adjustment changes the estimand here (Result 0).
- **S3:** replication of Fernández-Loría, Hou & Loría (arXiv:2206.12532 v9, Tables 4 and 8) with their own estimator (difference in means within the top u) and setup.
- **S4:** calibration of τ̂c by decile against the within-decile HT-design ratio Σh^Y / Σh^D.

## 4. Policies (targeting scores)

P0 random; P1 baseline μ̂0(x); P2 threshold −|μ̂0(x) − 0.5|; P3 response μ̂1(x); P4 reach ê(x); P4b reach ê⁻(x); P5 S-learner; P6 T-learner; P7 X-learner (g = treated share of training); P8 DR-learner (AIPW pseudo-outcome, 2-fold cross-fitted nuisances, p̂ = p̂_nv); P9 per-exposure ratio `ITT̂*(x) / max(ê(x), f)`; P10 per-exposure DR-Wald (regression of `ψ = θpre + (Γ^Y − θpre·Γ^D)/max(ê, f)` on X, θpre = the P9 score); P11 mixed cost `ITT̂*(x)/(λ + ê(x))`, λ ∈ {0.01, 0.03, 0.1}. Learners use LightGBM with learning rate 0.05, 63 leaves, at least 200 observations per leaf, up to 2,000 rounds, early stopping after 50 rounds on the validation fold. Pseudo-outcomes are used only to train P8 and P10; evaluation always uses HT-design.

## 5. Splits, selection and leakage guards

- One **group split by feature vector**: each float64 feature-vector key is assigned with a seeded hash (salt 20261209) to training (70%) or evaluation (30%). Inside training, a 20% validation fold, also grouped. Identical feature vectors never straddle splits.
- What may be fit on what: μ̂0 on training controls; μ̂1 on training treated; ê on training treated (exposure label only); ê⁻ on training treated non-visitors; â (exposure among treated visitors, R2 re-scoring only) on training treated visitors; p̂_nv on training non-visitors of both arms; the all-rows propensity p̂ on training data, both arms; all learners on training data. Evaluation nuisances for AIPW-p̂ are fitted within 3 evaluation folds and never shared with policy models. No model sees an evaluation row during fitting, early stopping, or the choice of floors, λ, budgets or p̂_nv.
- `exposure`, `visit` and `conversion` never enter a feature matrix.
- **Selection rules:** the best ITT learner is the one with the highest validation Qini among the S-, T-, X- and DR-learners; the best τc learner is the one with the highest validation VPE at a 10% exposure budget, between the ratio learner (floor f at the 0.1th, 1st or 5th percentile of ê on validation) and the DR-Wald learner. Validation metrics use HT-design with p̂_nv from training. The choice is written to `results/selection.json` before evaluation; the evaluation script refuses to run if that file is missing or newer than the score files.
- Evaluation-set scores are written once, with a hash in `results/manifest.json`; evaluation reads only that file.
- The audit reads all rows, including evaluation outcomes. It computes no policy value, changes no method and writes nothing the policy pipeline reads.

## 6. Budgets and grids

- User budgets u ∈ {1, 2, 5, 10, 20, 50}% (the Qini uses u = 1%, …, 100%); primary u = 10%.
- Exposure budgets b ∈ {1, 2, 5, 10, 20, 50}% of E_all; primary b = 10%.
- λ ∈ {0.01, 0.03, 0.1}. Non-visitor weights r ∈ {1, 2, 5, 10, 20}; the H2 robustness rule uses r = 1, 5 and 20.

## 7. Uncertainty

- Paired Poisson bootstrap over evaluation users (weights w_i ~ Poisson(1)), 2,000 replicates for headline numbers and 500 for robustness grids, with a fixed seed. The same weight draw is used for every policy. Sets S_π(u) and S_π(b) are fixed at their full-sample cut points. 95% percentile intervals; ratios (R, VPE, relative lift, the footprint share) are computed per replicate.
- For HT-design, p̂_nv is fit on training data, so the bootstrap over evaluation users captures the evaluation-sampling variance. For AIPW-p̂, cross-fitted nuisance scores are treated as fixed.
- Cluster variant (R3): one Poisson weight per feature-vector group.
- "Found" or "showed" is used only when the 95% CI excludes the null.

## 8. Robustness checks

| ID | Check |
|---|---|
| R1 | HT-design vs HT with p = 0.85 vs DiM vs AIPW-p̂ vs AIPW with p = 0.85 vs post-stratification on f6/f7 bins |
| R2 | Unknown non-visitor sampling rate: non-visitor weight r ∈ {1, 2, 5, 10, 20} in both arms; (a) policies as trained; (b) analytic re-scoring `μ_t,r = μ̂_t/(μ̂_t + r(1 − μ̂_t))`, `e_r = [μ̂1·â + r(1 − μ̂1)·ê⁻] / [μ̂1 + r(1 − μ̂1)]`; (c) corrected HT-design (section 2) |
| R3 | Drop every row whose feature vector occurs more than once (both arms; never keep-first); cluster bootstrap by feature vector |
| R4 | ê vs ê⁻ throughout (ê⁻ is the cost model inside R2) |
| R5 | τc floor at the 0.1th, 1st and 5th percentiles; ratio vs DR-Wald |
| R6 | Two extra split seeds, refitting only the headline models with the main run's hyperparameters |
| R7 | Conversion as the outcome |
| R8 | λ sweep (P11) |
| R9 | The pipeline simulation applied to policy metrics: does each estimator rank two known policies correctly? |
| R10 | Fernández-Loría et al. replication (S3) |

## 9. Pre-written fallback readings

- H1 share small: report the share of uplift value *not* explained by reach, with the rank correlation between ITT̂* and ê.
- H2 no detectable gain: report a tight null (95% CI upper bound on the gain per 1,000 paid exposures) and the λ sweep.
- H2 flips with r: report the crossing r; the per-exposure decision cannot be settled from the released file.
- Result 0 finds real confounding (share near 0% and the simulation fails to reproduce the pattern): report that the adjusted numbers are the better guide and that HT-design and AIPW-p̂ agree.
- Arms turn out balanced: report "randomization checks passed"; S2 becomes a variance-reduction result.

## Amendments

### Amendment 1, 9 December 2026: rules the plan left open

**Why here, and when.** The opening paragraph of this file promised that later changes would be listed in `RESULTS.md` and that this file would change only for typos. This amendment is appended instead, because it was written before any result it governs existed and a reader of the plan needs it next to the plan. `RESULTS.md` will list it under "Deviations from the pre-registration" as well. The text above this section is unchanged from commit `db63e78` (`git diff db63e78 -- PREREGISTRATION.md` shows only this section).

**What existed when it was written.** `results/contract.json`, `results/manifest.json` and the descriptive parts of `results/audit.json`: `precheck`, `balance`, `row_order` (the file's 13 arm-pure blocks, with their visit, exposure and conversion rates), `duplicates` (including difference-in-means lifts on duplicate subsets), `s1` (released-file marginal ITT, Wald and naive gaps) and `c2st` (out-of-fold treatment classifiers on all rows and on non-visitors). Nothing else: no p̂_nv, outcome model, footprint test or prognostic score; no HT-design, CUPAC, Lin, AIPW or post-stratified estimate; no pipeline simulation; no split, learner or policy value.

#### A1. Checking that p̂_nv corrects the design imbalance (Result 0)

A propensity that learns nothing is perfectly calibrated, so calibration plots cannot show that p̂_nv works. With a constant propensity, arithmetic on the released counts puts the footprint share F at about 100% or above for any adjusted estimate below the difference in means: the "entirely footprint" reading, whatever the truth. F is therefore read only together with the following, all computed with the audit's cross-fitted p̂_nv (section 2) before F is interpreted.

1. **Discrimination (report-only).** The out-of-fold AUC of p̂_nv among non-visitors, next to the non-visitor C2ST AUC (`results/audit.json` → `c2st.nonvisitors`), and the share of the C2ST's excess AUC over 0.5 that p̂_nv reaches.
2. **Balance after weighting (the pass/fail check).** Among non-visitors, weight treated rows by 1/p̂_nv and control rows by 1/(1 − p̂_nv), with p̂_nv clipped as in section 2. The check **passes** if each of the 12 features (exact float64 values) and the out-of-fold prognostic score has a weighted mean difference with |z| < 5, where z uses the linearized standard error with the weights treated as fixed. Reported whatever the outcome: each weighted SMD and z, and a weighted C2ST (the non-visitor C2ST re-run with these weights as sample weights in fitting, early stopping and the AUC, with the same folds and settings), with its AUC, a weighted-DeLong 95% CI, and the share of the unweighted C2ST's excess AUC that the weighting removes.
3. **The logistic cross-check (section 2) as a second propensity model.** The logistic regression on decile dummies of all 12 features (bins as in A5.3, no penalty), cross-fitted on non-visitors in the same folds, gets the same checks, and every F is computed with it too.
4. **A propensity that corrects nothing.** Every F is also computed with p̂_nv replaced by a constant, the treated share among non-visitors. These values, F_null, are what an under-fitted p̂_nv drifts toward.
5. **A report-only sensitivity.** A less regularized p̂_nv with the C2ST's settings (63 leaves, at least 200 rows per leaf, otherwise as in section 2) gets the same checks and F values. It never supplies the quoted F.
6. **Which F is quoted.** Each propensity model gives the four versions of F in section 3. The quoted F is the version with the smallest point estimate among the models that pass the balance check (the primary LightGBM p̂_nv and the logistic model of A1.3), with that version's own paired-bootstrap CI. If neither passes, it is the smallest of all eight, labelled "design correction incomplete".
7. **Reading a labelled F.** If a propensity under-corrects, moving estimates in the right direction but not far enough, F lies between the true share and F_null. A labelled F is therefore a bound: an upper bound on the footprint share when it is below F_null for the same version, a lower bound when above. A labelled F is never described as "entirely" footprint, in `RESULTS.md`, the README or anything drawn from them. It supports "mostly" only as a lower bound whose 95% CI lies above 50%, and "near 0%" only as an upper bound whose CI lies below 50%. Otherwise it reads "inconclusive".
8. **The pipeline simulation fits p̂_nv as on the real file.** HT-design in the simulation uses a p̂_nv fitted with the section 2 LightGBM settings, cross-fitted in 5 folds with early stopping as in A5.2, on simulated releases with the real file's row count, not cell means on the true strata. The oracle-strata version is reported beside it as the target; the gap between the two is the under-fitting bias. The balance check and F are computed on each simulated release too, so the check's ability to flag an under-fitted p̂_nv is measured where the truth is known. The number of full-size replications per grid cell, at least 3, is fixed in `docs/decisions.md` from a timing run before the grid runs. The unit test with strata cell means stays, as a test of the estimator's target.

#### A2. Reading the footprint share F

The 50% and 100% thresholds were fixed when the analysis was planned; they are written down here so that the wording follows from the CI. The rules apply in order to the quoted F and its 95% paired-bootstrap CI, and the first that matches gives the reading.

1. If the 95% CI of the denominator, ITT_DiM − ITT_AIPW-p̂, includes 0, F is not reported. The readout is the three lifts and their paired differences.
2. If the CI lies above 50%: "mostly footprint". "Entirely" is used only if, in addition, the CI reaches 100% (its upper bound is at least 100%), the point estimate is at least 100%, and the propensity behind the quoted F passed the balance check (A1.2).
3. If the CI lies above 0%: "both footprint and design-level imbalance", with F and its CI.
4. If the CI lies below 50% (so it includes 0% or lies below it): "near 0%: the imbalance is real confounding, and the adjusted number is the better guide".
5. Otherwise (the CI includes 0% and reaches 50%): "inconclusive"; the three lifts carry the result.

A labelled F (A1.7) takes only the readings A1.7 allows.

#### A3. Which cells decide whether H2 is robust

Re-weighting at r, as planned: every non-visitor gets weight r ∈ {1, 2, 5, 10, 20} in both arms (r = 1/q). HT numerators are unchanged by the re-weighting; user counts (top-u sets), exposure counts (h^D) and the budget totals are re-weighted. Concretely, with w_i = r for non-visitors and 1 for visitors:

- **Budgets.** R2 budgets with the ê⁻-based cost model (section 8, R4): e_r(x) = [μ̂1·â + r(1 − μ̂1)·ê⁻] / [μ̂1 + r(1 − μ̂1)] from the training models, E_all,r = Σ_i w_i e_r(x_i), and S_π(b) at r is the shortest prefix of π with Σ w_i e_r(x_i) ≥ b·E_all,r. At r = 1 the primary sets (budgeted with ê, section 3) are used, and the r = 1 sets budgeted with e_1 are reported beside them. Every estimator at a given r evaluates the same sets.
- **HT-design.** VPE = 1000 · Σ_S h^Y / Σ_S w_i h^D_i. In R2(a), h^Y and h^D use p̂_nv as fitted. In R2(c) they use the corrected propensity of section 2 at the same r, with μ̂_t the training-fitted outcome models (the μ̂0 and μ̂1 of P1 and P3).
- **AIPW-p̂.** The evaluation nuisances, 3-fold cross-fitted on the evaluation set with folds grouped by feature vector, are m_0 and m_1 (visit given arm), p̂ (the all-rows treatment propensity), â (exposure among treated visitors) and ê⁻ (exposure among treated non-visitors). At r they are re-calibrated to the re-weighted population: m_t,r = m_t / (m_t + r(1 − m_t)); p̂_r = p̂·(m_1 + r(1 − m_1)) / [p̂·(m_1 + r(1 − m_1)) + (1 − p̂)·(m_0 + r(1 − m_0))]; e_r = [m_1·â + r(1 − m_1)·ê⁻] / [m_1 + r(1 − m_1)]. Then Γ^Y_r = m_1,r − m_0,r + T(Y − m_1,r)/p̂_r − (1 − T)(Y − m_0,r)/(1 − p̂_r), Γ^D_r = e_r + T(D − e_r)/p̂_r, and VPE = 1000 · Σ_S w_i Γ^Y_r,i / Σ_S w_i Γ^D_r,i. At r = 1 this is the AIPW-p̂ of section 3, with its exposure model written as m_1·â + (1 − m_1)·ê⁻.
- **DiM.** 1000·(ȳ_T − ȳ_C)/d̄_T within S, with w-weighted means.
- **R2(b)** re-derives the T-learner, reach and per-exposure rankings for that population analytically, without refitting (the μ_t,r and e_r of section 8, from the training models), and evaluates them on sets budgeted with the same e_r.
- **Bootstrap.** Each user's Poisson weight multiplies w_i; the sets stay at their full-sample cut points.

**The rule.** G(10%) is called robust if and only if its 95% paired-bootstrap CI excludes 0, with the same sign, in all ten of these cells, each with the 2,000-replicate headline bootstrap: HT-design R2(a) at r = 1 (the primary estimate), 5 and 20; HT-design R2(c) at r = 1, 5 and 20; AIPW-p̂ at r = 1, 5 and 20; and DiM at r = 1 (the robustness label of section 2). R2(b) is report-only: it compares re-derived T-learner and per-exposure rankings, not the selected ITT* and τc*, so it answers a different question. DiM at r = 5 and 20 is report-only.

**Readings.** If all ten CIs include 0: the null reading, quoting the upper end of the primary cell's CI. If the point estimate of G(10%) under HT-design R2(a) changes sign between r = 1 and r = 20: "depends on the unknown sampling rate", with the crossing point, the r at which that point estimate changes sign, by linear interpolation in log r between adjacent values of {1, 2, 5, 10, 20}. Any other failure is "not robust", naming the cells that fail.

#### A4. The file's arm-pure blocks (exploratory only)

The released file is stored in 13 arm-pure blocks (`results/audit.json` → `row_order.runs`). Nothing documents that blocks are tests. They enter the analysis only through these two exploratory outputs, which are labelled as such, never primary, never used to choose, tune or re-weight any estimator, and reported in full whatever they show:

1. **Arm ratio by block pair.** Under each of the two adjacent pairings in file order (each treated block with the control block after it; each control block with the treated block after it), every pair's treated share, with a binomial z against 0.85.
2. **Block-stratified lifts.** Under each pairing, the within-pair visit ITT and relative lift under DiM and under HT-design (with the audit's p̂_nv), with analytic standard errors, and their row-weighted combination. Rows of the unpaired block are left out and counted.

Row order has no other use.

#### A5. Details fixed before any estimate

1. **Ties.** Policy orders sort by score, highest first, and break ties with a seeded uniform random key drawn once per row of the set being ranked (`tie_break_seed` in `configs/default.yaml`) and shared by all policies. S_π(u) and S_π(b) are prefixes of this order. Identical feature vectors always tie, so this matters.
2. **Audit cross-fitting.** Every out-of-fold model of the audit (p̂_nv and its logistic cross-check, the all-rows p̂, μ̂0, μ̂1 and the prognostic score) uses the C2ST's five folds, assigned by the same seeded hash of the feature-vector key, and stops early on an inner 10% split of each training fold, also grouped by that key (`results/audit.json` → `c2st.settings`). For p̂_nv the early-stopping set is the inner split's non-visitors.
3. **Post-stratification bins.** The "f6 × f7 decile bins" are the bins of `ceu.audit.quantile_bins` on each feature's exact float64 values (deciles, with a point mass holding at least 1% of rows on a decile edge in its own bin), computed once on the population being estimated (the whole file in the audit, the whole evaluation set for policy values) and crossed. Most f7 values sit at its minimum, so f7 has far fewer than ten bins. A stratum with no row in one arm is dropped, and its rows are counted.
4. **P10's floor.** The DR-Wald learner (P10) uses the 1st percentile of ê on validation as its floor, both in max(ê, f) and in θpre (the P9 score with that floor), whatever floor the P9 selection picks.

#### A6. Reading R3

Duplicated feature vectors are almost all non-visitors (`results/audit.json` → `duplicates.by_visit_status`). Dropping them (R3) removes about one in five non-visitors and under 1% of visitors, so R3 is read as a change of population next to R2, not as evidence that duplicated rows are artifacts.

Everything else in sections 0–9 stands.

### Amendment 2, 9 December 2026: the "both" reading of F

Written in the same step as Amendment 1, before any result it governs. As first written, A2.3 gave "both footprint and design-level imbalance" to every CI that lies above 0% but not above 50%. A CI such as 30% to 110% fits that rule, yet it does not rule out a share of 100%, all footprint, so it cannot show that real imbalance remains. A2.3 and A2.5 now read:

3. If the CI lies above 0% and below 100%: "both footprint and design-level imbalance", with F and its CI.
5. Otherwise (the CI includes 50%, and also 0% or 100%): "inconclusive"; F and its CI are reported, and the three lifts carry the result.

A2.1, A2.2 and A2.4 are unchanged, and the five rules still give every CI exactly one reading.
