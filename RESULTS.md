# Results

**Draft.** Every number in this file sits between `<!-- BEGIN GENERATED -->` and `<!-- END GENERATED -->` markers and is written by `scripts/make_report.py` from `results/*.json`; the prose outside the markers carries no result numbers. Every value is a relative comparison on Criteo's released (subsampled) data, not Criteo's real-world incrementality. The plan, with its hypotheses, estimators and decision rules, is [`PREREGISTRATION.md`](PREREGISTRATION.md); choices made where it was silent are in [`docs/decisions.md`](docs/decisions.md).

## Setup

<!-- BEGIN GENERATED: setup -->
<!-- END GENERATED: setup -->

## Deviations from the pre-registration

- **Amendment 1 (9 December 2026)**, appended to `PREREGISTRATION.md` before any result it governs existed: rules the plan left open. A weighted balance check that p̂_nv must pass before the footprint share F is read, F also computed with the logistic and a constant propensity, numeric reading rules for F, the ten cells that decide whether H2 is robust, the file's arm-pure blocks as exploratory only, and fixed tie-breaks, audit folds, post-stratification bins and P10's floor.
- **Amendment 2 (same day, same step)**: the "both footprint and design-level imbalance" reading of F requires a CI below 100% as well as above 0%.
- The text above the amendments is unchanged from the first commit of `PREREGISTRATION.md`. No other rule was changed. Two choices go beyond the plan's minimum: the R2 grid uses the 2,000-replicate headline bootstrap rather than 500 replicates, and the sets of each R2 weight r are planned with the R2 cost model e_r (listed in `docs/decisions.md`, Step 4).

## Result 0: randomization audit

The primary estimator was fixed before this audit and stays primary whatever it found. The pre-registered quote of the footprint share and its reading are reported verbatim; the context beside them changes no rule.

<!-- BEGIN GENERATED: result0 -->
<!-- END GENERATED: result0 -->

<!-- BEGIN GENERATED: estimator_note -->
<!-- END GENERATED: estimator_note -->

## H1: is uplift targeting mostly reach targeting?

R(u) is the share of the best ITT learner's value above random targeting, at a user budget u, that ranking by predicted reach alone reproduces; R_Q is the same share for the Qini. Both are computed for the two pre-registered reach models, ê (trained on all treated users' exposure labels) and ê⁻ (trained on treated non-visitors only), and the headline quotes the smaller. If the 95% CI of a denominator includes 0, the paired difference is reported instead of the ratio.

<!-- BEGIN GENERATED: h1 -->
<!-- END GENERATED: h1 -->

## H2: whom to target when you pay per exposure?

G(b) is the difference in incremental visits per 1,000 paid exposures between ranking by estimated incremental visits per exposure (τc*) and ranking by ITT uplift (ITT*), with the budget b a share of the planned exposures Σ ê over the evaluation set. Amendment 1 (A3) fixes the ten cells that decide whether G(10%) is robust and the reading for each way it can fail.

<!-- BEGIN GENERATED: h2 -->
<!-- END GENERATED: h2 -->

## Every policy on the evaluation set

<!-- BEGIN GENERATED: policy_tables -->
<!-- END GENERATED: policy_tables -->

## R2: the unknown non-visitor sampling rate

Criteo kept every visitor and an unpublished share q of non-visitors. R2 counts every non-visitor r = 1/q times in both arms: incremental-visit numerators are unchanged, while user counts, exposure counts and budget totals grow with r. R2(a) keeps the policies and p̂_nv as fitted, R2(b) re-derives the T-learner, reach and per-exposure rankings at r without refitting (report-only), and R2(c) corrects HT-design's propensity for the Y = 0 factor at r.

<!-- BEGIN GENERATED: r2 -->
<!-- END GENERATED: r2 -->

## S3: replication of Fernández-Loría, Hou & Loría

Their values were computed on a random 30% of users; this evaluation set is grouped by feature vector, and the models here stop early on the validation fold, so close but not identical values are expected.

<!-- BEGIN GENERATED: s3 -->
<!-- END GENERATED: s3 -->

## Not in this draft yet

The remaining robustness checks (R1 beyond the H2 cells, R3 and R5 to R9), the secondary results S1, S2 and S4, and the figures are planned for the next steps; `PLAN.md` tracks them.
