"""RESULTS.md's robustness, S1, S2, S4, figures and reproduction sections, written only from
results/*.json (``ceu.readme_report.load_results``), with the formatting rules of
``ceu.results_report``.
"""

from __future__ import annotations

from ceu.report import fill
from ceu.results_report import _caption, _dci, _shci, _vci

EST_R1 = {
    "ht": "HT-design (primary)",
    "dim": "DiM",
    "aipw": "AIPW-p̂",
    "ht085": "HT, p = 0.85",
    "aipw085": "AIPW, p = 0.85",
    "ps": "post-stratified (f6 x f7)",
}
EST_R7 = {"htc": "HT-design", "dimc": "DiM", "aipwc": "AIPW"}
CONCLUSIONS = {
    "h1_P4b_R10": "H1, ê⁻, R(10%)",
    "h1_P4_R10": "H1, ê, R(10%)",
    "h1_P4b_RQ": "H1, ê⁻, R_Q",
    "h1_P4_RQ": "H1, ê, R_Q",
    "h2_G10": "H2, G(10%)",
}
DIFF = "paired_difference_reach_minus_itt"
WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}


def _ppci(s: dict) -> str:
    """A difference of rates in percentage points with its CI."""
    return f"{100 * s['point']:.2f} [{100 * s['ci95'][0]:.2f}, {100 * s['ci95'][1]:.2f}]"


def _summary_table(summary: dict) -> list[str]:
    rows = summary["rows"]
    lines = [
        "| Check | " + " | ".join(CONCLUSIONS[r["id"]] for r in rows) + " |",
        "|---" * (1 + len(rows)) + "|",
    ]
    for col in summary["columns"]:
        cells = []
        for r in rows:
            h = r["cells"].get(col, {}).get("holds")
            cells.append("n/a" if h is None else ("holds" if h else "**differs**"))
        lines.append(f"| {col} | " + " | ".join(cells) + " |")
    lines.append(
        "| Holds under every check | "
        + " | ".join(
            f"{'yes' if r['holds_everywhere'] else 'no'} ({r['checks_holding']} of "
            f"{r['checks_applicable']})"
            for r in rows
        )
        + " |"
    )
    lines += ["", "Where a check differs from the primary HT-design reading:", ""]
    for r in rows:
        for col, c in r["cells"].items():
            if c.get("holds") is False:
                lines.append(f"- {CONCLUSIONS[r['id']]}, {col}: {c['note']}.")
    return lines


def render_robustness(res: dict, n: int) -> str:
    rob = "robustness/"
    summary = res[rob + "summary.json"]
    out = [
        "Primary readings (HT-design): "
        + "; ".join(f"{CONCLUSIONS[r['id']]}: {r['primary_ht_design']}" for r in summary["rows"])
        + ". A check holds when every 95% CI sign it reports (above 0, includes 0, below 0) "
        "equals the primary one.",
        "",
        *_summary_table(summary),
        "",
    ]

    r1 = res[rob + "r1_estimators.json"]
    out += [
        f"**R1: estimators.** The first {r1['replicates']} replicates of the headline draw, so "
        "the intervals "
        "are paired with the headline's.",
        "",
        "| Estimator | R(10%), ê⁻ | Reach ê⁻ − ITT*, V(10%) | G(10%) per 1,000 paid exposures "
        "| V(100%) per 1,000 users |",
        "|---|---|---|---|---|",
    ]
    for e, name in EST_R1.items():
        h1 = r1["h1"]["P4b"][e]["R10"]
        out.append(
            f"| {name} | {_shci(h1['share'])} | {_dci(h1[DIFF])} | {_dci(r1['h2'][e]['g10'])} "
            f"| {_vci(r1['population_value_per_1000_users'][e])} |"
        )
    reps = r1["replicates"]
    out += [
        "",
        _caption(
            "as named per row",
            "1",
            n,
            "user budget 10% (H1), exposure budget 10% planned with ê (H2)",
        )[:-1]
        + f"; {reps} replicates*",
        "",
    ]
    comp = r1["set_composition"]
    a, c, b = comp["itt_star"], comp["tau_star"], comp["all_users"]
    odds = lambda x: x["visit_rate_odds_factor_1mv1_over_1mv0"]  # noqa: E731
    itt = lambda x, k: f"{x[k]:.2f}"  # noqa: E731
    fac = lambda x: (  # noqa: E731
        f"{x['r2c_r1_factor_mean_treated_visitors']:.2f} and "
        f"{x['r2c_r1_factor_mean_control_visitors']:.2f}"
    )
    h2 = res["headline.json"]["h2"]["cells"]
    out += [
        f"ITT*'s set at b = 10% holds {a['users']:,} users. Its released visit rates are "
        f"{100 * a['visit_rate_treated']:.1f}% (treated) and {100 * a['visit_rate_control']:.1f}% "
        f"(control), against {100 * b['visit_rate_treated']:.1f}% and "
        f"{100 * b['visit_rate_control']:.1f}% over all evaluation users; "
        f"{100 * a['treated_share']:.1f}% of its users, "
        f"{100 * a['treated_share_among_visitors']:.1f}% of its visitors and "
        f"{100 * a['treated_share_among_nonvisitors']:.1f}% of its non-visitors are treated. "
        "Among a set's non-visitors the odds of being treated are the set's odds times "
        f"(1 − v1)/(1 − v0): {odds(a):.2f} on ITT*'s set, {odds(c):.2f} on τc*'s "
        f"({c['users']:,} users) and {odds(b):.2f} over all users. Plain HT-design weights "
        "every user by the non-visitor propensity (on ITT*'s set its clipped mean is "
        f"{a['mean_p_nv_clipped_visitors']:.2f} over visitors), below that set's treated share, "
        f"so there it reads {itt(a, 'ht_itt_per_1000_users')} incremental visits per 1,000 users "
        f"against DiM's {itt(a, 'dim_itt_per_1000_users')}; on τc*'s set "
        f"({itt(c, 'ht_itt_per_1000_users')} against {itt(c, 'dim_itt_per_1000_users')}) and "
        f"over all users ({itt(b, 'ht_itt_per_1000_users')} against "
        f"{itt(b, 'dim_itt_per_1000_users')}) the two are much closer (no paired interval is "
        "computed for these two gaps).",
        "",
        "The set-level factor does not explain R2(c), which moves τc*'s value per paid exposure "
        f"from {h2['ht_r1']['vpe_tau_star']['point']:.2f} to "
        f"{h2['htc_r1']['vpe_tau_star']['point']:.2f} (the H2 section above) although the "
        f"factor is {odds(c):.2f} on that set. R2(c) at r = 1 multiplies each user's propensity "
        "odds by (1 − μ̂0)/(1 − μ̂1), and HT-design's sums run over visitors only, so what moves "
        "it is that factor averaged over a set's visitors (a post-hoc, report-only diagnostic). "
        f"Over treated and control visitors it is {fac(a)} on ITT*'s set, {fac(c)} on τc*'s set "
        f"and {fac(b)} over all users (over non-visitors: "
        f"{a['r2c_r1_factor_mean_nonvisitors']:.2f}, {c['r2c_r1_factor_mean_nonvisitors']:.2f} "
        f"and {b['r2c_r1_factor_mean_nonvisitors']:.2f}). It exceeds 1 over visitors on every "
        "set, since visitors sit where μ̂1 exceeds μ̂0 most, and because the ITT is a small "
        "difference of two weighted visit totals, a factor this size moves it far: R2(c) reads "
        f"{itt(a, 'ht_r2c_r1_itt_per_1000_users')} incremental visits per 1,000 users on ITT*'s "
        f"set (near DiM), {itt(c, 'ht_r2c_r1_itt_per_1000_users')} on τc*'s set and "
        f"{itt(b, 'ht_r2c_r1_itt_per_1000_users')} over all users. Its drop on τc*'s set is "
        "therefore not specific to that set. Source: `results/robustness/r1_estimators.json` → "
        "`set_composition`.",
        "",
    ]

    r3 = res[rob + "r3_duplicates.json"]
    pop = r3["dedup"]["facts"]["population"]
    cw = r3["ci_width_ratio_cluster_over_row"]["ht"]
    out += [
        "**R3: duplicated feature vectors.** Dropping every user whose exact feature vector "
        f"occurs more than once in the file keeps {pop['users_kept']:,} evaluation users "
        f"({100 * pop['share_of_users_kept']:.1f}%): {100 * pop['share_of_visitors_kept']:.1f}% "
        f"of visitors, {100 * pop['share_of_nonvisitors_kept']:.1f}% of non-visitors and "
        f"{100 * pop['share_of_exposed_kept']:.1f}% of exposed users. It is a change of "
        "population much like a non-visitor weight below 1, so it is read beside R2, not as "
        "proof that duplicated rows are artifacts (`PREREGISTRATION.md`, A6). The cluster "
        "bootstrap (one weight per feature-vector group) gives HT-design intervals "
        f"{min(cw.values()):.2f} to {max(cw.values()):.2f} times as wide as the row-level ones.",
        "",
        "| Estimator, duplicates dropped | R(10%), ê⁻ | Reach ê⁻ − ITT*, V(10%) | G(10%) |",
        "|---|---|---|---|",
    ]
    for e in ("ht", "dim", "aipw"):
        h1 = r3["dedup"]["h1"]["P4b"][e]["R10"]
        out.append(
            f"| {EST_R1[e]} | {_shci(h1['share'])} | {_dci(h1[DIFF])} "
            f"| {_dci(r3['dedup']['h2'][e]['g10'])} |"
        )
    out += [
        "",
        f"*Estimator: as named per row; R2(c) not applied; r = 1; N = {pop['users_kept']:,} "
        "evaluation users left after dropping duplicates; policies selected on the validation "
        f"fold; budgets and cut points recomputed on the users left; {r3['replicates']} "
        "replicates*",
        "",
    ]

    r5 = res[rob + "r5_tau_learners.json"]
    out += [
        f"**R5: per-exposure learners** (the headline draw, {r5['replicates']:,} replicates).",
        "",
        "| Per-exposure learner | VPE(10%), HT-design | G(10%), HT-design | G(10%), DiM "
        "| G(10%), AIPW-p̂ |",
        "|---|---|---|---|---|",
    ]
    for d in r5["by_learner"].values():
        g = d["g10_minus_itt_star"]
        out.append(
            f"| {d['name']} | {_vci(d['vpe_10']['ht'])} | {_dci(g['ht'])} | {_dci(g['dim'])} "
            f"| {_dci(g['aipw'])} |"
        )
    out += ["", _caption("as named per column", "1", n, "sets planned with ê"), ""]
    diag = res.get("validation.json", {}).get("diagnostics", {})
    floors = diag.get("p9_floors", {})
    if floors and diag.get("p9_floors_select_identical_sets_at_every_exposure_budget"):
        largest = max(floors.values(), key=lambda f: f["floor"])
        last = max(f["last_position_of_users_below_the_largest_floor"] for f in floors.values())
        budgets = largest["budgeted_users_by_exposure_budget"]
        smallest = min(budgets, key=float)
        all_pos = largest["itt_star_positive_among_them"] == largest["users_below_floor"]
        out += [
            f"The {WORDS.get(len(floors), len(floors))} floors of the ratio give identical rows "
            "because they select "
            "identical sets at every exposure budget. On the validation fold, where the floors "
            "were chosen, "
            + (
                f"all {largest['users_below_floor']:,} users whose ê is below the largest floor "
                "have a positive ITT* score, so "
                if all_pos
                else ""
            )
            + f"each ordering places them within its first {last:,} users and the orderings "
            "are the same after that position, while the smallest budgeted set "
            f"({100 * float(smallest):g}% of planned exposures) already holds "
            f"{budgets[smallest]:,} users. The floor check is therefore uninformative here, and "
            "DR-Wald is the only other per-exposure learner that tests H2. Source: "
            "`results/validation.json` → `diagnostics` → `p9_floors`.",
            "",
        ]

    seeds = [res[rob + f"r6_split_seed{i}.json"] for i in (1, 2)]
    out += [
        "**R6: two more split seeds**, refitting p̂_nv, ê, ê⁻, the cross-fitted training "
        "nuisances, the DR-learner and the ratio's floor with the main run's settings (AIPW-p̂ "
        "is left out: it needs the evaluation nuisances).",
        "",
        "| Split | Evaluation users | Shared with the main evaluation set | R(10%), ê⁻, HT-design "
        "| G(10%), HT-design | G(10%), DiM |",
        "|---|---|---|---|---|---|",
    ]
    for s in seeds:
        est = s["estimates"]
        out.append(
            f"| salt {s['split']['salt']} | {s['n_users']:,} "
            f"| {100 * s['split']['overlap_with_main_evaluation_set']:.1f}% "
            f"| {_shci(est['ht']['h1']['P4b']['R10']['share'])} | {_dci(est['ht']['h2']['g10'])} "
            f"| {_dci(est['dim']['h2']['g10'])} |"
        )
    out += [
        "",
        f"*Estimator: as named per column; R2(c) not applied; r = 1; each seed's own evaluation "
        f"set; the main run's choices of ITT* and τc*; {seeds[0]['replicates']} replicates*",
        "",
    ]

    r7 = res[rob + "r7_conversions.json"]
    out += [
        "**R7: conversions as the outcome.** Incremental conversions instead of visits; "
        "conversions are rarer, so intervals are wide.",
        "",
        "| Estimator | R(10%), ê⁻ | R(10%), ê | G(10%) per 1,000 paid exposures |",
        "|---|---|---|---|",
    ]
    for e, name in EST_R7.items():
        out.append(
            f"| {name} | {_shci(r7['h1']['P4b'][e]['R10']['share'])} "
            f"| {_shci(r7['h1']['P4'][e]['R10']['share'])} | {_dci(r7['h2'][e]['g10'])} |"
        )
    out += ["", _caption("as named per row", "1", n)[:-1] + f"; {r7['replicates']} replicates*", ""]

    info = summary["info"]
    out += [
        "**R8: mixed cost (λ per user plus planned exposures)**, report-only: the best ranking at "
        "b = 10% by HT-design point estimate is "
        + "; ".join(f"{k} at λ = {lam}" for lam, k in info["R8"].items())
        + " (`results/robustness/r8_lambda_sweep.json`; the P11 rows of the H2 section above).",
        "",
    ]
    c = info["R9_correct_sign_counts"]
    names = {
        "ht": "HT-design",
        "htc": "HT-design R2(c)",
        "dim": "DiM",
        "adjusted": "AIPW (true nuisances)",
    }
    out += [
        "**R9: the release simulation applied to policy comparisons.** Exact expectations, no "
        "fitting noise; how many of the simulated cells each estimator gets the sign of a known "
        "difference right:",
        "",
        "| Estimator | ITT ranking − reach ranking, u = 10% | G(10%), non-visitors weighted 1 "
        "| G(10%), non-visitors weighted by the true 1/q | Cells |",
        "|---|---|---|---|---|",
    ]
    for e, name in names.items():
        out.append(
            f"| {name} | {c[e]['h1']} | {c[e]['h2_r1']} | {c[e]['h2_true_r']} | {c[e]['cells']} |"
        )
    out += ["", f"{info['R9_note'][0].upper()}{info['R9_note'][1:]}", ""]
    out.append(
        "Source: `results/robustness/` (`summary.json`, `r1_estimators.json`, "
        "`r3_duplicates.json`, `r5_tau_learners.json`, `r6_split_seed1.json`, "
        "`r6_split_seed2.json`, `r7_conversions.json`, `r8_lambda_sweep.json`, "
        "`r9_policy_simulation.json`)."
    )
    return "\n".join(out)


S1_ROWS = [
    ("rate_treated", "Rate, treated", "pct"),
    ("rate_control", "Rate, control", "pct"),
    ("itt", "ITT (percentage points)", "pp"),
    ("rel_lift", "Relative lift", "pct1"),
    ("exposure_rate_treated", "Exposure rate among treated", "pct"),
    ("wald", "Wald effect on the exposed (pp)", "pp"),
    ("naive_exposed_vs_unexposed", "Naive gap, exposed − unexposed treated (pp)", "pp"),
    ("exposed_vs_control", "Exposed treated − all controls (pp)", "pp"),
    ("naive_over_wald", "Naive gap / Wald", "ratio"),
    ("complier_untreated_rate", "Compliers' rate without the ad", "pct"),
]


def _s1_cell(d: dict, key: str, kind: str) -> str:
    p, ci = d["point"][key], d["bootstrap_ci95"][key]
    if kind == "ratio":
        return f"{p:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"
    if kind == "pp":
        return f"{100 * p:.2f} [{100 * ci[0]:.2f}, {100 * ci[1]:.2f}]"
    if kind == "pct1":
        return f"{100 * p:.1f}% [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"
    return f"{100 * p:.2f}% [{100 * ci[0]:.2f}, {100 * ci[1]:.2f}]"


def render_s1(audit: dict) -> str:
    s1 = audit["s1"]
    lines = ["| Released-file value | Visits | Conversions |", "|---|---|---|"]
    for key, name, kind in S1_ROWS:
        if key in s1["visit"]["point"] and key in s1["conversion"]["point"]:
            lines.append(
                f"| {name} | {_s1_cell(s1['visit'], key, kind)} "
                f"| {_s1_cell(s1['conversion'], key, kind)} |"
            )
    lines += [
        "",
        f"*Whole released file; Poisson bootstrap over users with {s1['bootstrap']['reps']:,} "
        "replicates; released-file values, not real-world rates*",
        "",
        "The naive comparison of exposed and unexposed treated users overstates the Wald effect "
        "because exposure is selected toward active users. Absolute values depend on the "
        "withheld sampling rate (DATA.md, sampling-rate box); the naive-to-Wald ratio barely "
        "does. These values are a correctness check against published analyses of the file "
        "(`docs/prior_work.md`), not a finding.",
        "",
        "Source: `results/audit.json` → `s1`.",
    ]
    return "\n".join(lines)


S2_NAMES = {
    "ht_lgb": "HT-design (primary)",
    "ht_085": "HT with p = 0.85",
    "cupac": "CUPAC",
    "lin": "Lin",
    "aipw_phat": "AIPW-p̂",
    "aipw_085": "AIPW, p = 0.85",
    "poststrat": "post-stratified (f6 x f7)",
}


def render_s2(audit: dict) -> str:
    eff = audit["effects"]
    ratio = eff["s2_ci_width_ratio_vs_dim"]
    lines = [
        "| Estimator | Relative visit lift | 95% CI width of the ITT relative to DiM's |",
        "|---|---|---|",
    ]
    for k, name in S2_NAMES.items():
        e = eff["estimates"][k]
        lines.append(
            f"| {name} | {100 * e['rel']:+.1f}% [{100 * e['rel_ci95'][0]:+.1f}, "
            f"{100 * e['rel_ci95'][1]:+.1f}] | {ratio[k]:.2f} |"
        )
    lines += [
        "",
        "*Whole released file; paired bucket bootstrap (Result 0); r = 1 for HT-design*",
        "",
        "Adjustment narrows the interval, but on this file it also moves the point estimate "
        "(Result 0), so the narrower interval is around a different quantity, not a free "
        "precision gain. Source: `results/audit.json` → `effects.s2_ci_width_ratio_vs_dim`.",
    ]
    return "\n".join(lines)


def render_s4(res: dict) -> str:
    s4 = res["robustness/s4_calibration.json"]
    d = s4["tau_star"]
    lines = [
        "| Decile of τ̂c (1 = highest) | Users | Mean prediction | HT-design, within decile |",
        "|---|---|---|---|",
    ]
    for i, (u, p, h) in enumerate(
        zip(
            d["users_per_decile"], d["mean_prediction_x1000"], d["within_decile"]["ht"], strict=True
        )
    ):
        lines.append(f"| {i + 1} | {u:,} | {p:.2f} | {_vci(h)} |")
    ht = d["within_decile"]["ht"]
    pred = d["mean_prediction_x1000"]
    above = sum(p > h["ci95"][1] for p, h in zip(pred, ht, strict=True))
    below = sum(p < h["ci95"][0] for p, h in zip(pred, ht, strict=True))
    lines += [
        "",
        "*Unit: incremental visits per 1,000 paid exposures; prediction = the decile's mean of "
        "1000 ITT̂\\*/max(ê, f) (τc\\*, the selected per-exposure ratio); observed = 1000 "
        f"Σh^Y/Σh^D within the decile (HT-design); r = 1; {s4['replicates']} replicates. DiM and "
        "AIPW-p̂ versions are in the source file*",
        "",
        f"The mean prediction lies above the decile's 95% interval in {above} deciles, inside it "
        f"in {len(pred) - above - below} and below it in {below}.",
        "",
        "Source: `results/robustness/s4_calibration.json` (drawn in `figures/per_exposure.png`).",
    ]
    return "\n".join(lines)


FIGURES = [
    (
        "overview",
        "Figure 1: (a) the design and release schematic with the reach × per-exposure split; "
        "(b) Result 0, the visit lift under each estimator beside each estimator's simulated "
        "bias; (c) incremental visits per user against the user budget for the reach and uplift "
        "rankings; (d) incremental visits against paid exposures for the uplift and per-exposure "
        "rankings.",
    ),
    (
        "audit",
        "Result 0 in detail: per-feature balance on all rows, non-visitors and visitors; the "
        "footprint test; the lift under every estimator; each estimator's bias in both "
        "simulation designs.",
    ),
    (
        "reach_share",
        "R(u) by user budget for both reach models, and the joint distribution of the uplift "
        "score and predicted reach.",
    ),
    (
        "per_exposure",
        "G(b) by exposure budget for each non-visitor weight r, and the calibration of τ̂c by "
        "decile (S4).",
    ),
]


def render_figures() -> str:
    lines = [
        f"- [`figures/{n}.png`](figures/{n}.png) (vector: `figures/{n}.pdf`): {w}"
        for n, w in FIGURES
    ]
    lines.append(
        "- `figures/thumbnail.png`: a small version of the headline results for link previews."
    )
    lines.append("")
    lines.append(
        "Every figure is drawn by `scripts/08_figures.py` from `results/*.json`, except the "
        "hexbin panel of `figures/reach_share.png`, which reads the per-user scores in "
        "`data/scores/eval_scores.parquet` (written by `make score`, never committed)."
    )
    return "\n".join(lines)


# What each status of a compared results file means (scripts/compare_fresh_run.py).
REPRO_STATUS_WORDS = {
    "identical": "identical",
    "runtime fields only": "differing only in runtime fields",
    "runtime fields and file hashes only": "differing only in runtime fields and in the "
    "SHA-256 they record of a file whose own differences are runtime fields only",
    "differs": "differing in some other value",
    "missing in clone": "missing in the clone",
    "missing in repository": "missing in this repository",
}
REPRO_OK = {"identical", "runtime fields only", "runtime fields and file hashes only"}


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _reproduction_record(rep: dict) -> list[str]:
    rt = rep["runtime"]
    hw = rt["hardware"]
    commit = (rep["clone_head"] or "")[:7]
    out = [
        f"A fresh clone (commit `{commit}`) ran every target of "
        f"`make all` in order from an empty `data/` directory "
        + ("and finished" if rt["completed"] else "and did not finish")
        + f": {rt['total_seconds']:,.1f} s, or {rt['total_seconds'] / 60:,.0f} min "
        f"({rt['total_seconds'] / 3600:.1f} hours), on an {hw['cpu']} ({hw['logical_cpus']} "
        f"cores: {hw['performance_cores']} performance, {hw['efficiency_cores']} efficiency; "
        f"{hw['memory_gb']:.0f} GB; {hw['os']}), capped at {hw['thread_cap']} threads. Another "
        "long job shared the laptop during the run, so the times include contention; the "
        "table gives the one-minute load average when each target started and ended.",
        "",
        "| Target | Seconds | Minutes | Load average, start → end | Size of `data/` after it (GB) |",
        "|---|---|---|---|---|",
    ]
    for r in rt["per_target"]:
        load = (
            f"{r['load_average_start'][0]:.1f} → {r['load_average_end'][0]:.1f}"
            if "load_average_start" in r and "load_average_end" in r
            else ""
        )
        out.append(
            f"| `{r['target']}` | {r['seconds']:,.1f} | {r['seconds'] / 60:,.1f} | {load} | "
            f"{r['data_gb_after']:.1f} |"
        )
    js = rep["json_summary"]
    parts = [f"{js[k]} {REPRO_STATUS_WORDS.get(k, k)}" for k in REPRO_STATUS_WORDS if k in js] + [
        f"{v} {k}" for k, v in js.items() if k != "files_compared" and k not in REPRO_STATUS_WORDS
    ]
    clean = set(js) - {"files_compared"} <= REPRO_OK
    hashed = rep.get("hashed_files", [])
    out += [
        "",
        f"Its {js['files_compared']} results files (the JSON files `make all` writes under "
        "`results/` and `docs/data/`), compared value by value with this "
        f"repository's as committed at `{commit}`: " + ", ".join(parts) + ". Runtime fields are "
        "times, durations, commit hashes and run logs"
        + (
            "; the recorded hashes that differ are those of "
            + ", ".join(f"`{h}`" for h in hashed)
            + ", and each was checked against that file in both trees"
            if hashed
            else ""
        )
        + ". "
        + (
            "No value differs outside them."
            if clean
            else "Every other difference is listed in `results/reproduction.json` → "
            "`json_files` and explained in `docs/decisions.md` (the fresh-clone comparison)."
        ),
        "",
    ]
    reports = []
    for k, v in rep["text_files"].items():
        if v["identical"]:
            reports.append(f"{k} identical")
            continue
        lines = v["lines_differing"]
        nums = (
            "the same numbers apart from recorded times and hashes"
            if v.get("lines_with_other_numbers_differing", 1) == 0
            else "other numbers differing too"
        )
        where = ", ".join(str(d["line"]) for d in lines[:5]) + (", ..." if len(lines) > 5 else "")
        reports.append(
            f"{k} differs in {_plural(len(lines), 'line')} "
            f"({'line' if len(lines) == 1 else 'lines'} {where}; {nums})"
        )
    out.append(
        "Its regenerated reports against the versions committed at the clone's commit: "
        + "; ".join(reports)
        + "."
    )
    later = rep.get("changed_after_clone", {}).get("files")
    if later is not None:
        values = [n for n, s in later.items() if s != "runtime fields only"]
        timing = [n for n, s in later.items() if s == "runtime fields only"]
        out += [
            "",
            f"Committed here after `{commit}`: "
            + (
                f"{_plural(len(values), 'results file')} changed in value ("
                + ", ".join(f"`{n}`" for n in values)
                + ")"
                if values
                else "no results file changed in value"
            )
            + (f" and {len(timing)} in runtime fields only" if timing else "")
            + ". These were re-run from committed code in this repository, not on the clone "
            "(commits in `docs/decisions.md`).",
        ]
    return out


def render_reproduction(res: dict) -> str:
    out = []
    rep = res.get("reproduction.json")
    if rep is None:
        out.append(
            "The timing run of `make all` on a fresh clone has not been recorded yet "
            "(`results/reproduction.json`)."
        )
    else:
        out += _reproduction_record(rep)
    cov = res.get("test_coverage.json")
    if cov is not None and {"all", "fast"} <= set(cov.get("runs", {})):
        full, fast = cov["runs"]["all"], cov["runs"]["fast"]
        by = full["test_outcomes_by_marker"]
        out += [
            "",
            f"Tests: {full['test_outcomes'].get('passed', 0)} passed under the full suite "
            f"({by['not slow'].get('passed', 0)} in the CI suite on synthetic data, "
            f"{by['slow'].get('passed', 0)} on the downloaded file), "
            f"{full['test_outcomes'].get('failed', 0)} failed. Line coverage of `src/ceu`: "
            f"{full['totals']['src/ceu']['percent']:.1f}% (full suite), "
            f"{fast['totals']['src/ceu']['percent']:.1f}% (CI suite). Source: "
            "`results/test_coverage.json`.",
        ]
    if rep is not None:
        out += ["", "Source: `results/reproduction.json`."]
    return "\n".join(out)


def build_results_extra(text: str, res: dict) -> str:
    n = res["headline.json"]["set"]["rows"]
    text = fill(text, "robustness", render_robustness(res, n))
    text = fill(text, "s1", render_s1(res["audit.json"]))
    text = fill(text, "s2", render_s2(res["audit.json"]))
    text = fill(text, "s4", render_s4(res))
    text = fill(text, "figures", render_figures())
    return fill(text, "reproduction", render_reproduction(res))
