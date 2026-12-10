"""Generated sections of the Markdown reports, written only from results/*.json.

A generated section sits between ``<!-- BEGIN GENERATED: name -->`` and
``<!-- END GENERATED: name -->``. Everything outside the markers is prose without
result or dataset numbers, so no such number in a report is typed by hand. DATA.md,
RESULTS.md (``ceu.results_report``) and README.md (``ceu.readme_report``) are generated
this way.
"""

from __future__ import annotations

import re

from ceu.contract import EXPECTED_DERIVED


def _begin(name: str) -> str:
    return f"<!-- BEGIN GENERATED: {name} -->"


def _end(name: str) -> str:
    return f"<!-- END GENERATED: {name} -->"


def fill(text: str, name: str, body: str) -> str:
    """Replace the body of one generated section; the markers must exist exactly once."""
    pattern = re.compile(re.escape(_begin(name)) + r"\n.*?" + re.escape(_end(name)), re.DOTALL)
    if len(pattern.findall(text)) != 1:
        raise ValueError(f"generated section {name!r} must appear exactly once")
    return pattern.sub(lambda _: f"{_begin(name)}\n{body.rstrip()}\n{_end(name)}", text)


def _int(v: int) -> str:
    return f"{v:,}"


def _dec(key: str, v: float, unit: str = "") -> str:
    """A derived contract value at the precision the contract test asserts."""
    return f"{v:.{EXPECTED_DERIVED[key][1]}f}{unit}"


def render_contract(contract: dict) -> str:
    k, d = contract["counts"], contract["derived_released_file"]
    rows = [
        ("Rows", _int(k["rows"])),
        ("Treated / control", f"{_int(k['treated'])} / {_int(k['control'])}"),
        ("Treated share", _dec("treated_share", d["treated_share"])),
        (
            "Exposed users (all treated) / exposed controls",
            f"{_int(k['exposed'])} / {_int(k['exposed_control'])}",
        ),
        (
            "Visitors: all (treated / control)",
            f"{_int(k['visits'])} ({_int(k['visits_treated'])} / {_int(k['visits_control'])})",
        ),
        (
            "Converters: all (treated / control)",
            f"{_int(k['conversions'])} ({_int(k['conversions_treated'])} / "
            f"{_int(k['conversions_control'])})",
        ),
        ("Exposed visitors", _int(k["exposed_and_visit"])),
        ("Exposed converters", _int(k["exposed_and_conversion"])),
        ("Converters without a visit", _int(k["conversion_without_visit"])),
    ]
    derived = [
        (
            "Visit rate, treated / control",
            f"{_dec('visit_rate_treated_pct', d['visit_rate_treated_pct'], '%')} / "
            f"{_dec('visit_rate_control_pct', d['visit_rate_control_pct'], '%')}",
        ),
        (
            "Visit ITT (relative lift)",
            f"{_dec('itt_visit_pp', d['itt_visit_pp'], ' pp')} "
            f"({_dec('rel_lift_visit_pct', d['rel_lift_visit_pct'], '%')})",
        ),
        (
            "Exposure rate among treated",
            _dec("exposure_rate_treated_pct", d["exposure_rate_treated_pct"], "%"),
        ),
        ("Wald effect on the exposed, visits", _dec("wald_visit_pp", d["wald_visit_pp"], " pp")),
        (
            "Visit rate, exposed / unexposed treated",
            f"{_dec('visit_rate_exposed_treated_pct', d['visit_rate_exposed_treated_pct'], '%')}"
            f" / "
            f"{_dec('visit_rate_unexposed_treated_pct', d['visit_rate_unexposed_treated_pct'], '%')}",
        ),
        (
            "Naive exposed-vs-unexposed gap (naive / Wald)",
            f"{_dec('naive_gap_visit_pp', d['naive_gap_visit_pp'], ' pp')} "
            f"({_dec('naive_over_wald_visit', d['naive_over_wald_visit'])})",
        ),
        (
            "Implied untreated visit rate of compliers",
            _dec("complier_untreated_visit_rate_pct", d["complier_untreated_visit_rate_pct"], "%"),
        ),
        (
            "Conversion ITT / Wald effect on the exposed",
            f"{_dec('itt_conversion_pp', d['itt_conversion_pp'], ' pp')} / "
            f"{_dec('wald_conversion_pp', d['wald_conversion_pp'], ' pp')}",
        ),
    ]
    lines = ["| Count | Value |", "|---|---|"]
    lines += [f"| {a} | {b} |" for a, b in rows]
    lines += ["", "| Derived value (released file) | Value |", "|---|---|"]
    lines += [f"| {a} | {b} |" for a, b in derived]
    lines += [
        "",
        f"Source: `results/contract.json`. Contract violations found by the data step: "
        f"{len(contract['contract_violations'])}.",
    ]
    return "\n".join(lines)


def render_sampling_box(audit: dict) -> str:
    box = audit["s1"]["sampling_rate_box"]
    lines = [
        "| q (share of non-visitors kept) | Treated exposure rate | Visit ITT | Relative lift "
        "| Wald | Naive / Wald |",
        "|---|---|---|---|---|---|",
    ]
    for r in box["rows"]:
        q = r["q_share_of_nonvisitors_kept"]
        lines.append(
            f"| {q:g}{' (file as released)' if q == 1 else ''} "
            f"| {100 * r['exposure_rate_treated']:.2f}% "
            f"| {100 * r['itt']:.3f} pp "
            f"| {100 * r['rel_lift']:.1f}% "
            f"| {100 * r['wald']:.2f} pp "
            f"| {r['naive_over_wald']:.2f} |"
        )
    lines += ["", f"Source: `results/audit.json` → `s1.sampling_rate_box`. {box['label']}"]
    return "\n".join(lines)


def render_file_facts(contract: dict, audit: dict) -> str:
    f, ro, dup = contract["file_facts"], audit["row_order"], audit["duplicates"]
    head = ro["first_6772_rows"]
    lines = [
        f"- Rows: {_int(f['rows'])}; null or NaN values: {f['null_values'] + f['nan_values']}.",
        f"- Arm-pure blocks in file order: {ro['arm_runs']} "
        f"({ro['treatment_switches']} switches of `treatment`); the first "
        f"{_int(f['first_control_row_index'])} rows are all treated.",
        f"- First 6,772 rows: {'all' if head['all_treated'] else 'not all'} treated; "
        f"{_int(head['distinct_float64_vectors'])} distinct float64 feature vectors, "
        f"{_int(head['distinct_float32_vectors'])} after a float32 cast.",
        f"- Distinct float64 feature vectors: {_int(f['distinct_fv64'])}; rows whose vector "
        f"occurs more than once: {_int(f['rows_in_duplicated_fv64'])} "
        f"({100 * dup['share_rows_in_duplicated_groups']:.1f}%).",
        "",
        "Source: `results/contract.json` → `file_facts`, `results/audit.json` → `row_order`, "
        "`duplicates`.",
    ]
    return "\n".join(lines)


def render_duplicates(audit: dict, r3: dict | None) -> str:
    """Who sits in duplicated feature vectors, what keep-first deduplication does, and R3."""
    d = audit["duplicates"]
    vis, nv = d["by_visit_status"]["visitors"], d["by_visit_status"]["nonvisitors"]
    arm, nva = d["arm_share"]["flagged_share_by_arm"], nv["flagged_share_by_arm"]
    k64, k32 = d["keep_first_on_all_columns_float64"], d["keep_first_on_all_columns_float32"]
    lines = [
        f"- Rows in a duplicated feature vector: {100 * vis['share_in_duplicated_vectors']:.2f}% "
        f"of visitors ({_int(vis['rows_in_duplicated_vectors'])} of {_int(vis['rows'])}) and "
        f"{100 * nv['share_in_duplicated_vectors']:.2f}% of non-visitors "
        f"({_int(nv['rows_in_duplicated_vectors'])} of {_int(nv['rows'])}): duplicated vectors "
        "are almost all non-visitor rows.",
        f"- Share of rows in duplicated vectors, treated against control: "
        f"{100 * arm['share_treated']:.2f}% against {100 * arm['share_control']:.2f}% on all rows "
        f"(z {arm['z']:+.1f}); among non-visitors {100 * nva['share_treated']:.2f}% against "
        f"{100 * nva['share_control']:.2f}% (z {nva['z']:+.1f}).",
        "- Keep-first deduplication on all columns, as one public repository does "
        f"(`docs/prior_work.md`), is asymmetric between arms: on the exact values it drops {100 * k64['share_of_rows_dropped']:.1f}% of "
        f"rows, {100 * k64['dropped_treated_nonvisitor_share']:.1f}% of them treated non-visitors, "
        f"moves the treated share from {100 * d['arm_share']['treated_share_all_rows']:.1f}% to "
        f"{100 * k64['after']['treated_share']:.1f}% and the difference-in-means visit lift from "
        f"{100 * audit['s1']['visit']['point']['rel_lift']:+.1f}% to "
        f"{k64['after']['rel_lift_visit_pct']:+.1f}%. A float32 cast adds "
        f"{_int(k32['extra_copies_over_float64'])} more extra copies "
        f"({100 * k32['inflation_over_float64']:.0f}% more).",
        "- This repository never deduplicates keep-first. The split is grouped by `fv_key`, so no "
        "feature vector straddles training and evaluation (`results/splits.json`).",
    ]
    if r3 is not None:
        pop = r3["dedup"]["facts"]["population"]
        lines.append(
            "- Robustness check R3 has two parts: dropping every row of a duplicated vector, in "
            "both arms, and a bootstrap clustered by vector. On the evaluation set the first keeps "
            f"{100 * pop['share_of_users_kept']:.1f}% of users, "
            f"{100 * pop['share_of_visitors_kept']:.1f}% of visitors and "
            f"{100 * pop['share_of_nonvisitors_kept']:.1f}% of non-visitors, so it changes the "
            "population much as a non-visitor weight does and is read beside R2, not as proof "
            "that duplicated rows are artifacts (`RESULTS.md`, Robustness, R3)."
        )
    lines += [
        "",
        "Source: `results/audit.json` → `duplicates`, `s1`"
        + ("; `results/robustness/r3_duplicates.json`." if r3 is not None else "."),
    ]
    return "\n".join(lines)


def build_data_card(
    text: str, contract: dict, audit: dict, sim: dict | None = None, r3: dict | None = None
) -> str:
    text = fill(text, "file_facts", render_file_facts(contract, audit))
    text = fill(text, "duplicates", render_duplicates(audit, r3))
    text = fill(text, "contract", render_contract(contract))
    text = fill(text, "sampling_rate_box", render_sampling_box(audit))
    if sim is not None and "effects" in audit and "design_check" in audit:
        text = fill(text, "result0", render_result0(audit, sim))
    return text


def _pct(v: float, d: int = 1) -> str:
    return f"{100 * v:+.{d}f}%"


def _ci(ci: list[float], d: int = 1) -> str:
    return f"[{100 * ci[0]:+.{d}f}, {100 * ci[1]:+.{d}f}]"


def _share(v: float) -> str:
    """A footprint share in percent with one decimal (it can be negative or above 100%)."""
    return f"{100 * v:.1f}%"


def _share_ci(ci: list[float]) -> str:
    return f"[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


MODEL_WORDS = {"lgb": "LightGBM", "logit": "logistic"}
PROPENSITY_NAMES = {
    "lgb": "LightGBM propensity",
    "logit": "logistic propensity",
    "sens": "less regularized LightGBM propensity",
    "const": "constant propensity",
}


def _version_words(version: str) -> str:
    """'ht_logit_r1' -> 'logistic propensity, r = 1'; 'ht_lgb' -> 'LightGBM propensity, plain'."""
    parts = version.split("_")
    r = next((p[1:] for p in parts[2:] if p.startswith("r")), None)
    return f"{PROPENSITY_NAMES[parts[1]]}, " + (f"r = {r}" if r else "plain")


def _passed_words(passed: list[str]) -> str:
    """Which of the two pre-registered propensity models passed the balance check."""
    if len(passed) == 2:
        return f"both the {MODEL_WORDS[passed[0]]} and the {MODEL_WORDS[passed[1]]} model passed"
    if passed:
        return f"only the {MODEL_WORDS[passed[0]]} model passed"
    return "neither passed, so the quote is a labelled bound"


def _pts(v: float) -> str:
    return f"{v:+.1f}"


def _span(vals: list[float], signed: bool = True) -> str:
    """'a to b' over a list of point values (signed), or magnitudes when all share a sign."""
    lo, hi = min(vals), max(vals)
    if signed:
        return _pts(lo) if f"{lo:.1f}" == f"{hi:.1f}" else f"{_pts(lo)} to {_pts(hi)}"
    a, b = sorted((abs(lo), abs(hi)))
    return f"{a:.1f}" if f"{a:.1f}" == f"{b:.1f}" else f"{a:.1f} to {b:.1f}"


def _pts_ci(d: dict) -> str:
    """A paired difference of relative lifts in points, with its CI."""
    return f"{100 * d['point']:+.2f} [{100 * d['ci95'][0]:+.2f}, {100 * d['ci95'][1]:+.2f}]"


def _reps_words(cells: list[dict]) -> str:
    reps = sorted({c["reps"] for c in cells})
    n = str(reps[0]) if len(reps) == 1 else f"{reps[0]} to {reps[-1]}"
    return f"{n} simulated releases per cell"


Q_GROUPS = [("le10", lambda q: q <= 0.1), ("q30", lambda q: q == 0.3), ("q100", lambda q: q == 1)]


def sim_bias(cells: list[dict], key: str, keep) -> list[float]:
    """Fitted-nuisance mean bias (points) of one estimator over the cells kept."""
    return [c["fitted"]["bias_vs_truth"][key]["bias_pts"] for c in cells if keep(c["q"])]


def sim_exact(cells: list[dict], key: str, keep) -> list[float]:
    """Exact expected bias (points) over the cells kept (``exact_expected_bias_pts``)."""
    return [c["exact_expected_bias_pts"][key] for c in cells if keep(c["q"])]


def sim_per_release(cells: list[dict], key: str, keep) -> list[float]:
    return [f for c in cells if keep(c["q"]) for f in c["fitted"]["F"][key]["per_rep"]]


def sim_gap_per_release(cells: list[dict], keep) -> list[float]:
    """DiM minus AIPW-p̂ (points of relative lift, fitted nuisances), one value per release."""
    return [
        g for c in cells if keep(c["q"]) for g in c["fitted"]["dim_minus_aipw_phat_pts"]["per_rep"]
    ]


def sim_slopes_per_release(cells: list[dict], nuisances: str) -> list[float]:
    """Footprint-test slopes, one per release, with 'fitted' or 'oracle' nuisances."""
    return [s for c in cells for s in c[nuisances]["footprint_slope_per_rep"]]


def section9_check(audit: dict, sim: dict) -> dict:
    """The conditions of the pre-written real-confounding reading (PREREGISTRATION.md, 9).

    Section 9 gives that reading when the share is near 0% (the quoted F read under A2.4)
    and the simulation fails to reproduce the pattern, and it then reports that
    HT-design and AIPW-p̂ agree. Operationalized here (not pre-registered): the main
    simulation grid reproduces the pattern if, in every release that kept at most 30% of
    non-visitors, the r = 1 share is below 50% (the A2.4 side) while the true share is
    at least 100%; HT-design agrees with AIPW-p̂ if the 95% CI of their paired difference
    in relative lift includes 0.
    """
    quoted = audit["effects"]["F"]["quoted"]
    cells = [c for c in sim["cells"] if "fitted" in c]
    low = lambda q: q <= 0.3  # noqa: E731
    f_r1 = sim_per_release(cells, "ht_lgb_r1", low)
    f_true = sim_per_release(cells, "true", low)
    diff = audit["effects"]["paired_differences"]["ht_lgb_minus_aipw_phat_rel"]
    out = {
        "share_near_0": quoted["rule"] == "A2.4",
        "simulation_reproduces_near_0_share": bool(f_r1)
        and all(f < 0.5 for f in f_r1)
        and all(f >= 1.0 for f in f_true),
        "ht_design_agrees_with_aipw": diff["ci95"][0] <= 0 <= diff["ci95"][1],
        "sim_releases": len(f_r1),
        "sim_r1_share_negative": sum(f < 0 for f in f_r1),
        "sim_r1_share_range": [min(f_r1), max(f_r1)] if f_r1 else None,
        "sim_true_share_range": [min(f_true), max(f_true)] if f_true else None,
    }
    out["fallback_applies"] = out["share_near_0"] and not out["simulation_reproduces_near_0_share"]
    return out


def _lifts_sentence(audit: dict) -> str:
    est = audit["effects"]["estimates"]
    ht, dim, adj = est["ht_lgb"], est["dim"], est["aipw_phat"]
    others = [est[k]["rel"] for k in ("aipw_085", "lin", "cupac", "poststrat")]
    pd = audit["effects"]["paired_differences"]
    return (
        f"On the released file, the ad's relative visit lift is {_pct(ht['rel'])} "
        f"{_ci(ht['rel_ci95'])} with the pre-registered design-based estimator (HT-design), "
        f"{_pct(dim['rel'])} {_ci(dim['rel_ci95'])} with the plain difference in means, and "
        f"{_pct(adj['rel'])} {_ci(adj['rel_ci95'])} with covariate adjustment (AIPW with the "
        f"all-rows propensity; the other adjusted estimators give {_pct(min(others))} to "
        f"{_pct(max(others))}), all with 95% paired bootstrap intervals. The paired "
        f"differences, in points of relative lift, are "
        f"{_pts_ci(pd['ht_lgb_minus_dim_rel'])} for HT-design minus the difference in means, "
        f"{_pts_ci(pd['ht_lgb_minus_aipw_phat_rel'])} for HT-design minus AIPW and "
        f"{_pts_ci(pd['dim_minus_aipw_phat_rel'])} for the difference in means minus AIPW."
    )


def _model_check_words(m: str, c: dict) -> str:
    """One propensity model's residual imbalance: largest weighted z, C2ST, calibration."""
    z = c["weighted_balance"][c["feature_max_abs_z"]]["z"]
    parts = [f"largest weighted z {z:+.1f} ({c['feature_max_abs_z']})"]
    wc = c.get("weighted_c2st_nested") or c.get("weighted_c2st")
    if wc:
        nested = "fold-nested " if "weighted_c2st_nested" in c else ""
        parts.append(
            f"{nested}weighted two-sample AUC {wc['auc']:.4f} [{wc['ci95'][0]:.4f}, "
            f"{wc['ci95'][1]:.4f}]"
        )
    if "calibration_slope_nonvisitors" in c:
        cs = c["calibration_slope_nonvisitors"]
        parts.append(
            f"calibration slope {cs['binned_slope']:.2f} over deciles of p "
            f"({cs['logistic_slope']:.2f} by logistic recalibration)"
        )
    return f"{MODEL_WORDS[m]}: " + ", ".join(parts)


def _share_sentence(audit: dict) -> str:
    F = audit["effects"]["F"]
    v, quoted = F["versions"], F["quoted"]
    dc = audit["design_check"]
    checks = dc["models"]
    passed = [m for m in ("lgb", "logit") if checks[m]["passed"]]
    max_z = dc["rule"].split("|z| < ")[1].split(" ")[0]
    detail = "; ".join(_model_check_words(m, checks[m]) for m in ("lgb", "logit"))
    lead = _passed_words(passed)
    return (
        f"The share of that adjustment which is the sampling footprint of the ad's own effect "
        f"depends on how many non-visitors Criteo kept, which it did not publish: it is "
        f"{_share(v['ht_lgb']['point'])} {_share_ci(v['ht_lgb']['ci95'])} with plain HT-design, "
        f"{_share(v['ht_lgb_r20']['point'])} {_share_ci(v['ht_lgb_r20']['ci95'])} if 1 in 20 "
        f"non-visitors was kept (r = 20), {_share(v['ht_lgb_r5']['point'])} "
        f"{_share_ci(v['ht_lgb_r5']['ci95'])} if 1 in 5 was kept (r = 5), and "
        f"{_share(v['ht_lgb_r1']['point'])} {_share_ci(v['ht_lgb_r1']['ci95'])} if none was "
        f"dropped (r = 1, although Criteo says labels were negatively sampled). The "
        f"pre-registered rule quotes the smallest version among the propensity models that "
        f"pass the balance check (every weighted |z| below {max_z} among non-visitors); "
        f"{lead[0].lower()}{lead[1:]} ({detail}; the two-sample AUCs and calibration slopes "
        f"are report-only). The quote is {_share(quoted['point'])} "
        f"{_share_ci(quoted['ci95'])} ({_version_words(quoted['version'])}), read as "
        f'"{quoted["reading"]}" (`PREREGISTRATION.md`, A1.6 and {quoted["rule"]}).'
    )


F_COLUMNS = [("", "plain"), ("_r20", "r = 20"), ("_r5", "r = 5"), ("_r1", "r = 1")]
F_ROWS = [
    ("lgb", "LightGBM (primary)"),
    ("logit", "logistic (cross-check, A1.3)"),
    ("sens", "less regularized LightGBM (report-only, A1.5)"),
    ("const", "constant, F_null (A1.4)"),
]


def _f_versions_table(audit: dict) -> str:
    """Every version of the footprint share F: four propensities by four HT-design versions
    (A1.3 to A1.6), with the balance check of each propensity and the quote in bold."""
    F = audit["effects"]["F"]
    v, quoted = F["versions"], F["quoted"]["version"]
    checks = audit["design_check"]["models"]
    lines = [
        "Every version of the footprint share, with 95% paired bootstrap intervals (the "
        "pre-registered quote in bold; r is the assumed weight of a non-visitor, r = 1 meaning "
        "none was dropped):",
        "",
        "| Propensity | Balance check (largest weighted \\|z\\|) | Plain HT-design | "
        + " | ".join(f"HT-design R2(c), {w}" for _, w in F_COLUMNS[1:])
        + " |",
        "|---|---|---|---|---|---|",
    ]
    for m, label in F_ROWS:
        c = checks[m]
        check = f"{'passed' if c['passed'] else 'failed'} ({c['max_abs_z']:.1f})"
        cells = []
        for suffix, _ in F_COLUMNS:
            key = f"ht_{m}{suffix}"
            x = f"{_share(v[key]['point'])} {_share_ci(v[key]['ci95'])}"
            cells.append(f"**{x}**" if key == quoted else x)
        lines.append(f"| {label} | {check} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _section9_sentence(audit: dict, sim: dict) -> str:
    chk = section9_check(audit, sim)
    pd = audit["effects"]["paired_differences"]
    diff = _pts_ci(pd["ht_lgb_minus_aipw_phat_rel"])
    if chk["fallback_applies"]:
        agree = (
            "and HT-design and AIPW agree"
            if chk["ht_design_agrees_with_aipw"]
            else f"but HT-design and AIPW differ by {diff} points"
        )
        return (
            "The pre-written real-confounding reading (`PREREGISTRATION.md`, section 9) "
            f"applies: the share is near 0% and the simulation does not reproduce it, {agree}."
        )
    if not chk["share_near_0"]:
        return ""
    lo, hi = chk["sim_true_share_range"]
    neg, n = chk["sim_r1_share_negative"], chk["sim_releases"]
    how = "every" if neg == n else f"{neg} of {n}"
    text = (
        f"That reading comes from rule A2.4 alone. Section 9 of `PREREGISTRATION.md` gives "
        f"the real-confounding reading only to a near-0% share that the simulation fails to "
        f"reproduce, and it then reports that HT-design and AIPW agree. Neither holds here: "
        f"the main simulation grid below reproduces a negative r = 1 share (in {how} simulated "
        f"release that kept at most 30% of non-visitors) while the true share there is "
        f"{_share(lo)} to {_share(hi)}, and HT-design and AIPW differ by {diff} points"
    )
    r1 = ("ht_lgb_r1_minus_aipw_phat_rel", "ht_logit_r1_minus_aipw_phat_rel")
    if all(k in pd for k in r1):
        below = all(pd[k]["ci95"][1] < 0 for k in r1)
        text += (
            f"; at r = 1, HT-design {'sits below' if below else 'differs from'} AIPW "
            f"({_pts_ci(pd[r1[0]])} points with the LightGBM propensity, "
            f"{_pts_ci(pd[r1[1]])} with the logistic one)"
        )
    return text + "."


def _sim_sentence(cells: list[dict], lead: str) -> str:
    """Bias of AIPW, DiM and HT-design by share of non-visitors kept, fitted and exact."""
    sampled = lambda q: q < 1  # noqa: E731
    g = dict(Q_GROUPS)
    aipw = sim_bias(cells, "aipw_phat", sampled)
    aipw_x = sim_exact(cells, "adjusted_true_strata", sampled)
    dim, dim_x = sim_bias(cells, "dim", sampled), sim_exact(cells, "dim", sampled)

    def ht(key):
        return sim_bias(cells, "ht_lgb", g[key]), sim_exact(cells, "ht_design_true_strata", g[key])

    (h10, h10x), (h30, h30x), (h100, h100x) = ht("le10"), ht("q30"), ht("q100")
    own = sim_bias(cells, "ht_lgb_trueq", g["le10"])
    d30, d30x = sim_bias(cells, "dim", g["q30"]), sim_exact(cells, "dim", g["q30"])

    def low_or_off(vals, exact):
        if max(vals) < 0 and max(exact) < 0:
            return f"biased low by {_span(vals, False)} points (exact {_span(exact, False)})"
        if min(vals) > 0 and min(exact) > 0:
            return f"biased high by {_span(vals, False)} points (exact {_span(exact, False)})"
        return f"off by {_span(vals)} points (exact {_span(exact)})"

    closer = (
        "closer to the truth than HT-design"
        if max(abs(v) for v in d30) < min(abs(v) for v in h30)
        else "not closer to the truth than HT-design"
    )
    if min(h10x) > 0 and max(own) < 0:
        cancel = (
            f"; part of that is two errors cancelling, since the exact bias with the true "
            f"strata propensity is {_span(h10x)} and the fitted propensity's own error, seen "
            f"after correcting at the true rate, is {_span(own)}"
        )
    else:
        cancel = (
            f" (exact {_span(h10x)}; after correcting at the true rate, the fitted version is "
            f"off by {_span(own)})"
        )
    return (
        f"{lead} covariate adjustment (AIPW) was {low_or_off(aipw, aipw_x)} whenever "
        f"non-visitors were subsampled, and the difference in means {low_or_off(dim, dim_x)}. "
        f"HT-design was off by {_span(h10)} points when at most 10% of non-visitors were kept"
        f"{cancel}. At 30% kept it was off by {_span(h30)} points (exact {_span(h30x)}), and "
        f"the difference in means, off by {_span(d30)} (exact {_span(d30x)}), was {closer}; "
        f"with none dropped HT-design was off by {_span(h100)} points (exact {_span(h100x)})."
    )


def _sampled(q: float) -> bool:
    return q < 1


def _file_gap_pts(audit: dict) -> float:
    return 100 * audit["effects"]["paired_differences"]["dim_minus_aipw_phat_rel"]["point"]


def _file_p_nv_auc(audit: dict) -> float:
    """The file's cross-fitted LightGBM p_nv AUC among non-visitors (the simulation's settings)."""
    return audit["design_check"]["models"]["lgb"]["auc_among_nonvisitors"]


def _imbalance_words(sim_cells: list[dict], audit: dict) -> str:
    """How the main grid's design imbalance compares with the file's."""
    nv = [
        abs(c["qualitative_pattern"]["expected"]["x_test"]["nonvisitors"]["z"]) for c in sim_cells
    ]
    auc = [c["fitted_p_nv_auc_mean"] for c in sim_cells if _sampled(c["q"])]
    gap = sim_gap_per_release(sim_cells, lambda q: True)
    file_nv = audit["balance"]["summary"]["nonvisitors"]["max_abs_z"]
    file_auc, file_gap = _file_p_nv_auc(audit), _file_gap_pts(audit)
    weaker = max(nv) < file_nv and max(auc) < file_auc
    return (
        f"This grid's design-level imbalance is {'weaker than' if weaker else 'not weaker than'} "
        f"the file's: its test feature's expected non-visitor |z| is at most {max(nv):.0f}, "
        f"while the file's largest non-visitor |z| among its 12 features is {file_nv:.0f}, and "
        f"its fitted non-visitor propensity's AUC is at most {max(auc):.4f} when non-visitors "
        f"were subsampled, against {file_auc:.4f} for the same model on the file. Its gap "
        f"between the difference in means and AIPW is at most {max(gap):.1f} points in any "
        f"release, against {file_gap:.1f} on the file."
    )


def _share_span(vals: list[float]) -> str:
    lo, hi = _share(min(vals)), _share(max(vals))
    return lo if lo == hi else f"{lo} to {hi}"


def _below(v: float, ref: float) -> str:
    return "below" if v < ref else "not below"


def _offset_words(cells: list[dict]) -> str:
    """Why the difference in means can sit near the truth: design imbalance against footprint.

    Printed only when the results show it: with no non-visitor dropped (no footprint) the
    difference in means is biased high, both fitted and exact, and every exact bias with
    subsampling is lower than that.
    """
    full = lambda q: q == 1  # noqa: E731
    hi, hi_x = sim_bias(cells, "dim", full), sim_exact(cells, "dim", full)
    sub_x = sim_exact(cells, "dim", _sampled)
    if not (hi and min(hi) > 0 and min(hi_x) > 0 and max(sub_x) < min(hi_x)):
        return ""
    return (
        f" The difference in means sits nearer the truth than in the main grid because two "
        f"biases offset: with none dropped, where there is no footprint, the design imbalance "
        f"alone puts it {_span(hi, False)} points high (exact {_span(hi_x, False)}), and "
        f"subsampling pulls it down."
    )


def _second_calibration_sentence(sim: dict, audit: dict) -> str:
    """The second calibration (``unequal_arms``): its fit to the file, biases and shares."""
    sc = sim["unequal_arms"]
    cells = [c for c in sc["cells"] if "fitted" in c]
    z_t = sc["design"]["z_target_x_test_nonvisitors"]["value"]
    z_all = [c["qualitative_pattern"]["expected"]["x_test"]["all_rows"]["z"] for c in cells]
    auc = [c["fitted_p_nv_auc_mean"] for c in cells if _sampled(c["q"])]
    low = lambda q: q <= 0.3  # noqa: E731
    full = lambda q: q == 1  # noqa: E731
    f_r1, f_true = sim_per_release(cells, "ht_lgb_r1", low), sim_per_release(cells, "true", low)
    f_r1_full = sim_per_release(cells, "ht_lgb_r1", full)
    f_true_full = sim_per_release(cells, "true", full)
    neg = sum(f < 0 for f in f_r1)
    gap, gap_full = sim_gap_per_release(cells, _sampled), sim_gap_per_release(cells, full)
    slope_fit = sim_slopes_per_release(cells, "fitted")
    slope_true = sim_slopes_per_release(cells, "oracle")
    file_gap, file_slope = _file_gap_pts(audit), audit["footprint"]["slope"]
    n_rel = sum(c["reps"] for c in cells)
    rate = lambda m: sum(c["fitted"]["balance_pass_rate"][m] * c["reps"] for c in cells)  # noqa: E731
    const_fail, lgb_pass = n_rel - round(rate("const")), round(rate("lgb"))
    lead = (
        f"A second calibration gives one feature a design-level imbalance as strong as the "
        f"file's strongest: tests enter at arm ratios that rise with their visit rates, and "
        f"only the pooled release is re-balanced to 85% treated, with the spread set so that "
        f"the test feature's expected non-visitor z is {z_t:.0f} (all rows: {min(z_all):.0f} "
        f"to {max(z_all):.0f}). Its fitted non-visitor propensity has an AUC of "
        f"{_span_auc(auc)} when non-visitors were subsampled, against {_file_p_nv_auc(audit):.4f} "
        f"for the same model on the file. There ({_reps_words(cells)}),"
    )
    return (
        _sim_sentence(cells, lead)
        + _offset_words(cells)
        + f" Its gap between the difference in means and AIPW was {_span(gap, False)} points "
        f"per release with non-visitors subsampled, {_below(max(gap), file_gap)} the file's "
        f"{file_gap:.1f}, and its footprint slope was at most {max(slope_fit):.2f} with fitted "
        f"models and {max(slope_true):.2f} with the true ones, "
        f"{_below(max(slope_fit + slope_true), file_slope)} the file's {file_slope:.2f}. The "
        f"r = 1 share was {_share_span(f_r1)} in the {len(f_r1)} releases that kept at most "
        f"30% (negative in {neg}), while the true share was {_share_span(f_true)}; with none "
        f"dropped the gap is only {_span(gap_full, False)} points and the share carries no "
        f"information (r = 1: {_share_span(f_r1_full)}; true: {_share_span(f_true_full)}). "
        f"The balance check rejected the constant propensity in {const_fail} of {n_rel} "
        f"releases and passed the fitted LightGBM propensity in {lgb_pass} of {n_rel}."
    )


def _span_auc(vals: list[float]) -> str:
    lo, hi = f"{min(vals):.4f}", f"{max(vals):.4f}"
    return lo if lo == hi else f"{lo} to {hi}"


def render_result0(audit: dict, sim: dict) -> str:
    """Result 0 from results/audit.json and results/pipeline_sim.json.

    The lifts and their paired differences; the footprint share at every assumed
    non-visitor sampling rate next to the pre-registered quote and its reading, verbatim,
    and a table of every version (four propensities by four HT-design versions);
    whether the pre-written real-confounding reading of section 9 applies; and the
    simulation by share of non-visitors kept, with exact expectations beside the
    fitted-nuisance means, for the main grid and (when run) the second calibration.
    """
    cells = [c for c in sim["cells"] if "fitted" in c]
    qs = [c["q"] for c in cells]
    lead = (
        f"In a simulation of Criteo's documented release pipeline with a known lift "
        f"(calibrated to the released file's rates; 3 or 8 pooled tests, each re-balanced to "
        f"85% treated; {min(qs):.0%} to {max(qs):.0%} of non-visitors kept; "
        f"{_reps_words(cells)}; means with fitted nuisances, exact expectations with the true "
        f"models in parentheses),"
    )
    paras = [
        _lifts_sentence(audit),
        _share_sentence(audit),
        _f_versions_table(audit),
        _section9_sentence(audit, sim),
        _sim_sentence(cells, lead) + " " + _imbalance_words(cells, audit),
    ]
    if "unequal_arms" in sim:
        paras.append(_second_calibration_sentence(sim, audit))
    paras.append(
        "Source: `results/audit.json` → `effects`, `design_check`, `balance`, `footprint`; "
        "`results/pipeline_sim.json` → `cells`"
        + (", `unequal_arms`" if "unequal_arms" in sim else "")
        + ". Simulated biases are means over each cell's releases with fitted nuisances unless "
        "marked exact; simulated shares, gaps and slopes are per release."
    )
    return "\n\n".join(p for p in paras if p)
