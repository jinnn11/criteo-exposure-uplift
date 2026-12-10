"""Generated sections of the Markdown reports, written only from results/*.json.

A generated section sits between ``<!-- BEGIN GENERATED: name -->`` and
``<!-- END GENERATED: name -->``. Everything outside the markers is prose without
result numbers, so no number in a report is typed by hand. DATA.md is generated
now; README.md and RESULTS.md sections are added as their results exist.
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


def build_data_card(text: str, contract: dict, audit: dict, sim: dict | None = None) -> str:
    text = fill(text, "file_facts", render_file_facts(contract, audit))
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
    """A footprint share as a whole percent (it can be negative or above 100%)."""
    return f"{100 * v:.0f}%"


def _share_ci(ci: list[float]) -> str:
    return f"[{100 * ci[0]:.0f}, {100 * ci[1]:.0f}]"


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


def _low_by(vals: list[float]) -> str:
    """'biased low by a to b points' when every value is negative, else a signed range."""
    lo, hi = min(vals), max(vals)
    if hi < 0:
        return f"biased low by {-hi:.1f} to {-lo:.1f} points"
    return f"off by {lo:+.1f} to {hi:+.1f} points"


def render_result0(audit: dict, sim: dict) -> str:
    """Result 0 in three plain sentences, from results/audit.json and results/pipeline_sim.json.

    Sentence 2 gives the footprint share at every assumed non-visitor sampling rate next
    to the pre-registered quote, because the reading depends on that withheld rate.
    """
    est, F = audit["effects"]["estimates"], audit["effects"]["F"]
    ht, dim, adj = est["ht_lgb"], est["dim"], est["aipw_phat"]
    others = [est[k]["rel"] for k in ("aipw_085", "lin", "cupac", "poststrat")]
    v, quoted = F["versions"], F["quoted"]
    checks = audit["design_check"]["models"]
    passed = [m for m in ("lgb", "logit") if checks[m]["passed"]]
    cells = [c for c in sim["cells"] if "fitted" in c]

    def bias(key: str, keep) -> list[float]:
        return [c["fitted"]["bias_vs_truth"][key]["bias_pts"] for c in cells if keep(c["q"])]

    def per_release(key: str, keep) -> list[float]:
        return [f for c in cells if keep(c["q"]) for f in c["fitted"]["F"][key]["per_rep"]]

    sampled = lambda q: q < 1  # noqa: E731
    f_r1 = per_release("ht_lgb_r1", lambda q: q <= 0.3)
    f_true = per_release("true", lambda q: q <= 0.3)
    n_neg = sum(f < 0 for f in f_r1)
    s1 = (
        f"On the released file, the ad's relative visit lift is {_pct(ht['rel'])} "
        f"{_ci(ht['rel_ci95'])} with the pre-registered design-based estimator (HT-design), "
        f"{_pct(dim['rel'])} {_ci(dim['rel_ci95'])} with the plain difference in means, and "
        f"{_pct(adj['rel'])} {_ci(adj['rel_ci95'])} with covariate adjustment (AIPW with the "
        f"all-rows propensity; the other adjusted estimators give {_pct(min(others))} to "
        f"{_pct(max(others))}), all with 95% paired bootstrap intervals."
    )
    s2 = (
        f"The share of that adjustment which is the sampling footprint of the ad's own effect "
        f"depends on how many non-visitors Criteo kept, which it did not publish: it is "
        f"{_share(v['ht_lgb']['point'])} {_share_ci(v['ht_lgb']['ci95'])} with plain HT-design, "
        f"{_share(v['ht_lgb_r20']['point'])} {_share_ci(v['ht_lgb_r20']['ci95'])} if 1 in 20 "
        f"non-visitors was kept (r = 20), {_share(v['ht_lgb_r5']['point'])} "
        f"{_share_ci(v['ht_lgb_r5']['ci95'])} if 1 in 5 was kept (r = 5), and "
        f"{_share(v['ht_lgb_r1']['point'])} {_share_ci(v['ht_lgb_r1']['ci95'])} if none was "
        f"dropped (r = 1, although Criteo says labels were negatively sampled); the pre-registered "
        f"rule quotes the smallest version among propensity models that pass the balance check ("
        + _passed_words(passed)
        + f"), {_share(quoted['point'])} {_share_ci(quoted['ci95'])} "
        f'({_version_words(quoted["version"])}), and reads it as "{quoted["reading"]}" '
        f"(`PREREGISTRATION.md`, A1.6 and {quoted['rule']})."
    )
    s3 = (
        f"In a simulation of Criteo's documented release pipeline with a known lift (calibrated to "
        f"the released file's rates; 3 or 8 pooled tests; {min(c['q'] for c in cells):.0%} to "
        f"{max(c['q'] for c in cells):.0%} of non-visitors kept), covariate adjustment (AIPW) was "
        f"{_low_by(bias('aipw_phat', sampled))} and the difference in means "
        f"{_low_by(bias('dim', sampled))} whenever non-visitors were subsampled, HT-design was "
        f"off by {min(bias('ht_lgb', lambda q: q <= 0.1)):+.1f} to "
        f"{max(bias('ht_lgb', lambda q: q <= 0.1)):+.1f} points when at most 10% were kept (up to "
        f"{max(bias('ht_lgb', lambda q: True)):+.1f} points with none dropped), and the r = 1 share "
        + (
            "was negative in every"
            if n_neg == len(f_r1)
            else f"was negative in {n_neg} of {len(f_r1)}"
        )
        + f" simulated release that kept at most 30% although the true share there was "
        f"{_share(min(f_true))} to {_share(max(f_true))}."
    )
    return "\n\n".join(
        [
            s1,
            s2,
            s3,
            "Source: `results/audit.json` → `effects`, `design_check`; "
            "`results/pipeline_sim.json` → `cells` (fitted nuisances; simulated numbers, "
            "means over 3 releases per cell; the shares are per release).",
        ]
    )
