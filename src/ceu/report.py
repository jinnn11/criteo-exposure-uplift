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


def render_result0(audit: dict, sim: dict) -> str:
    """Result 0 in three plain sentences, from results/audit.json and results/pipeline_sim.json."""
    est = audit["effects"]["estimates"]
    ht, dim, adj = est["ht_lgb"], est["dim"], est["aipw_phat"]
    q = audit["effects"]["F"]["quoted"]
    checks = audit["design_check"]["models"]
    passed = [m for m in ("lgb", "logit") if checks[m]["passed"]]
    cells = [c for c in sim["cells"] if "fitted" in c]

    def rng(key: str) -> str:
        b = [c["fitted"]["bias_vs_truth"][key]["bias_pts"] for c in cells]
        return f"{min(b):+.1f} to {max(b):+.1f} points"

    s1 = (
        f"On the released file, the ad's relative visit lift is {_pct(ht['rel'])} "
        f"{_ci(ht['rel_ci95'])} with the design-based estimator (HT-design, the pre-registered "
        f"primary), {_pct(dim['rel'])} {_ci(dim['rel_ci95'])} with the plain difference in means, "
        f"and {_pct(adj['rel'])} {_ci(adj['rel_ci95'])} with covariate adjustment (AIPW with the "
        f"all-rows propensity), all with 95% paired bootstrap intervals."
    )
    s2 = (
        f"The share of the covariate adjustment that is the sampling footprint of the ad's own "
        f"effect is {100 * q['point']:.0f}% [{100 * q['ci95'][0]:.0f}, {100 * q['ci95'][1]:.0f}] "
        f"(the most conservative pre-registered version, {q['version']}), which the pre-registered "
        f'rules read as "{q["reading"]}"; the design propensity '
        + (
            f"passed the weighted balance check ({', '.join(passed)})."
            if passed
            else "did not pass the weighted balance check, so this share is a labelled bound."
        )
    )
    s3 = (
        f"In a simulation of Criteo's documented release pipeline, calibrated to the released "
        f"file, with a known lift (q from {min(c['q'] for c in cells):g} to "
        f"{max(c['q'] for c in cells):g}, 3 and 8 pooled tests), the bias against the truth was "
        f"{rng('aipw_phat')} for covariate adjustment (AIPW), {rng('dim')} for the difference "
        f"in means, {rng('ht_lgb')} for HT-design, and {rng('ht_lgb_trueq')} for HT-design "
        f"corrected at the true sampling rate."
    )
    return "\n\n".join(
        [
            s1,
            s2,
            s3,
            "Source: `results/audit.json` → `effects`, `design_check`; "
            "`results/pipeline_sim.json` → `cells` (fitted nuisances; simulated numbers).",
        ]
    )
