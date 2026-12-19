"""RESULTS.md's generated sections, written only from results/*.json (see ceu.report).

Reporting rules (the intervals follow PREREGISTRATION.md, section 7): values per
1,000 users or per 1,000 paid exposures with 2 decimals, shares with 1 decimal, 95%
intervals in brackets, and every table names its estimator, whether R2(c) is applied, the
non-visitor weight r, the number of evaluation users and the selection fold.
"""

from __future__ import annotations

import math

from ceu.evaluation import H2_CELLS
from ceu.report import fill, render_result0

EST = {
    "ht": "HT-design",
    "ht_logit": "HT-design with the logistic p̂_nv",
    "htc": "HT-design R2(c)",
    "dim": "DiM",
    "aipw": "AIPW-p̂",
}
REACH = {"P4": "ê (P4)", "P4b": "ê⁻ (P4b)"}
READOUTS = {"R_10": "R(10%)", "R_Q": "R_Q"}
READINGS = {
    "robust": "robust",
    "null": "null",
    "depends_on_r": "depends on the unknown sampling rate",
    "not_robust": "not robust",
}


def _md_cell(text: object) -> str:
    """Escape pipes so a Markdown table cell keeps its column."""
    return str(text).replace("|", r"\|")


def _v(x: float) -> str:
    return f"{x:.2f}"


def _vci(s: dict) -> str:
    """A value per 1,000 users or paid exposures with its 95% CI."""
    return f"{s['point']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]"


def _dci(s: dict) -> str:
    """A signed difference per 1,000 with its 95% CI."""
    return f"{s['point']:+.2f} [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]"


def _sh(x: float) -> str:
    return f"{100 * x:.1f}%"


def _shci(s: dict) -> str:
    return f"{100 * s['point']:.1f}% [{100 * s['ci95'][0]:.1f}, {100 * s['ci95'][1]:.1f}]"


def _nci(s: dict) -> str:
    """A count with its 95% CI, as whole numbers."""
    return f"{s['point']:,.0f} [{s['ci95'][0]:,.0f}, {s['ci95'][1]:,.0f}]"


def _sets(cell: dict) -> str:
    return (
        "ê (primary)" if cell["sets"].startswith("planned with e (") else f"e_r at r = {cell['r']}"
    )


def _dshci(s: dict) -> str:
    """A signed share (a relative gain) with its 95% CI."""
    return f"{100 * s['point']:+.1f}% [{100 * s['ci95'][0]:+.1f}, {100 * s['ci95'][1]:+.1f}]"


def _excl(ci: list[float]) -> str:
    return "yes" if ci[0] > 0 or ci[1] < 0 else "no"


def _caption(
    est: str,
    r: str,
    n: int,
    sets: str | None = None,
    r2c: str = "not applied",
    note: str | None = None,
) -> str:
    out = (
        f"*Estimator: {est}; R2(c) {r2c}; r = {r}; "
        f"N = {n:,} evaluation users; policies selected on the validation fold"
    )
    out += f"; {sets}" if sets else ""
    return out + (f". {note}*" if note else "*")


def _report_only(k: int, what: str) -> str:
    """The caption note of a table whose comparisons no pre-registered rule reads."""
    return (
        f"{what} report-only: not part of the A3 rule; {k} comparisons with no multiplicity "
        "adjustment; not for headline use"
    )


def _rate(x: float) -> str:
    """A small share as a percentage with two significant digits (0 as 0%)."""
    if x == 0:
        return "0%"
    d = max(1, 1 - math.floor(math.log10(100 * x)))
    return f"{100 * x:.{d}f}%"


def _commit(line: str) -> tuple[str, str]:
    h, date, _ = line.split(" ", 2)
    return h[:7], date


# ---------------------------------------------------------------------------
# Setup and provenance
# ---------------------------------------------------------------------------
def _stage_commits(manifest: dict) -> str:
    """Which commit each evaluation stage last ran from (results/manifest.json)."""
    last = {}
    for ev in manifest["evaluation"]["events"]:
        last[ev["stage"]] = ev["git_head"][:7]
    by_commit: dict[str, list[str]] = {}
    for stage, commit in last.items():
        by_commit.setdefault(commit, []).append(stage)
    return "; ".join(f"{', '.join(st)} at `{c}`" for c, st in by_commit.items())


def render_setup(h: dict, manifest: dict) -> str:
    s, sel, bs, pv = h["set"], h["selection"], h["bootstrap"], h["provenance"]
    iv = pv["inputs_verified"]
    commits = [_commit(c) for c in pv["preregistration_commits_oldest_first"]]
    first, later = commits[0], commits[1:]
    prereg = f"`PREREGISTRATION.md` was first committed at `{first[0]}` ({first[1]})"
    if later:
        prereg += "; later commits to it (the dated amendments under Deviations): " + ", ".join(
            f"`{c}` ({d})" for c, d in later
        )
    lo, hi = s["propensity_clip"]
    return "\n".join(
        [
            f"- Pre-registration: {prereg}.",
            f"- Evaluation set: {s['rows']:,} users ({s['treated']:,} treated, "
            f"{s['controls']:,} controls; {s['visitors']:,} visitors; {s['exposed']:,} exposed), "
            f"held out from every policy's fit and from the selection (only AIPW-p̂'s evaluation "
            f"nuisances are cross-fitted on it). p̂_nv is clipped to [{lo}, {hi}]; "
            + (
                f"the clip changes {_sh(s['p_nv_clip_rate'])} of users."
                if s["p_nv_clip_rate"] > 0
                else "no evaluation user's p̂_nv lies outside it."
            ),
            f"- Selected on the validation fold before the evaluation set was scored: ITT* = "
            f"{sel['itt_star_name']} ({sel['itt_star']}); τc* = {sel['tau_star_name']} "
            f"({sel['tau_star']}).",
            f"- Order of events, from times and hashes recorded when each step ran (not file "
            f"times): ITT* selected at {iv['selection_itt_written_utc']}, τc* selected at "
            f"{iv['selection_tau_written_utc']}, evaluation set scored once at {iv['scored_utc']}. "
            f"Before each evaluation stage, `results/selection.json` still had the SHA-256 "
            f"recorded at scoring (`{iv['selection_sha256'][:12]}`), the scores file had its "
            f"recorded SHA-256 (`{iv['eval_scores_sha256'][:12]}`), and every stage ran from "
            f"committed code ({_stage_commits(manifest)}; `results/manifest.json` → "
            "`evaluation.events`).",
            f"- Uncertainty: paired Poisson bootstrap over evaluation users, "
            f"{bs['replicates']:,} replicates (seed {bs['seed']}), the same weight draw for every "
            f"policy, sets fixed at their full-sample cut points, 95% percentile intervals; ratios "
            f"are computed within each replicate.",
            "",
            "Source: `results/headline.json` → `set`, `selection`, `bootstrap`, `provenance`.",
        ]
    )


def render_estimator_note(audit: dict) -> str:
    d = audit["effects"]["paired_differences"]["ht_lgb_minus_dim_rel"]
    ci = d["ci95"]
    return (
        f"On the released file, the paired difference in relative lift between HT-design and the "
        f"difference in means is {100 * d['point']:+.2f} points [{100 * ci[0]:+.2f}, "
        f"{100 * ci[1]:+.2f}]. That is a "
        "measured difference between two estimators on the same data, not a bias that "
        "HT-design removes: nothing here shows which of the two is closer to the truth on this "
        "file, and the policy results below are reported under HT-design, DiM and AIPW-p̂ side "
        "by side.\n\nSource: `results/audit.json` → `effects.paired_differences`."
    )


# ---------------------------------------------------------------------------
# H1
# ---------------------------------------------------------------------------
def _readout(rd: dict) -> str:
    if rd["stable"]:
        return _shci(rd["share"])
    return f"ratio unstable; reach − ITT* {_dci(rd['paired_difference_reach_minus_itt'])}"


DIFF = "paired_difference_reach_minus_itt"
CI_WORDS = {1: "lies above 0", -1: "lies below 0", 0: "includes 0"}
QUANTITY_WORDS = {"share": "the share", DIFF: "the paired difference reach − ITT*"}
REACH_VS_ITT = {-1: "falls short of ITT*", 0: "cannot be told apart from ITT*", 1: "exceeds ITT*"}


def _flip_words(rob: dict) -> str:
    """Why a readout is not robust: which conclusion's CI moves, under which estimator."""
    parts = []
    for q in rob["compared"]:
        s = rob["ci_sign_by_estimator"][q]
        moved = [e for e in s if e != "ht" and s[e] != s["ht"]]
        if moved:
            under = " and ".join(f"{CI_WORDS[s[e]]} under {EST[e]}" for e in moved)
            parts.append(
                f"the CI of {QUANTITY_WORDS[q]} {CI_WORDS[s['ht']]} under HT-design but {under}"
            )
    return "; ".join(parts)


def _and(items: list[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _label_lines(h1: dict) -> str:
    """Which readouts are not robust and why, and what holds under every estimator."""
    rob = h1["robustness"]
    by_reason: dict[str, list[str]] = {}
    for k, name in READOUTS.items():
        for pid in REACH:
            if rob[k][pid]["label"] != "robust":
                by_reason.setdefault(_flip_words(rob[k][pid]), []).append(
                    f"{name} with {REACH[pid]}"
                )
    out = [
        f"Not robust: {_and(readouts)}, because {reason}." for reason, readouts in by_reason.items()
    ]
    every = [rob[k][pid] for k in READOUTS for pid in REACH]
    if all("share" in c["compared"] for c in every) and all(
        s == 1 for c in every for s in c["ci_sign_by_estimator"]["share"].values()
    ):
        out.append(
            "In every row the share's CI lies above 0 under all three estimators: that reach "
            "reproduces part of ITT*'s value holds whichever estimator is used."
        )
    return " ".join(out)


def _quote_words(name: str, q: dict, rob: dict, by: dict, k: str) -> str:
    """The pre-registered quote of one readout with what its label allows to be said."""
    pid = q["quoted"]
    out = f"{name} = {_shci(q)} with {REACH[pid]} (the smaller of the two reach models)"
    signs = rob["ci_sign_by_estimator"][DIFF]
    if rob["label"] == "robust":
        verb = REACH_VS_ITT[signs["ht"]]
        return out + f"; reach {verb} under all three estimators"
    moved: dict[str, list[str]] = {}
    for flip in rob["flips"]:
        moved.setdefault(flip["quantity"], []).append(flip["estimator"])

    def values(e: str) -> str:
        rd = by[e][k][pid]
        share = f"the share is {_shci(rd['share'])} and " if rd["stable"] else ""
        return f"under {EST[e]} {share}reach − ITT* is {_dci(rd[DIFF])}"

    for quantity, ests in moved.items():
        if quantity == DIFF:
            claim = (
                f"whether reach {REACH_VS_ITT[signs['ht']]} at all"
                if signs["ht"] != 0
                else "that reach cannot be told apart from ITT*"
            )
        else:
            claim = "that reach reproduces part of ITT*'s value"
        out += f"; {claim} is not robust: " + "; ".join(values(e) for e in ests)
    return out


def render_h1(h: dict) -> str:
    h1, n = h["h1"], h["set"]["rows"]
    itt = h["selection"]["itt_star_name"]
    by = h1["by_estimator"]
    ests = ("ht", "dim", "aipw")
    lines = [
        "| Readout | Reach model | HT-design (primary) | DiM | AIPW-p̂ | Label (section 2) |",
        "|---|---|---|---|---|---|",
    ]
    for k, name in READOUTS.items():
        for pid, rname in REACH.items():
            cells = [_readout(by[e][k][pid]) for e in ests]
            label = h1["robustness"][k][pid]["label"]
            lines.append(f"| {name} | {rname} | " + " | ".join(cells) + f" | {label} |")
    lines += [
        "",
        _caption(
            "as named per column",
            "1",
            n,
            "user budget u = 10% (R(10%)) and the Qini over u = 1%, ..., 100% (R_Q)",
        ),
        "",
        "Paired difference reach − ITT* (per 1,000 users: V(10%) for R(10%), the Qini for R_Q):",
        "",
        "| Readout | Reach model | HT-design (primary) | DiM | AIPW-p̂ |",
        "|---|---|---|---|---|",
    ]
    for k, name in READOUTS.items():
        for pid, rname in REACH.items():
            cells = [_dci(by[e][k][pid][DIFF]) for e in ests]
            lines.append(f"| {name} | {rname} | " + " | ".join(cells) + " |")
    lines += [
        "",
        _caption("as named per column", "1", n, "the same readouts as the table above"),
        "",
        "The label compares two conclusions between HT-design and each of DiM and AIPW-p̂ "
        "(`PREREGISTRATION.md`, section 2): that reach reproduces part of ITT*'s value above "
        "random (the share's CI against 0, when every estimator's ratio is stable) and whether "
        "reach falls short of ITT* (the CI of the paired difference reach − ITT* against 0). "
        'A change of direction or of significance in either is "not robust". The second '
        "comparison was added after these results were first reported (Deviations).",
        "",
        _label_lines(h1),
        "",
    ]
    quotes = []
    for k, name in READOUTS.items():
        q = by["ht"]["quoted"][k]
        if q["quoted"]:
            quotes.append(_quote_words(name, q, h1["robustness"][k][q["quoted"]], by, k))
        else:
            diffs = "; ".join(f"{REACH[pid]} {_dci(by['ht'][k][pid][DIFF])}" for pid in REACH)
            quotes.append(
                f"no {name} share is quoted, because the 95% CI of its denominator includes 0 "
                f"(ratio stability rule); the paired differences reach − ITT* are {diffs}"
            )
    # The bold span holds no asterisk: "ITT*" inside it would close the emphasis early.
    lines.append(f"**Headline** (HT-design, ITT* = {itt}): " + ". ".join(quotes) + ".")
    curve = h1["curve"]["ht"]
    lines += [
        "",
        "R(u) at the other user budgets (curve), HT-design:",
        "",
        "| User budget u | R(u), ê (P4) | R(u), ê⁻ (P4b) | Denominator's CI excludes 0 |",
        "|---|---|---|---|",
    ]
    for u, row in curve.items():
        lines.append(
            f"| {_sh(float(u))} | {_shci(row['P4'])} | {_shci(row['P4b'])} | "
            f"{'yes' if row['denominator_ci_excludes_0'] else 'no (ratio unstable)'} |"
        )
    lines += ["", _caption("HT-design", "1", n), ""]
    vals = h1["values_ht"]
    lines += [
        "| Policy | V(10%) per 1,000 users | V(10%) − 10% × V(100%) | Qini |",
        "|---|---|---|---|",
    ]
    names = {"P0": "random (P0)", "P4": "reach ê (P4)", "P4b": "reach ê⁻ (P4b)"}
    for pid, v in vals.items():
        label = names.get(pid, f"ITT* ({pid})")
        lines.append(
            f"| {label} | {_vci(v['value_0.1'])} | {_dci(v['value_above_random_0.1'])} "
            f"| {_dci(v['qini'])} |"
        )
    lines += ["", _caption("HT-design", "1", n), ""]
    dg = h1["diagnostics"]
    lines.append(
        "Score-only diagnostics (no outcomes): Spearman correlation of ITT*'s score with "
        + " and ".join(f"{REACH[p]} {dg[p]['spearman_with_itt_star']:.3f}" for p in REACH)
        + "; overlap (Jaccard) of the top 10% "
        + " and ".join(f"{dg[p]['top_0.1_jaccard_with_itt_star']:.3f}" for p in REACH)
        + "; share of the variance of log ITT̂* explained by log reach "
        + " and ".join(
            f"{dg[p]['variance_of_log_itt_explained_by_log_e']['r_squared']:.3f}" for p in REACH
        )
        + f" (users with ITT̂* > 0: "
        f"{_sh(dg['P4']['variance_of_log_itt_explained_by_log_e']['share'])})."
    )
    lines += ["", "Source: `results/headline.json` → `h1`."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# H2
# ---------------------------------------------------------------------------
CELL_ORDER = list(H2_CELLS)  # Amendment 1, A3 (ceu.evaluation.h2_cell_spec)


def _cells_by_sign(dec: dict) -> str:
    """The rule cells grouped by where their 95% CI lies."""
    groups = {1: "CI above 0", -1: "CI below 0", 0: "CI includes 0"}
    parts = []
    for sign, words in groups.items():
        cells = [f"`{c}`" for c, s in dec["cells_ci_sign"].items() if s == sign]
        if cells:
            parts.append(f"{words}: {', '.join(cells)}")
    return "; ".join(parts)


def _decision_words(dec: dict) -> str:
    """The A3 reading in words. Only the null reading quotes the upper end of the primary
    cell's CI (section 9's tight null); the other readings do not."""
    reading = dec["reading"]
    upper = (
        f"The upper end of the primary cell's CI is {_v(dec['primary_ci95_upper'])} "
        "incremental visits per 1,000 paid exposures"
    )
    if reading == "robust":
        return (
            "**Reading (Amendment 1, A3): robust.** All ten 95% CIs exclude 0 with the same sign."
        )
    if reading == "null":
        return (
            "**Reading (Amendment 1, A3): null.** All ten 95% CIs include 0. "
            f"{upper} (section 9: a tight null, reported with the λ sweep below)."
        )
    if reading == "depends_on_r":
        return (
            "**Reading (Amendment 1, A3): depends on the unknown sampling rate.** The "
            "HT-design R2(a) point estimate of G(10%) changes sign between r = 1 and r = 20, "
            f"crossing at r = {dec['crossing_r']:.2f} (linear interpolation in log r between "
            "adjacent grid values). The per-exposure decision cannot be settled from the "
            f"released file (section 9). {_cells_by_sign(dec)}."
        )
    return (
        "**Reading (Amendment 1, A3): not robust.** The ten CIs do not all exclude 0 with one "
        f"sign, not all of them include 0, and the HT-design R2(a) point estimate keeps its sign "
        f"from r = 1 to r = 20. {_cells_by_sign(dec)}. The null reading, and with it a bound "
        "on the gain, does not apply."
    )


def _r1_estimators_words(h2: dict) -> str:
    """ITT*'s and τc*'s value per paid exposure behind the four r = 1 rule cells."""
    cells = {c: h2["cells"][c] for c in CELL_ORDER if h2["cells"][c]["r"] == 1}
    order = list(cells)
    out = []
    for role, pid in (("vpe_itt_star", h2["itt_star"]), ("vpe_tau_star", h2["tau_star"])):
        who = "ITT*" if role == "vpe_itt_star" else "τc*"
        vals = _and([f"{_vci(cells[c][role])} under {EST[cells[c]['estimator']]}" for c in order])
        ht_cell = next(c for c in order if cells[c]["estimator"] == "ht")
        ht = cells[ht_cell][role]["point"]
        rest = [cells[c][role]["point"] for c in order if c != ht_cell]
        out.append(
            f"{who} ({pid}): {vals}; the other three estimators give {_v(min(rest))} to "
            f"{_v(max(rest))} against HT-design's {_v(ht)}"
        )
    return (
        "Incremental visits per 1,000 paid exposures behind the four r = 1 cells (b = 10%, "
        "sets planned with ê): " + ". ".join(out) + "."
    )


def _clip_table(cr: dict) -> list[str]:
    """How often the clip changes R2(c)'s corrected propensity, by r and set."""

    def cell(x: dict) -> str:
        return f"{_rate(x['clip_rate'])} ({x['clipped_users']:,} of {x['users']:,})"

    lo, hi = cr["clip"]
    out = [
        f"R2(c)'s corrected propensity lies outside [{lo}, {hi}], so the clip changes it, for "
        "these shares of users (scores only):",
        "",
        "| r | Sets | ITT*'s set at b = 10% | τc*'s set at b = 10% | All evaluation users | "
        "Largest value on ITT*'s set |",
        "|---|---|---|---|---|---|",
    ]
    for r, rec in cr["by_r"].items():
        sets = "planned with ê" if rec["sets"] == "be" else "planned with e_r"
        out.append(
            f"| {r} | {sets} | {cell(rec['itt_star_set'])} | {cell(rec['tau_star_set'])} | "
            f"{cell(rec['all_users'])} | {rec['itt_star_set']['max']:.3f} |"
        )
    return out


def render_h2(h: dict, boot: dict) -> str:
    h2, n = h["h2"], h["set"]["rows"]
    tau, itt = h2["tau_star"], h2["itt_star"]
    names = {pid: p["name"] for pid, p in boot["policies"].items()}
    p = h2["primary"]
    det = p["sets_detail_ht"]
    lines = [
        f"At an exposure budget of 10% of planned exposures (HT-design, r = 1, sets planned with "
        f"ê), τc* ({tau}) delivers {_vci(p['vpe_tau_star'])} incremental visits per 1,000 "
        f"paid exposures and ITT* ({itt}) {_vci(p['vpe_itt_star'])}: "
        f"**G(10%) = {_dci(p['G'])}**, a relative gain of {_dshci(p['relative_gain'])}.",
        "",
        "| At b = 10%, HT-design | τc* | ITT* |",
        "|---|---|---|",
        f"| Incremental visits per 1,000 paid exposures | {_vci(det[tau]['vpe'])} "
        f"| {_vci(det[itt]['vpe'])} |",
        f"| Incremental visits per 1,000 users | {_vci(det[tau]['value_per_1000_users'])} "
        f"| {_vci(det[itt]['value_per_1000_users'])} |",
        f"| Realized exposures (Σ h^D) | {_nci(det[tau]['realized_exposures'])} "
        f"| {_nci(det[itt]['realized_exposures'])} |",
        f"| Share of users targeted | {_shci(det[tau]['share_of_users'])} "
        f"| {_shci(det[itt]['share_of_users'])} |",
        "",
        _caption("HT-design", "1", n, "sets planned with ê (primary)"),
        "",
        "The ten cells that decide robustness (Amendment 1, A3), each with the full bootstrap:",
        "",
        "| Cell | Estimator | r | Sets | G(10%) per 1,000 paid exposures | CI excludes 0 |",
        "|---|---|---|---|---|---|",
    ]
    for c in CELL_ORDER:
        cell = h2["cells"][c]
        lines.append(
            f"| `{c}` | {EST[cell['estimator']]} | {cell['r']} | {_sets(cell)} | "
            f"{_dci(cell['G'])} | {_excl(cell['G']['ci95'])} |"
        )
    dec = h2["decision"]
    pts = ", ".join(f"{r}: {v:+.2f}" for r, v in dec["ht_r2a_point_by_r"].items())
    lines += [
        "",
        _caption("as named per row", "as named per row", n, r2c="applied only in the `htc` rows"),
        "",
        _decision_words(dec),
        "",
        _r1_estimators_words(h2),
        "",
        *_clip_table(h2["r2c_clip_rates"]),
        "",
        _caption(
            "HT-design R2(c)",
            "as named per row",
            n,
            "sets planned with ê at r = 1, as in the rule cells, and with e_r at the other r",
            r2c="applied",
        ),
        "",
        f"HT-design R2(a) point estimate of G(10%) by r: {pts} (r = 1 is the primary cell, "
        "sets planned with ê; the other r use sets planned with e_r).",
        "",
        "| Exposure budget b | G(b) | Relative gain |",
        "|---|---|---|",
    ]
    for b, g in h2["curve_ht_r1"].items():
        lines.append(f"| {_sh(float(b))} | {_dci(g['G'])} | {_dshci(g['relative_gain'])} |")
    n_other = sum(1 for b in h2["curve_ht_r1"] if float(b) != h2["budget"])
    lines += [
        "",
        _caption(
            "HT-design",
            "1",
            n,
            "sets planned with ê",
            note=_report_only(n_other, f"Budgets other than {_sh(h2['budget'])} are"),
        ),
        "",
    ]
    comp = h2["comparison_ht_r1"]
    budgets = list(next(iter(comp.values())))
    lines += [
        "Incremental visits per 1,000 paid exposures by ranking and budget:",
        "",
        "| Ranking | " + " | ".join(f"b = {_sh(float(b))}" for b in budgets) + " |",
        "|---|" + "---|" * len(budgets),
    ]
    for pid, row in comp.items():
        label = f"{_md_cell(names[pid])} ({pid})"
        lines.append(f"| {label} | " + " | ".join(_vci(row[b]["vpe"]) for b in budgets) + " |")
    lines += ["", _caption("HT-design", "1", n, "sets planned with ê"), ""]
    others = h2["vpe_minus_itt_star_ht_r1"]["by_policy"]
    sweep = [pid for pid in others if pid.startswith(("P9", "P10", "P11"))]
    lines += [
        "Other per-exposure rankings and the λ sweep (P11), at b = 10%, minus ITT*:",
        "",
        "| Ranking | VPE − VPE(ITT*) |",
        "|---|---|",
    ]
    b0 = f"{h2['budget']:g}"
    for pid in sweep:
        mark = " (τc*: the primary G(10%))" if pid == tau else ""
        lines.append(f"| {_md_cell(names[pid])} ({pid}){mark} | {_dci(others[pid][b0])} |")
    n_sweep = sum(1 for pid in sweep if pid != tau)
    lines += [
        "",
        _caption(
            "HT-design",
            "1",
            n,
            "sets planned with ê",
            note=_report_only(n_sweep, "Rows other than the primary G(10%) are")
            + "; other budgets in `results/headline.json` → `h2.vpe_minus_itt_star_ht_r1`",
        ),
        "",
        "Source: `results/headline.json` → `h2`; `results/bootstrap_ci.json` → `policies`.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Every policy
# ---------------------------------------------------------------------------
def render_policy_tables(boot: dict) -> str:
    n = boot["n_users"]
    pols = boot["policies"]
    ests = ("ht", "dim", "aipw")
    head = "| Policy | " + " | ".join(EST[e] for e in ests) + " |"
    sep = "|---|" + "---|" * len(ests)
    out = ["Incremental visits per 1,000 users at a user budget of 10%:", "", head, sep]
    for pid, p in pols.items():
        row = [_vci(p["per_user_budget"][e]["0.1"]["value_per_1000_users"]) for e in ests]
        out.append(f"| {_md_cell(p['name'])} ({pid}) | " + " | ".join(row) + " |")
    out += ["", _caption("as named per column", "1", n), ""]
    out += ["Qini (mean over u = 1%, ..., 100% of V(u) − u·V(100%)):", "", head, sep]
    for pid, p in pols.items():
        out.append(
            f"| {_md_cell(p['name'])} ({pid}) | "
            + " | ".join(_dci(p["qini"][e]) for e in ests)
            + " |"
        )
    out += ["", _caption("as named per column", "1", n), ""]
    out += [
        "Incremental visits per 1,000 paid exposures at an exposure budget of 10%:",
        "",
        head,
        sep,
    ]
    for pid, p in pols.items():
        row = [_vci(p["per_exposure_budget"][e]["0.1"]["vpe"]) for e in ests]
        out.append(f"| {_md_cell(p['name'])} ({pid}) | " + " | ".join(row) + " |")
    pop = boot["population_value_per_1000_users"]
    out += [
        "",
        _caption("as named per column", "1", n, "sets planned with ê"),
        "",
        "Everyone targeted (V(100%)), incremental visits per 1,000 users: "
        + "; ".join(f"{EST[e]} {_vci(pop[e])}" for e in ("ht", "ht_logit", "dim", "aipw"))
        + ".",
        "",
        "Source: `results/bootstrap_ci.json` (all budgets, curves and estimators, including "
        "HT-design with the logistic p̂_nv and R2(c) at r = 1).",
    ]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# R2
# ---------------------------------------------------------------------------
def render_r2(r2: dict, n: int) -> str:
    rs = list(r2["by_r"])
    out = [
        "G(10%) = VPE(τc*) − VPE(ITT*) per 1,000 paid exposures when every non-visitor counts r "
        "times (sets planned with e_r at each r, including r = 1):",
        "",
        "| r | HT-design R2(a) | HT-design R2(c) | AIPW-p̂ | DiM |",
        "|---|---|---|---|---|",
    ]
    ests = ("ht", "htc", "aipw", "dim")
    for r in rs:
        g = r2["by_r"][r]["G_tau_minus_itt"]
        out.append(f"| {r} | " + " | ".join(_dci(g[e]["0.1"]["G"]) for e in ests) + " |")
    # Rule cells in this table: the A3 cells whose sets are planned with e_r (r != 1).
    in_rule = [(e, int(r)) for e, g, r in H2_CELLS.values() if g != "be"]
    n_rule = sum(1 for r in rs for e in ests if (e, int(r)) in in_rule)
    rule_words = _and(sorted({EST[e] for e, _ in in_rule}, key=list(EST.values()).index))
    rule_rs = " and ".join(str(r) for r in sorted({r for _, r in in_rule}))
    out += [
        "",
        _caption(
            "as named per column",
            "as named per row",
            n,
            "sets planned with e_r",
            r2c="applied only in the HT-design R2(c) column",
            note=f"The {rule_words} cells at r = {rule_rs} are A3 rule cells (above); "
            + _report_only(len(rs) * len(ests) - n_rule, "the other cells are"),
        ),
        "",
        "R(10%) for the reach models, and the value of targeting everyone, at each r:",
        "",
        "| r | R(10%), ê (P4) | R(10%), ê⁻ (P4b) | V(100%) per 1,000 weighted users |",
        "|---|---|---|---|",
    ]
    for r in rs:
        b = r2["by_r"][r]
        sh = b["R_reach_share_at_primary_user_budget"]["ht"]
        pop = b["population"]["value_per_1000_users"]["ht"]
        out.append(f"| {r} | {_shci(sh['P4'])} | {_shci(sh['P4b'])} | {_vci(pop)} |")
    out += [
        "",
        _caption("HT-design R2(a)", "as named per row", n),
        "",
        "R2(b), report-only: per-exposure ranking minus T-learner ranking, both re-derived at r "
        "from the training models without refitting, at b = 10%:",
        "",
        "| r | HT-design R2(a) | HT-design R2(c) |",
        "|---|---|---|",
    ]
    for r in rs:
        g = r2["by_r"][r]["r2b"]["G_perexp_minus_T"]
        out.append(f"| {r} | {_dci(g['ht']['0.1'])} | {_dci(g['htc']['0.1'])} |")
    out += [
        "",
        _caption(
            "as named per column",
            "as named per row",
            n,
            "sets planned with e_r",
            r2c="applied only in the HT-design R2(c) column",
            note=_report_only(2 * len(rs), "All cells are"),
        ),
        "",
        "Source: `results/r2.json` → `by_r` (every budget, policy and estimator).",
    ]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# S3
# ---------------------------------------------------------------------------
def render_s3(fl: dict) -> str:
    rk = fl["rankings"]
    metrics = {"top_1": "top 1%", "top_50": "top 50%", "qini": "Qini beyond random"}
    out = [
        "| Ranking | Metric | Replicated | Published | Replicated − published | Within "
        f"±{fl['tolerance_points']} |",
        "|---|---|---|---|---|---|",
    ]
    for pid, r in rk.items():
        if "published" not in r:
            continue
        for m, label in metrics.items():
            out.append(
                f"| {_md_cell(r['published']['name'])} ({pid}) | {label} | {_vci(r[m])} | "
                f"{_v(r['published'][m])} | {r['difference_ours_minus_published'][m]:+.2f} | "
                f"{'yes' if r['within_tolerance'][m] else 'no'} |"
            )
    out += [
        "",
        f"*Estimator: Fernández-Loría et al.'s difference in means within the top u (control "
        f"count floored at 1); R2(c) not applied; r = 1; N = {fl['n_users']:,} evaluation users; "
        "these policies selected on the validation fold; values per 1,000 users.*",
        "",
        "Other rankings with the same estimator:",
        "",
        "| Ranking | Top 1% | Top 50% | Qini beyond random |",
        "|---|---|---|---|",
    ]
    for pid, r in rk.items():
        if "published" in r:
            continue
        out.append(
            f"| {_md_cell(r['name'])} ({pid}) | {_vci(r['top_1'])} | {_vci(r['top_50'])} | "
            f"{_dci(r['qini'])} |"
        )
    out += [
        "",
        f"Published values: {fl['source']}. The ±{fl['tolerance_points']} band is a planning "
        "expectation for a split grouped by feature vector, not a test; the published standard "
        "errors are those of differences from the authors' own BATE ranking, not of these values.",
        "",
        "Source: `results/replication_fl.json`.",
    ]
    return "\n".join(out)


def build_results(
    text: str,
    headline: dict,
    boot: dict,
    r2: dict,
    fl: dict,
    audit: dict,
    sim: dict,
    manifest: dict,
) -> str:
    text = fill(text, "setup", render_setup(headline, manifest))
    text = fill(text, "result0", render_result0(audit, sim))
    text = fill(text, "estimator_note", render_estimator_note(audit))
    text = fill(text, "h1", render_h1(headline))
    text = fill(text, "h2", render_h2(headline, boot))
    text = fill(text, "policy_tables", render_policy_tables(boot))
    text = fill(text, "r2", render_r2(r2, headline["set"]["rows"]))
    text = fill(text, "s3", render_s3(fl))
    return text
