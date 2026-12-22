"""README.md's generated sections, with every number traced to a results key.

Each number in a generated README section is written through ``Tracer.num`` (or the
helpers built on it): it takes the key(s) the value comes from, reads them from the loaded
results files, combines them with a named operation and formats the value with a named
format, and records the exact text it wrote. A key is ``file:path``, the file relative to
results/ and the path a ``/``-separated walk through dicts (keys) and lists (indices),
for example ``headline.json:h1/by_estimator/ht/quoted/R_10/point`` (a ``/`` inside a key is
written ``~1``, as in JSON Pointer). Text copied from a
results file (a reading, a check's name) goes through ``Tracer.text``, which records every
number inside it against that key.

``tests/test_readme_numbers.py`` re-reads every recorded key from disk, re-applies the
operation and format and compares the result with the recorded text; it also fails if a
number in a generated section has no record, or if the hand-written prose holds a number
outside the allowlist in ``PROSE_ALLOWED``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from ceu.report import fill

FORMATS: dict[str, Callable[[float], str]] = {
    "int": lambda v: f"{v:,.0f}",
    "g": lambda v: f"{v:g}",
    "dec1": lambda v: f"{v:.1f}",
    "dec2": lambda v: f"{v:.2f}",
    "sdec1": lambda v: f"{v:+.1f}",
    "sdec2": lambda v: f"{v:+.2f}",
    "pct0": lambda v: f"{100 * v:.0f}%",
    "pct0n": lambda v: f"{100 * v:.0f}",
    "pct1": lambda v: f"{100 * v:.1f}%",
    "pct1n": lambda v: f"{100 * v:.1f}",
    "spct1": lambda v: f"{100 * v:+.1f}%",
    "spct1n": lambda v: f"{100 * v:+.1f}",
    "pts2": lambda v: f"{100 * v:.2f}",
    "spts2": lambda v: f"{100 * v:+.2f}",
    "pctval1": lambda v: f"{v:.1f}%",
    "millions0": lambda v: f"{v / 1e6:.0f}",
    "minutes": lambda v: f"{v / 60:,.0f}",
    "hours1": lambda v: f"{v / 3600:.1f}",
    "sec1": lambda v: f"{v:,.1f}",
}
OPS: dict[str, Callable[[list], float]] = {
    "value": lambda vals: vals[0],
    "min": min,
    "max": max,
    "sum": sum,
    "len": lambda vals: len(vals[0]),
    "one_minus": lambda vals: 1 - vals[0],
    "maxabs": lambda vals: max(abs(v) for v in vals),
    "count": len,
}
# Numbers in text: an optional sign, digits with optional thousands separators, an optional
# decimal part and an optional percent sign; digits glued to a letter, a digit or a dot on
# the left (f6, R2, H1, P4b, 0.85's second part) are names, not numbers.
NUMBER = re.compile(r"(?<![\w.])[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
# Units that appear in generated sections without a key: per 1,000 users or exposures, the
# level of every interval, and 0 as the null value ("the CI lies above 0").
UNITS = {"1,000", "95%", "0"}
# The only numbers hand-written prose may hold: years, arXiv identifiers, the Python
# version, the license version, the hash's name, the names of Figure 1 and Results 0 to 2,
# the units above and the primary budget.
PROSE_ALLOWED = [
    r"(?<![\w.])(?:19[5-9]\d|20[0-2]\d)(?![\w.%])",
    r"(?<![\w.])\d{4}\.\d{5}(?!\d)",
    r"Python 3\.12",
    r"CC BY(?:-NC)?-SA 4\.0",
    r"SHA-256",
    r"Figure 1(?!\d)",
    r"Result [0-2](?!\d)",
    r"(?<![\w.])1,000(?![\w.])",
    r"(?<![\w.])95%",
    r"(?<![\w.])10%",
    r"(?<![\w.])0(?![\w.%])",
]


def strip_code(text: str) -> str:
    """Text without fenced code blocks, inline code spans, link targets and HTML comments."""
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`[^`\n]*`", " ", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    return re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)


def number_tokens(text: str) -> list[str]:
    return NUMBER.findall(strip_code(text))


SECTION = re.compile(r"<!-- BEGIN GENERATED: (\w+) -->\n(.*?)<!-- END GENERATED: \1 -->", re.DOTALL)


def generated_sections(text: str) -> dict[str, str]:
    """Section name -> body, for every generated section of a report."""
    return dict(SECTION.findall(text))


def untraced_numbers(text: str, sections: dict[str, tuple[str, list]]) -> dict[str, list[str]]:
    """Numbers in each generated section of ``text`` that no trace of that section wrote."""
    out = {}
    for name, body in generated_sections(text).items():
        traced = {tr.text for tr in sections[name][1]} if name in sections else set()
        bad = [tok for tok in number_tokens(body) if tok not in traced and tok not in UNITS]
        if bad:
            out[name] = bad
    return out


def prose_numbers(text: str) -> list[str]:
    """Numbers in the hand-written prose of ``text`` that the allowlist does not cover."""
    prose = strip_code(SECTION.sub(" ", text))
    for pattern in PROSE_ALLOWED:
        prose = re.sub(pattern, " ", prose)
    return NUMBER.findall(prose)


def resolve(results: dict, key: str):
    """The value at ``file:path`` in the loaded results."""
    name, _, path = key.partition(":")
    obj = results[name]
    for part in path.split("/") if path else []:
        part = part.replace("~1", "/").replace("~0", "~")
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def load_results(root: Path) -> dict:
    """Every JSON file under results/, keyed by its path relative to results/."""
    base = root / "results"
    return {str(p.relative_to(base)): json.loads(p.read_text()) for p in base.rglob("*.json")}


@dataclass(frozen=True)
class Trace:
    text: str
    keys: tuple[str, ...]
    op: str
    fmt: str


class Tracer:
    """Formats numbers from results keys and records where each one came from."""

    def __init__(self, results: dict) -> None:
        self.results = results
        self.traces: list[Trace] = []

    def get(self, key: str):
        """A raw value, for choosing words only (never printed as a number)."""
        return resolve(self.results, key)

    def has(self, key: str) -> bool:
        try:
            self.get(key)
        except (KeyError, IndexError):
            return False
        return True

    def num(self, keys: str | Iterable[str], fmt: str, op: str = "value") -> str:
        keys = (keys,) if isinstance(keys, str) else tuple(keys)
        text = FORMATS[fmt](OPS[op]([self.get(k) for k in keys]))
        self.traces.append(Trace(text, keys, op, fmt))
        return text

    def text(self, key: str) -> str:
        """A string from a results file, with every number inside it recorded."""
        s = self.get(key)
        for tok in number_tokens(s):
            self.traces.append(Trace(tok, (key,), "value", "verbatim"))
        return s

    def ci(self, key: str, fmt: str) -> str:
        return f"[{self.num(key + '/ci95/0', fmt)}, {self.num(key + '/ci95/1', fmt)}]"

    def est(self, key: str, fmt: str, ci_fmt: str) -> str:
        """``point [lo, hi]`` from a dict with ``point`` and ``ci95``."""
        return f"{self.num(key + '/point', fmt)} {self.ci(key, ci_fmt)}"

    def span(self, keys: list[str], fmt: str) -> str:
        lo, hi = self.num(keys, fmt, "min"), self.num(keys, fmt, "max")
        return lo if lo == hi else f"{lo} to {hi}"


# ---------------------------------------------------------------------------------------
# Sections


def render_title(t: Tracer) -> str:
    return "# Who actually sees the ad?"


def _budget(t: Tracer) -> str:
    return t.num("headline.json:h1/budget", "pct0")


H1Q = "headline.json:h1/by_estimator/ht/quoted"


def render_summary(t: Tracer) -> str:
    """The README's opening, in plain words for a reader who does not work in the field."""
    if t.get(H1Q + "/R_10/point") >= 0.5:
        finding = (
            "On that data, I found that the best uplift model mostly finds the people who will "
            "see the ad, rather than the people it persuades."
        )
    else:
        finding = (
            "On that data, I found that predicting who will see the ad explains only part of "
            "the best uplift model's gain."
        )
    return (
        "Uplift models are meant to target ads at the people an ad will persuade, by "
        "predicting how many extra site visits the ad will cause for each person. Criteo's "
        "public data from randomized ad tests covers "
        f"{t.num('contract.json:counts/rows', 'millions0')} million users, and in the released "
        "file only "
        f"{t.num('contract.json:derived_released_file/exposure_rate_treated_pct', 'pctval1')} of "
        f"the people assigned to see ads were actually shown one. {finding} Before modeling, I "
        "audited the data and found that a correction several public analyses apply to the "
        "ad's measured effect may be removing real effect."
    )


def render_findings(t: Tracer) -> str:
    """The README's "What I found": one plain takeaway per bullet, each number traced."""
    reach = (
        "A model that only predicts who will be shown an ad gets about "
        f"{t.num(H1Q + '/R_10/point', 'pct0')} of the best uplift model's gain over random "
        f"targeting, when the top {_budget(t)} of users are targeted."
    )
    h2_words = {
        "robust": "gave a gain over the usual ranking that held up across estimation methods "
        "and sampling rates",
        "null": "showed no detectable gain over the usual ranking",
        "depends_on_r": "gave a gain over the usual ranking whose sign depends on the sampling "
        "rate Criteo did not publish",
        "not_robust": "gave no gain over the usual ranking that held up across estimation methods",
    }[t.get("headline.json:h2/decision/reading")]
    per_exposure = (
        "When an advertiser pays for each ad shown, I tested ranking people by extra visits "
        f"per ad shown instead of extra visits per person. It {h2_words}."
    )
    est = f"{EFF}/estimates"
    dim, adjusted = f"{est}/dim/rel", f"{est}/aipw_phat/rel"
    lowered = t.get(adjusted) < t.get(dim)
    correction = (
        'Several public analyses "correct" the ad\'s lift for an imbalance between the ad and '
        "no-ad groups; on the full file, that kind of adjustment "
        f"{'lowers' if lowered else 'moves'} it from about {t.num(dim, 'pct0')} to "
        f"{t.num(adjusted, 'pct1')}. But Criteo subsampled the file for privacy without saying "
        "how. If it mostly dropped people who didn't visit (my working assumption, which the "
        "file can't confirm), the ad's own effect shows up as imbalance"
        + (", and correcting for it removes real effect." if lowered else ".")
    )
    quoted = f"{EFF}/F/quoted/reading"
    _, r1_keys, true_keys = _sim_r1_shares(t)
    undercut = all(t.get(k) < 0 for k in r1_keys) and min(t.get(k) for k in true_keys) >= 1
    if t.get(quoted).startswith("near 0%: the imbalance is real") and undercut:
        rule = (
            "The reading rule I fixed in advance calls the imbalance real, but in simulated "
            "releases with a known answer, it would have said the same even when the imbalance "
            "came from the sampling."
        )
    else:
        rule = (
            f'The reading rule I fixed in advance reads it as "{t.text(quoted)}"; RESULTS.md '
            "sets that reading beside the release simulation."
        )
    within, diffs = _replication(t)
    n, gap = t.num(diffs, "int", op="count"), t.num(diffs, "dec2", op="maxabs")
    replication = (
        "As a check on the pipeline, I reproduced a published targeting benchmark on the same "
        + (
            f"data: all {n} values I compared came within {gap} extra visits per 1,000 users of "
            "the published ones."
            if within
            else f"data: of the {n} values I compared, not all came within the tolerance I "
            f"planned; the largest difference was {gap} extra visits per 1,000 users."
        )
    )
    bullets = [
        reach,
        per_exposure,
        correction,
        "Whether the imbalance is real or comes from the sampling depends on a sampling rate "
        f"Criteo didn't publish. {rule}",
        replication,
    ]
    return "\n".join(f"- {b}" for b in bullets)


EFF = "audit.json:effects"


def _cells(t: Tracer, grid: str) -> tuple[str, list[dict]]:
    base = "pipeline_sim.json:cells" if grid == "main" else "pipeline_sim.json:unequal_arms/cells"
    return base, t.get(base)


Q_GROUPS = [
    ("le10", lambda q: q <= 0.1),
    ("q30", lambda q: q == 0.3),
    ("q100", lambda q: q == 1),
]


def _bias_keys(base: str, cells: list[dict], est: str, keep) -> list[str]:
    return [
        f"{base}/{i}/fitted/bias_vs_truth/{est}/bias_pts"
        for i, c in enumerate(cells)
        if keep(c["q"])
    ]


def _sim_table(t: Tracer) -> list[str]:
    main_base, main = _cells(t, "main")
    sec_base, sec = _cells(t, "second")
    qk = {
        g: [f"{main_base}/{i}/q" for i, c in enumerate(main) if keep(c["q"])]
        for g, keep in Q_GROUPS
    }
    heads = {
        "le10": f"at most {t.num(qk['le10'], 'pct0', 'max')} of non-visitors kept",
        "q30": f"{t.num(qk['q30'], 'pct0', 'max')} kept",
        "q100": "none dropped",
    }
    cols = [("Main grid", main_base, main), ("Second calibration", sec_base, sec)]
    header = "| Estimator | " + " | ".join(
        f"{name}: {heads[g]}" for name, _, _ in cols for g, _ in Q_GROUPS
    )
    lines = [header + " |", "|---" * (1 + 2 * len(Q_GROUPS)) + "|"]
    for est, label in [("ht_lgb", "HT-design (primary)"), ("dim", "DiM"), ("aipw_phat", "AIPW-p̂")]:
        row = [
            t.span(_bias_keys(base, cells, est, keep), "sdec1")
            for _, base, cells in cols
            for _, keep in Q_GROUPS
        ]
        lines.append(f"| {label} | " + " | ".join(row) + " |")
    return lines


def _closer_everywhere(t: Tracer) -> bool:
    """Is HT-design's fitted bias smaller in size than DiM's in every cell of both grids?"""
    for grid in ("main", "second"):
        _, cells = _cells(t, grid)
        for c in cells:
            b = c["fitted"]["bias_vs_truth"]
            if abs(b["ht_lgb"]["bias_pts"]) >= abs(b["dim"]["bias_pts"]):
                return False
    return True


def _sim_r1_shares(t: Tracer) -> tuple[list[str], list[str], list[str]]:
    """Main-grid cells that kept at most 30% of non-visitors: the keys of their shares kept,
    and of every release's footprint share at r = 1 and its true footprint share."""
    main_base, main = _cells(t, "main")
    sub = [(i, c) for i, c in enumerate(main) if c["q"] <= 0.3]
    q_keys = [f"{main_base}/{i}/q" for i, _ in sub]
    r1_keys = [
        f"{main_base}/{i}/fitted/F/ht_lgb_r1/per_rep/{j}"
        for i, c in sub
        for j in range(len(c["fitted"]["F"]["ht_lgb_r1"]["per_rep"]))
    ]
    true_keys = [
        f"{main_base}/{i}/fitted/F/true/per_rep/{j}"
        for i, c in sub
        for j in range(len(c["fitted"]["F"]["true"]["per_rep"]))
    ]
    return q_keys, r1_keys, true_keys


def render_result0(t: Tracer) -> str:
    est = f"{EFF}/estimates"
    lift = {
        k: t.num(f"{est}/{k}/rel", "spct1") + " " + _lift_ci(t, k)
        for k in ("ht_lgb", "dim", "aipw_phat")
    }
    pd = f"{EFF}/paired_differences"
    lines = [
        "| Relative visit lift, released file | HT-design (primary) | DiM | AIPW-p̂ |",
        "|---|---|---|---|",
        f"| Estimate, 95% CI | {lift['ht_lgb']} | {lift['dim']} | {lift['aipw_phat']} |",
        "| HT-design minus this estimator, points | | "
        f"{t.est(pd + '/ht_lgb_minus_dim_rel', 'spts2', 'spts2')} | "
        f"{t.est(pd + '/ht_lgb_minus_aipw_phat_rel', 'spts2', 'spts2')} |",
        "",
    ]
    fv = f"{EFF}/F/versions"
    r = {k: t.num(f"headline.json:h2/cells/ht_r{k}/r", "int") for k in (1, 5, 20)}
    q = f"{EFF}/F/quoted"
    reading = t.text(q + "/reading")
    main_base, main = _cells(t, "main")
    q30_keys, r1_keys, true_keys = _sim_r1_shares(t)
    all_negative = all(t.get(k) < 0 for k in r1_keys)
    q30 = t.num(q30_keys, "pct0", "max")
    sim_words = (
        f"in the release simulation below (main grid) it was negative in every release that "
        f"kept at most {q30} of non-visitors ({t.span(r1_keys, 'pct1')}) while the true share "
        f"was {t.span(true_keys, 'pct1')}"
        if all_negative
        else f"in the release simulation below (main grid) it was {t.span(r1_keys, 'pct1')} in "
        f"the releases that kept at most {q30} of non-visitors while the true share was "
        f"{t.span(true_keys, 'pct1')}"
    )
    lines += [
        "Covariate adjustment lowers the lift by "
        f"{t.est(pd + '/dim_minus_aipw_phat_rel', 'pts2', 'pts2')} points from the difference in "
        "means. How much of that drop is the sampling footprint of the ad's own effect (the "
        "footprint share) depends on how many non-visitors Criteo kept, which it did not "
        f"publish. With the primary LightGBM propensity the share is {_f(t, fv + '/ht_lgb')} for "
        f"plain HT-design, {_f(t, fv + '/ht_lgb_r20')} if 1 in {r[20]} non-visitors was kept "
        f"(r = {r[20]}), {_f(t, fv + '/ht_lgb_r5')} if 1 in {r[5]} was kept (r = {r[5]}), and "
        f"{_f(t, fv + '/ht_lgb_r1')} if none was dropped (r = {r[1]}), although Criteo says the "
        "labels were negatively sampled.",
        "",
        "The pre-registered quote is the smallest version among the propensity models that "
        f"pass the balance check: {_f(t, q)} (logistic propensity, r = {r[1]}), which the "
        f'pre-registered reading rule (A2.4) reads as "{reading}". That reading does not settle the question. The r = {r[1]} '
        f"version assumes that no non-visitor was dropped, and {sim_words}. The "
        "pre-registration's fallback for real confounding also expects HT-design and AIPW-p̂ "
        f"to agree, and they differ by {t.est(pd + '/ht_lgb_minus_aipw_phat_rel', 'pts2', 'pts2')} "
        "points.",
        "",
    ]
    k_keys = [f"{main_base}/{i}/K" for i in range(len(main))]
    reps = [f"{main_base}/{i}/reps" for i in range(len(main))]
    lines += [
        "Bias of each estimator's relative lift, in points, in a simulation of Criteo's "
        "documented release pipeline with a known lift: "
        f"{t.num(k_keys, 'int', 'min')} or {t.num(k_keys, 'int', 'max')} pooled tests, "
        "negative sampling of non-visitors, then re-balancing to the released treated share; "
        "calibrated to the released file's rates. Each entry is the range, over the grid's "
        "cells in that column, of the mean bias over "
        f"{t.span(reps, 'int')} simulated releases per cell, with nuisance models fitted as on "
        "the file. The second calibration gives one feature a design-level imbalance among "
        "non-visitors as strong as the file's strongest.",
        "",
        *_sim_table(t),
        "",
    ]
    sampled = [
        k
        for grid in ("main", "second")
        for k in _bias_keys(_cells(t, grid)[0], _cells(t, grid)[1], "aipw_phat", lambda q: q < 1)
    ]
    aipw_low = all(t.get(k) < 0 for k in sampled)
    gaps = [
        f"{base}/{i}/fitted/dim_minus_aipw_phat_pts/per_rep/{j}"
        for base, cells in (_cells(t, "main"), _cells(t, "second"))
        for i, c in enumerate(cells)
        if c["q"] < 1
        for j in range(len(c["fitted"]["dim_minus_aipw_phat_pts"]["per_rep"]))
    ]
    closer = (
        "HT-design was closer to the truth than DiM in every cell."
        if _closer_everywhere(t)
        else "HT-design was not closer to the truth than DiM in every cell, so the simulation "
        "does not show that HT-design beats DiM on the released file; the file's HT-design "
        "minus DiM difference is a measured difference, not a bias removed."
    )
    lines.append(
        (
            "Covariate adjustment (AIPW-p̂) was biased low in every cell where non-visitors were "
            "subsampled, in both designs. "
            if aipw_low
            else "Covariate adjustment (AIPW-p̂) was not biased low in every cell where "
            "non-visitors were subsampled. "
        )
        + closer
        + " Neither design reproduces the file's gap between DiM and AIPW-p̂: at most "
        f"{t.num(gaps, 'dec2', 'max')} points in any simulated release, against "
        f"{t.num(pd + '/dim_minus_aipw_phat_rel/point', 'pts2')} on the file."
    )
    return (
        "\n".join(lines)
        + "\n\nSource: `results/audit.json` → `effects`; `results/pipeline_sim.json`."
    )


def _lift_ci(t: Tracer, k: str) -> str:
    key = f"{EFF}/estimates/{k}/rel_ci95"
    return f"[{t.num(key + '/0', 'spct1n')}, {t.num(key + '/1', 'spct1n')}]"


def _f(t: Tracer, key: str) -> str:
    return f"{t.num(key + '/point', 'pct1')} {t.ci(key, 'pct1n')}"


H1 = "headline.json:h1"
H1_ROWS = [("R_10", "P4b"), ("R_Q", "P4b"), ("R_10", "P4"), ("R_Q", "P4")]
REACH = {"P4": "ê (all treated users)", "P4b": "ê⁻ (treated non-visitors only)"}


def render_h1(t: Tracer) -> str:
    u = _budget(t)
    readout = {"R_10": f"R({u})", "R_Q": "R_Q, whole curve"}
    quoted = {rd: t.get(f"{H1Q}/{rd}/quoted") for rd in ("R_10", "R_Q")}
    lines = [
        "| Share of the uplift model's gain reproduced by reach | Reach model | "
        "HT-design (primary) | DiM | AIPW-p̂ | Label |",
        "|---|---|---|---|---|---|",
    ]
    for rd, m in H1_ROWS:
        cells = [
            t.est(f"{H1}/by_estimator/{e}/{rd}/{m}/share", "pct1", "pct1n")
            for e in ("ht", "dim", "aipw")
        ]
        tag = " (quoted)" if quoted[rd] == m else ""
        lines.append(
            f"| {readout[rd]}{tag} | {REACH[m]} | "
            + " | ".join(cells)
            + f" | {t.get(f'{H1}/robustness/{rd}/{m}/label')} |"
        )
    diff = f"{H1}/by_estimator/dim/R_10/P4b/paired_difference_reach_minus_itt"
    lines += [
        "",
        "The best uplift model (ITT*, chosen on the validation fold) is the DR-learner. The "
        "reach models are LightGBM classifiers trained only on exposure labels; ê⁻ sees only "
        "treated users who did not visit, so a visit cannot shape its label, and the headline "
        "quotes the smaller of the two. In every row the share lies above 0 under all three "
        "estimators: a model that only knows who gets shown ads captures most of the uplift "
        "model's value. Whether reach falls short of the uplift model at all is not robust: "
        f"under DiM the {readout['R_10']} share with ê⁻ is "
        f"{t.est(f'{H1}/by_estimator/dim/R_10/P4b/share', 'pct1', 'pct1n')} and the paired "
        f"difference reach − ITT* is {t.est(diff, 'sdec2', 'sdec2')} incremental visits per "
        "1,000 users.",
        "",
        "Source: `results/headline.json` → `h1`.",
    ]
    return "\n".join(lines)


H2 = "headline.json:h2"


R6 = "robustness/r6_split_seed"


def render_h2(t: Tracer) -> str:
    b = t.num(f"{H2}/budget", "pct0")
    cols = [("ht_r1", "HT-design (primary)"), ("dim_r1", "DiM"), ("aipw_r1", "AIPW-p̂")]
    lines = [
        f"| Incremental visits per 1,000 paid exposures, {b} exposure budget | "
        + " | ".join(n for _, n in cols)
        + " |",
        "|---|---|---|---|",
    ]
    for key, label in [
        ("vpe_tau_star", "Ranking by incremental visits per exposure (τc*)"),
        ("vpe_itt_star", "Ranking by uplift (ITT*)"),
    ]:
        lines.append(
            f"| {label} | "
            + " | ".join(t.est(f"{H2}/cells/{c}/{key}", "dec2", "dec2") for c, _ in cols)
            + " |"
        )
    lines.append(
        f"| Difference G({b}) | "
        + " | ".join(f"**{t.est(f'{H2}/cells/{c}/G', 'sdec2', 'sdec2')}**" for c, _ in cols)
        + " |"
    )
    dec = f"{H2}/decision"
    reading = t.get(dec + "/reading")
    r = {k: t.num(f"{H2}/cells/ht_r{k}/r", "int") for k in (1, 5, 20)}
    words = {
        "robust": "robust",
        "null": "null",
        "depends_on_r": "depends on the unknown sampling rate",
        "not_robust": "not robust",
    }[reading]
    signs = t.get(dec + "/cells_ci_sign")
    above = [c for c, s in signs.items() if s > 0]
    fail_are_zero = set(t.get(dec + "/failing_cells")) == {c for c, s in signs.items() if s == 0}
    by_r = t.get(dec + "/ht_r2a_point_by_r")
    all_neg = all(v < 0 for v in by_r.values())
    lines += [
        "",
        f"Reading under the pre-registered rule (Amendment 1, A3): **{words}**. "
        f"{t.num(dec + '/failing_cells', 'int', 'len')} of the "
        f"{t.num(f'{H2}/cells', 'int', 'len')} rule cells (HT-design, its R2(c) correction and "
        f"AIPW-p̂, each at r = {r[1]}, {r[5]} and {r[20]}, and DiM at r = {r[1]}) "
        + ("include 0; " if fail_are_zero else "fail the rule; ")
        + (
            f"DiM at r = {r[1]} is the only cell whose CI excludes 0, and it lies above 0. "
            if above == ["dim_r1"]
            else ""
        )
        + (
            "The HT-design point estimate is negative at every assumed sampling rate, so its "
            "sign never changes with the rate. "
            if all_neg
            else ""
        )
        + "The DiM cell lies above 0 because of ITT*'s set, which is small ("
        f"{t.num(f'{H2}/primary/sets_detail_ht/P8/share_of_users/point', 'pct1')} of users) and "
        "highly reached ("
        f"{t.num(R1_SETS + '/itt_star/exposure_rate_treated', 'pct1')} of its treated users "
        "were shown an ad, against "
        f"{t.num(R1_SETS + '/all_users/exposure_rate_treated', 'pct1')} of all treated "
        "evaluation users): on it plain HT-design reads "
        f"{t.num(f'{H2}/cells/ht_r1/vpe_itt_star/point', 'dec2')} incremental visits per 1,000 "
        f"paid exposures, while DiM ({t.num(f'{H2}/cells/dim_r1/vpe_itt_star/point', 'dec2')}), "
        f"AIPW-p̂ ({t.num(f'{H2}/cells/aipw_r1/vpe_itt_star/point', 'dec2')}) and HT-design "
        f"corrected for its odds factor at r = {r[1]} "
        f"({t.num(f'{H2}/cells/htc_r1/vpe_itt_star/point', 'dec2')}) sit close together. "
        "Plain HT-design weights every user by the non-visitor propensity, which on that set "
        f"(mean {t.num(R1_SETS + '/itt_star/mean_p_nv_clipped_visitors', 'dec2')} over its "
        "visitors) lies below the share of users treated "
        f"({t.num(R1_SETS + '/itt_star/treated_share', 'pct1')}). The correction multiplies "
        "each user's propensity odds by (1 − μ̂0)/(1 − μ̂1), and since HT-design's sums run "
        "over visitors only, what counts is that factor averaged over visitors: "
        f"{t.num(R1_SETS + '/itt_star/r2c_r1_factor_mean_treated_visitors', 'dec2')} over the "
        "set's treated visitors, against "
        f"{t.num(R1_SETS + '/tau_star/r2c_r1_factor_mean_treated_visitors', 'dec2')} on τc*'s "
        f"set and {t.num(R1_SETS + '/all_users/r2c_r1_factor_mean_treated_visitors', 'dec2')} "
        "over all users. Because it exceeds 1 on τc*'s set too, the correction also lowers its "
        f"value ({t.num(f'{H2}/cells/ht_r1/vpe_tau_star/point', 'dec2')} to "
        f"{t.num(f'{H2}/cells/htc_r1/vpe_tau_star/point', 'dec2')}). Which value is right "
        "depends on the sampling rate Criteo withheld (RESULTS.md, H2 and R1).",
        "",
        "G(10%) also moves with the split (R6: the same learners refit on two more split "
        "seeds, each with its own evaluation set). Under HT-design it is "
        + " and ".join(t.est(f"{R6}{i}.json:estimates/ht/h2/g10", "sdec2", "sdec2") for i in (1, 2))
        + ", and under DiM "
        + " and ".join(
            t.est(f"{R6}{i}.json:estimates/dim/h2/g10", "sdec2", "sdec2") for i in (1, 2)
        )
        + f", against {t.num(f'{H2}/cells/ht_r1/G/point', 'sdec2')} and "
        f"{t.num(f'{H2}/cells/dim_r1/G/point', 'sdec2')} on the main split. The bootstrap "
        "intervals hold the fitted models and the split fixed, so they leave this variation "
        "out.",
        "",
        "Source: `results/headline.json` → `h2`.",
    ]
    return "\n".join(lines)


def render_data(t: Tracer) -> str:
    rows = t.num("contract.json:counts/rows", "int")
    ts = "contract.json:derived_released_file/treated_share"
    return (
        f"Criteo's public incrementality dataset (Criteo Uplift Prediction Dataset v2.1) has "
        f"{rows} users from randomized advertising tests: {t.num(ts, 'pct0')} were assigned to "
        f"receive ads and {t.num(ts, 'pct0', 'one_minus')} were held out, and only "
        f"{t.num('contract.json:derived_released_file/exposure_rate_treated_pct', 'pctval1')} of "
        "the users assigned to ads were shown one (a released-file value: absolute rates depend "
        "on a sampling rate Criteo did not publish; see [`DATA.md`](DATA.md)). Source: "
        "`results/contract.json`."
    )


def render_box(t: Tracer) -> str:
    box = "audit.json:s1/sampling_rate_box/rows"
    rows = t.get(box)
    lines = [
        "| Share of non-visitors kept, q | Relative visit lift | Wald effect on the exposed "
        "| Naive gap / Wald |",
        "|---|---|---|---|",
    ]
    for i, row in enumerate(rows):
        k = f"{box}/{i}"
        tag = " (as released)" if row["q_share_of_nonvisitors_kept"] == 1 else ""
        lines.append(
            f"| {t.num(k + '/q_share_of_nonvisitors_kept', 'g')}{tag} "
            f"| {t.num(k + '/rel_lift', 'pct1')} | {t.num(k + '/wald', 'pts2')} pp "
            f"| {t.num(k + '/naive_over_wald', 'dec2')} |"
        )
    lines += [
        "",
        f"Source: `results/audit.json` → `s1.sampling_rate_box`. {t.text(box[:-5] + '/label')}",
    ]
    return "\n".join(lines)


def render_method_facts(t: Tracer) -> str:
    s = "splits.json:rows"
    return (
        f"Models are fit on {t.num(s + '/fit', 'int')} users, stop early and are selected on a "
        f"validation fold of {t.num(s + '/val', 'int')} users, and are evaluated once on "
        f"{t.num(s + '/eval', 'int')} held-out users "
        f"({t.num('splits.json:eval_controls', 'int')} of them controls); the split is "
        "grouped by exact feature vector, so identical users never straddle it. Intervals come "
        "from a paired Poisson bootstrap over evaluation users with "
        f"{t.num('headline.json:bootstrap/replicates', 'int')} replicates, the same draw for "
        "every policy and estimator. Source: `results/splits.json`, `results/headline.json`."
    )


SUMMARY = "robustness/summary.json"
CONCLUSION_SHORT = {
    "h1_P4b_R10": "H1, ê⁻, R({u})",
    "h1_P4_R10": "H1, ê, R({u})",
    "h1_P4b_RQ": "H1, ê⁻, R_Q",
    "h1_P4_RQ": "H1, ê, R_Q",
    "h2_G10": "H2, G({u})",
}


def render_robustness(t: Tracer) -> str:
    u = _budget(t)
    rows = t.get(f"{SUMMARY}:rows")
    cols = t.get(f"{SUMMARY}:columns")
    head = [CONCLUSION_SHORT[r["id"]].format(u=u) for r in rows]
    lines = ["| Check | " + " | ".join(head) + " |", "|---" * (1 + len(rows)) + "|"]
    for j, _ in enumerate(cols):
        name = t.text(f"{SUMMARY}:columns/{j}")
        cells = []
        for r in rows:
            h = r["cells"].get(name, {}).get("holds")
            cells.append("n/a" if h is None else ("holds" if h else "**differs**"))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append(
        "| Holds under every check | "
        + " | ".join(
            ("yes" if r["holds_everywhere"] else "no")
            + f" ({t.num(f'{SUMMARY}:rows/{i}/checks_holding', 'int')} of "
            f"{t.num(f'{SUMMARY}:rows/{i}/checks_applicable', 'int')})"
            for i, r in enumerate(rows)
        )
        + " |"
    )
    r9 = f"{SUMMARY}:info/R9_correct_sign_counts"
    c = {e: f"{r9}/{e}" for e in ("ht", "htc", "dim", "adjusted")}
    lines += [
        "",
        "A check holds when every 95% CI it reports has the same sign class (above 0, "
        "includes 0, below 0) as the primary HT-design estimate; for H1 that is the share and "
        "the paired difference reach − ITT*, for H2 the gain G. R4 (both reach models) runs "
        "through every H1 row.",
        "",
        "R9 asks the release simulation, at exact expectations, whether each estimator gets the "
        "sign of a known policy difference right. ITT ranking minus reach ranking: HT-design "
        f"{t.num(c['ht'] + '/h1', 'int')} of {t.num(c['ht'] + '/cells', 'int')} cells, R2(c) "
        f"{t.num(c['htc'] + '/h1', 'int')}, AIPW with the true nuisances "
        f"{t.num(c['adjusted'] + '/h1', 'int')}, DiM "
        f"{t.num(c['dim'] + '/h1', 'int')}. G with every non-visitor weighted as released: "
        f"HT-design {t.num(c['ht'] + '/h2_r1', 'int')}, R2(c) {t.num(c['htc'] + '/h2_r1', 'int')}, "
        f"AIPW {t.num(c['adjusted'] + '/h2_r1', 'int')}, DiM {t.num(c['dim'] + '/h2_r1', 'int')}; "
        "with non-visitors weighted by the true inverse sampling rate: HT-design "
        f"{t.num(c['ht'] + '/h2_true_r', 'int')}, R2(c) {t.num(c['htc'] + '/h2_true_r', 'int')}, "
        f"AIPW {t.num(c['adjusted'] + '/h2_true_r', 'int')}, DiM "
        f"{t.num(c['dim'] + '/h2_true_r', 'int')}. R8 (mixed cost, report-only) and R10 (the "
        f"replication of Fernández-Loría et al.: {_r10_words(t)}) are in RESULTS.md.",
        "",
        "Source: `results/robustness/summary.json` (table: `summary.md`).",
    ]
    return "\n".join(lines)


R1_SETS = "robustness/r1_estimators.json:set_composition"


def _replication(t: Tracer) -> tuple[bool, list[str]]:
    """Whether every value compared with Fernández-Loría et al.'s table lies within the
    planned tolerance, and the keys of the differences (ours minus published)."""
    rankings = t.get("replication_fl.json:rankings")
    compared = [
        (name, metric)
        for name, r in rankings.items()
        if "within_tolerance" in r
        for metric in r["within_tolerance"]
    ]
    within = all(rankings[n]["within_tolerance"][m] for n, m in compared)
    diffs = [
        f"replication_fl.json:rankings/{n}/difference_ours_minus_published/{m}" for n, m in compared
    ]
    return within, diffs


def _r10_words(t: Tracer) -> str:
    within, diffs = _replication(t)
    words = (
        f"all {t.num(diffs, 'int', op='count')} compared values"
        if within
        else "not every compared value"
    )
    return (
        f"{words} within the planned {t.num('replication_fl.json:tolerance_points', 'g')} "
        "incremental visits per 1,000 users of the published table, largest difference "
        f"{t.num(diffs, 'dec2', op='maxabs')}"
    )


REPRO = "reproduction.json"
STATUS_WORDS = {
    "differs": "differ in some value",
    "missing in clone": "are missing in the clone",
    "missing in repository": "are missing in this repository",
}
# Statuses of a compared results file that mean "reproduced": identical, or differing only in
# runtime fields, or only in those and in the recorded SHA-256 of a file that itself differs
# only in runtime fields (scripts/compare_fresh_run.py).
OK_STATUSES = ("identical", "runtime fields only", "runtime fields and file hashes only")


def _key(name: str) -> str:
    """A file name as one step of a results key (``/`` written ``~1``, as in JSON Pointer)."""
    return name.replace("~", "~0").replace("/", "~1")


def _names(names: list[str]) -> str:
    """``a``, ``a and b`` or ``a, b and c``, each name in a code span unless it is a report."""
    shown = [n if n.endswith(".md") and "/" not in n else f"`{n}`" for n in names]
    return shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]


def _reproduce_runtime(t: Tracer) -> str:
    rt = f"{REPRO}:runtime"
    per = t.get(rt + "/per_target")
    hw = rt + "/hardware"
    total = rt + "/total_seconds"
    complete = t.get(rt + "/completed")
    seconds = ", ".join(
        f"`{r['target']}` {t.num(f'{rt}/per_target/{i}/seconds', 'sec1')}"
        for i, r in enumerate(per)
    )
    loads = [
        f"{rt}/per_target/{i}/{end}/0"
        for i, r in enumerate(per)
        for end in ("load_average_start", "load_average_end")
        if end in r
    ]
    load_words = (
        f": the one-minute load average, read when each target started and ended, ranged from "
        f"{t.num(loads, 'dec1', 'min')} to {t.num(loads, 'dec1', 'max')}, while this run's "
        f"compute libraries were capped at {t.num(hw + '/thread_cap', 'int')} threads"
        if loads
        else ""
    )
    return (
        f"On a fresh clone of this repository at commit `{t.get(REPRO + ':clone_head')[:7]}`, "
        "every target of `make all` ran in order from an empty `data/` directory "
        + ("and finished" if complete else "(the run did not complete)")
        + f": {t.num(total, 'sec1')} seconds of wall-clock time "
        f"({t.num(total, 'minutes')} min, {t.num(total, 'hours1')} hours) on an "
        f"{t.text(hw + '/cpu')} laptop with {t.num(hw + '/logical_cpus', 'int')} cores and "
        f"{t.num(hw + '/memory_gb', 'int')} GB of memory, capped at "
        f"{t.num(hw + '/thread_cap', 'int')} threads. Seconds per target: {seconds}. Another "
        f"long job shared the laptop during the run, so these times include contention"
        f"{load_words}. The largest size of `data/` after a target was "
        f"{t.num(rt + '/largest_data_gb_after_a_target', 'dec1')} GB."
    )


def _reproduce_files(t: Tracer) -> str:
    summ = f"{REPRO}:json_summary"
    counts = t.get(summ)
    other = [k for k in counts if k != "files_compared" and k not in OK_STATUSES]
    ok_keys = [f"{summ}/{k}" for k in OK_STATUSES if k in counts]
    runtime_words = "times, durations, commit hashes and run logs"
    if other:
        return (
            f"Of the fresh run's {t.num(summ + '/files_compared', 'int')} results files, "
            f"{t.num(ok_keys, 'int', 'sum')} were identical or differed only in runtime fields "
            f"({runtime_words}); "
            + ", ".join(f"{t.num(f'{summ}/{k}', 'int')} {STATUS_WORDS.get(k, k)}" for k in other)
            + ". Each difference is listed in `results/reproduction.json` → `json_files` and "
            "explained in `docs/decisions.md` (the fresh-clone comparison)."
        )
    hashed = t.get(REPRO + ":hashed_files") if t.has(REPRO + ":hashed_files") else []
    words = {
        "identical": "identical",
        "runtime fields only": f"differing only in runtime fields ({runtime_words})",
        "runtime fields and file hashes only": "differing only in runtime fields and in the "
        f"file hash they record for {_names(hashed) if hashed else 'another file'}, "
        + ("a file" if len(hashed) == 1 else "files")
        + " whose own differences are runtime fields only",
    }
    parts = [f"{t.num(f'{summ}/{k}', 'int')} {words[k]}" for k in OK_STATUSES if k in counts]
    listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return (
        f"All {t.num(summ + '/files_compared', 'int')} results files of the fresh run matched "
        f"this repository's as committed at that commit: {listed}."
    )


def _reproduce_reports(t: Tracer) -> str:
    base = f"{REPRO}:text_files"
    txt = t.get(base)
    same = [n for n, v in txt.items() if v["identical"]]
    parts = [f"{_names(same)} {'were' if len(same) > 1 else 'was'} identical"] if same else []
    for n, v in txt.items():
        if v["identical"]:
            continue
        k = f"{base}/{_key(n)}/lines_differing"
        n_lines = len(v["lines_differing"])
        numbers = (
            "with the same numbers apart from recorded times and hashes"
            if v["lines_with_other_numbers_differing"] == 0
            else f"{t.num(f'{base}/{_key(n)}/lines_with_other_numbers_differing', 'int')} of "
            "them in other numbers too"
        )
        parts.append(
            f"{_names([n])} differed in {t.num(k, 'int', 'len')} "
            f"{'line' if n_lines == 1 else 'lines'}, {numbers}"
        )
    return (
        "Against the versions committed at that commit, the regenerated "
        + ("; ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0])
        + "."
    )


def _reproduce_later(t: Tracer) -> str:
    base = f"{REPRO}:changed_after_clone/files"
    files = t.get(base)
    changed = [n for n, s in files.items() if s != "runtime fields only"]
    if not changed:
        return (
            "No results value changed in this repository after that commit, so the comparison "
            "covers the current results."
        )
    return (
        f"After that commit, {t.num([f'{base}/{_key(n)}' for n in changed], 'int', 'count')} "
        f"results {'file' if len(changed) == 1 else 'files'} changed in value in this repository "
        f"({_names(changed)}); they were re-run from committed code here, not on the clone, and "
        "the commits are listed in `docs/decisions.md`."
    )


def render_reproduce(t: Tracer) -> str:
    if REPRO not in t.results:
        return (
            "The timing run of `make all` on a fresh clone has not been recorded yet "
            "(`results/reproduction.json`)."
        )
    lines = [_reproduce_runtime(t), "", _reproduce_files(t)]
    if t.has(f"{REPRO}:text_files"):
        lines[-1] += " " + _reproduce_reports(t)
    if t.has(f"{REPRO}:changed_after_clone/files"):
        lines[-1] += " " + _reproduce_later(t)
    lines += ["", "Source: `results/reproduction.json`."]
    return "\n".join(lines)


BCI = "bootstrap_ci.json:policies"


def render_demo(t: Tracer) -> str:
    """Why the planner offers four estimators: the rankings whose value depends most on it."""
    b = t.get(f"{H2}/budget")
    pols = ("P1", "P3")
    ht = [f"{BCI}/{p}/per_exposure_budget/ht/{b:g}/vpe/point" for p in pols]
    alt = [
        f"{BCI}/{p}/per_exposure_budget/{e}/{b:g}/vpe/point"
        for p in pols
        for e in ("dim", "aipw", "htc")
    ]
    return (
        "The planner shows HT-design by default and can switch to DiM, AIPW-p̂ or HT-design "
        "R2(c); it marks a recommendation as estimator-sensitive when, under another "
        "estimator, the recommended ranking's 95% interval for incremental visits per 1,000 "
        "users lies wholly below another ranking's point estimate at the chosen budget. That "
        "matters most for rankings that pick few, highly "
        f"reached users: at r = {t.num(f'{H2}/cells/ht_r1/r', 'int')} and a "
        f"{t.num(f'{H2}/budget', 'pct0')} exposure budget, HT-design puts the baseline and "
        f"response rankings at {t.num(ht[0], 'dec2')} and {t.num(ht[1], 'dec2')} incremental "
        "visits per 1,000 paid exposures, while DiM, AIPW-p̂ and R2(c) put them at "
        f"{t.span(alt, 'dec2')}. Source: `results/bootstrap_ci.json`."
    )


COV = "test_coverage.json"


def render_tests(t: Tracer) -> str:
    if not {"all", "fast"} <= set(t.results.get(COV, {}).get("runs", {})):
        return "Test counts and coverage have not been recorded yet (`results/test_coverage.json`)."
    runs = f"{COV}:runs"
    full, fast = f"{runs}/all", f"{runs}/fast"
    by = f"{full}/test_outcomes_by_marker"
    other = [k for k, v in t.get(full + "/test_outcomes").items() if v and k != "passed"]
    if other:
        lead = (
            f"Under the full suite {t.num(full + '/test_outcomes/passed', 'int')} tests pass and "
            + ", ".join(f"{t.num(f'{full}/test_outcomes/{k}', 'int')} {k}" for k in other)
            + ". Of the passing tests, "
        )
    else:
        lead = f"The suite has {t.num(full + '/test_outcomes/passed', 'int')} tests, all passing: "
    return (
        lead
        + f"{t.num(by + '/not slow/passed', 'int')} run on synthetic data without the download "
        "(the CI suite, `make test`), and "
        f"{t.num(by + '/slow/passed', 'int')} check the downloaded file, the saved splits and "
        "models and the recorded order of selection and scoring (`make test-slow`). Line "
        f"coverage of `src/ceu` is {_coverage_words(t, full, fast)}; the "
        "pipeline scripts are exercised by `make all` rather than by unit tests "
        f"({t.num(full + '/totals/scripts/percent', 'pctval1')} of their lines run under the "
        "full suite). Source: `results/test_coverage.json`."
    )


def _coverage_words(t: Tracer, full: str, fast: str) -> str:
    pkg = "/totals/src~1ceu"
    if t.get(full + pkg + "/covered_lines") == t.get(fast + pkg + "/covered_lines"):
        return (
            f"{t.num(full + pkg + '/percent', 'pctval1')} under both the CI suite and the full "
            "suite (the slow tests reach no line of it that the CI suite misses)"
        )
    return (
        f"{t.num(full + pkg + '/percent', 'pctval1')} under the full suite and "
        f"{t.num(fast + pkg + '/percent', 'pctval1')} under the CI suite"
    )


SECTIONS: list[tuple[str, Callable[[Tracer], str]]] = [
    ("title", render_title),
    ("summary", render_summary),
    ("findings", render_findings),
    ("result0", render_result0),
    ("h1", render_h1),
    ("h2", render_h2),
    ("data", render_data),
    ("box", render_box),
    ("method_facts", render_method_facts),
    ("robustness", render_robustness),
    ("reproduce", render_reproduce),
    ("demo", render_demo),
    ("tests", render_tests),
]


def render_sections(results: dict) -> dict[str, tuple[str, list[Trace]]]:
    """Section name -> (body, the traces of the numbers in it)."""
    out = {}
    for name, fn in SECTIONS:
        t = Tracer(results)
        out[name] = (fn(t), t.traces)
    return out


def build_readme(text: str, results: dict) -> str:
    for name, (body, _) in render_sections(results).items():
        text = fill(text, name, body)
    return text
