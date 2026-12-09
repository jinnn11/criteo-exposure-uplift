"""Data contract of the released file (DATA.md): cell counts and derived values.

Every quantity here is a released-file value. Absolute rates depend on Criteo's
unknown non-visitor sampling rate; never present them as real-world effects.
"""

from __future__ import annotations

import numpy as np

N_ROWS = 13_979_592

# Expected counts, re-verified by public count queries over the full file (9 Dec 2026).
EXPECTED_COUNTS: dict[str, int] = {
    "rows": 13_979_592,
    "treated": 11_882_655,
    "control": 2_096_937,
    "exposed": 428_212,
    "exposed_control": 0,
    "visits": 656_929,
    "visits_treated": 576_824,
    "visits_control": 80_105,
    "conversions": 40_774,
    "conversions_treated": 36_711,
    "conversions_control": 4_063,
    "exposed_and_visit": 177_510,
    "exposed_and_conversion": 23_031,
    "conversion_without_visit": 0,
}

# Expected derived values, as (value, decimals of the stated precision).
EXPECTED_DERIVED: dict[str, tuple[float, int]] = {
    "treated_share": (0.8500001, 7),
    "visit_rate_treated_pct": (4.854, 3),
    "visit_rate_control_pct": (3.820, 3),
    "itt_visit_pp": (1.034, 3),
    "rel_lift_visit_pct": (27.1, 1),
    "exposure_rate_treated_pct": (3.604, 3),
    "wald_visit_pp": (28.70, 2),
    "visit_rate_exposed_treated_pct": (41.45, 2),
    "visit_rate_unexposed_treated_pct": (3.49, 2),
    "naive_gap_visit_pp": (37.97, 2),
    "naive_over_wald_visit": (1.32, 2),
    "complier_untreated_visit_rate_pct": (12.75, 2),
    "itt_conversion_pp": (0.115, 3),
    "wald_conversion_pp": (3.20, 2),
}


def cell_counts(t: np.ndarray, d: np.ndarray, y: np.ndarray, c: np.ndarray) -> dict[str, int]:
    """Counts of the 16 (T, D, Y, C) cells, keyed 'T{t}D{d}Y{y}C{c}'."""
    code = (
        t.astype(np.int64) * 8
        + d.astype(np.int64) * 4
        + y.astype(np.int64) * 2
        + c.astype(np.int64)
    )
    counts = np.bincount(code, minlength=16)
    out = {}
    for k in range(16):
        tt, dd, yy, cc = (k >> 3) & 1, (k >> 2) & 1, (k >> 1) & 1, k & 1
        out[f"T{tt}D{dd}Y{yy}C{cc}"] = int(counts[k])
    return out


def _sum(cells: dict[str, int], **fixed: int) -> int:
    total = 0
    for key, n in cells.items():
        vals = {"T": int(key[1]), "D": int(key[3]), "Y": int(key[5]), "C": int(key[7])}
        if all(vals[k] == v for k, v in fixed.items()):
            total += n
    return total


def contract_counts(cells: dict[str, int]) -> dict[str, int]:
    """The contract counts (DATA.md), computed from the 16 cell counts."""
    return {
        "rows": _sum(cells),
        "treated": _sum(cells, T=1),
        "control": _sum(cells, T=0),
        "exposed": _sum(cells, D=1),
        "exposed_control": _sum(cells, T=0, D=1),
        "visits": _sum(cells, Y=1),
        "visits_treated": _sum(cells, T=1, Y=1),
        "visits_control": _sum(cells, T=0, Y=1),
        "conversions": _sum(cells, C=1),
        "conversions_treated": _sum(cells, T=1, C=1),
        "conversions_control": _sum(cells, T=0, C=1),
        "exposed_and_visit": _sum(cells, D=1, Y=1),
        "exposed_and_conversion": _sum(cells, D=1, C=1),
        "conversion_without_visit": _sum(cells, C=1, Y=0),
    }


def derived_values(k: dict[str, int]) -> dict[str, float]:
    """Released-file derived values (DATA.md), unrounded."""
    n1, n0 = k["treated"], k["control"]
    yt, yc = k["visits_treated"] / n1, k["visits_control"] / n0
    ct, cc = k["conversions_treated"] / n1, k["conversions_control"] / n0
    e = k["exposed"] / n1
    itt = yt - yc
    y_exp = k["exposed_and_visit"] / k["exposed"]
    y_unexp = (k["visits_treated"] - k["exposed_and_visit"]) / (n1 - k["exposed"])
    wald = itt / e
    complier_y0 = (yc - (1 - e) * y_unexp) / e
    itt_c = ct - cc
    return {
        "treated_share": n1 / k["rows"],
        "visit_rate_treated_pct": 100 * yt,
        "visit_rate_control_pct": 100 * yc,
        "itt_visit_pp": 100 * itt,
        "rel_lift_visit_pct": 100 * (yt / yc - 1),
        "exposure_rate_treated_pct": 100 * e,
        "wald_visit_pp": 100 * wald,
        "visit_rate_exposed_treated_pct": 100 * y_exp,
        "visit_rate_unexposed_treated_pct": 100 * y_unexp,
        "naive_gap_visit_pp": 100 * (y_exp - y_unexp),
        "naive_over_wald_visit": (y_exp - y_unexp) / wald,
        "complier_untreated_visit_rate_pct": 100 * complier_y0,
        "itt_conversion_pp": 100 * itt_c,
        "wald_conversion_pp": 100 * itt_c / e,
    }


def check_contract(counts: dict[str, int], derived: dict[str, float]) -> list[str]:
    """Return a list of human-readable contract violations (empty if all hold)."""
    problems = []
    for key, expected in EXPECTED_COUNTS.items():
        if counts.get(key) != expected:
            problems.append(f"{key}: got {counts.get(key)}, expected {expected}")
    for key, (expected, decimals) in EXPECTED_DERIVED.items():
        got = round(derived[key], decimals)
        if abs(got - expected) > 0.5 * 10 ** (-decimals):
            problems.append(f"{key}: got {derived[key]:.6f}, expected {expected} ({decimals} dp)")
    return problems
