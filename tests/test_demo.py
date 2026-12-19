"""The budget planner in docs/: files, vendored library, and the page's numbers.

The page's computation (docs/app.js: computeRows and the estimator check) runs under Node
for four input settings and must equal a Python recomputation from docs/data/curves.json;
the curves at the 10% exposure budget must equal the evaluation's results files.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess

import pytest

from ceu.config import ROOT

DOCS = ROOT / "docs"
CURVES = DOCS / "data" / "curves.json"
NODE = shutil.which("node")
SETTINGS = [
    {
        "pricing": "exposure",
        "lambda": 0.03,
        "budgetPct": 10,
        "valuePerVisit": 1.0,
        "cpm": 5.0,
        "costPerUser": 0.002,
        "r": 1,
    },
    {
        "pricing": "exposure",
        "lambda": 0.03,
        "budgetPct": 10,
        "valuePerVisit": 1.0,
        "cpm": 5.0,
        "costPerUser": 0.002,
        "r": 1,
        "estimator": "aipw",
    },
    {
        "pricing": "user",
        "lambda": 0.01,
        "budgetPct": 5,
        "valuePerVisit": 0.5,
        "cpm": 3.0,
        "costPerUser": 0.004,
        "r": 5,
        "estimator": "dim",
    },
    {
        "pricing": "mixed",
        "lambda": 0.1,
        "budgetPct": 20,
        "valuePerVisit": 2.0,
        "cpm": 8.0,
        "costPerUser": 0.0,
        "r": 20,
        "estimator": "htc",
    },
]
ESTIMATORS = ("ht", "dim", "aipw", "htc")


def test_vendored_library_matches_recorded_hashes():
    text = (DOCS / "vendor" / "README.md").read_text()
    pairs = re.findall(r"^([0-9a-f]{64})  (\S+)$", text, flags=re.M)
    assert len(pairs) == 2
    for digest, name in pairs:
        assert hashlib.sha256((DOCS / "vendor" / name).read_bytes()).hexdigest() == digest


def test_every_file_the_page_loads_exists():
    html = (DOCS / "index.html").read_text()
    refs = re.findall(r'(?:src|href)="([^"#:]+)"', html)
    assert {"style.css", "vendor/chart.umd.min.js", "app.js"} <= set(refs)
    for ref in refs:
        assert (DOCS / ref).is_file(), ref
    assert 'fetch("data/curves.json")' in (DOCS / "app.js").read_text()


@pytest.mark.skipif(not CURVES.exists(), reason="run scripts/09_export_demo.py first")
def test_curves_file_shape():
    assert CURVES.stat().st_size < 5_000_000  # the repository's limit for a tracked file
    d = json.loads(CURVES.read_text())
    n = len(d["meta"]["grid"])
    assert n == 200
    assert tuple(d["meta"]["estimators"]) == ESTIMATORS
    assert d["meta"]["primary_estimator"] == "ht"
    for mode, by_r in d["curves"].items():
        assert set(by_r) == {str(r) for r in d["meta"]["r"]}, mode
        for curves in by_r.values():
            assert d["meta"]["itt_star"] in curves and "P0" in curves
            for c in curves.values():
                assert len(c["users"]) == n
                for est in ESTIMATORS:
                    e = c[est]
                    for k in ("visits", "exp", "vpe"):
                        assert len(e[k]) == len(e[f"{k}_lo"]) == len(e[f"{k}_hi"]) == n
                        assert all(
                            lo <= hi
                            for lo, hi in zip(e[f"{k}_lo"], e[f"{k}_hi"], strict=True)
                            if lo is not None and hi is not None
                        )


def _estimator(d: dict, inp: dict) -> str:
    est = inp.get("estimator")
    return est if est in d["meta"]["estimators"] else d["meta"]["primary_estimator"]


def py_rows(d: dict, inp: dict) -> dict:
    """Python version of computeRows in docs/app.js."""
    if inp["pricing"] == "user":
        mk = "u"
    elif inp["pricing"] == "exposure":
        mk = "b"
    else:
        mk = f"m{inp['lambda']:g}"
    grid = d["meta"]["grid"]
    i = min(range(len(grid)), key=lambda j: (abs(grid[j] * 100 - inp["budgetPct"]), j))
    c_exp = inp["cpm"] / 1000
    c_user = inp["lambda"] * c_exp if inp["pricing"] == "mixed" else inp["costPerUser"]
    est = _estimator(d, inp)
    rows = []
    for pid, c0 in d["curves"][mk][str(inp["r"])].items():
        c = c0[est]
        users, exp, visits = c0["users"][i], c["exp"][i], c["visits"][i]
        cost = {"user": c_user * users, "exposure": c_exp * exp}.get(
            inp["pricing"], c_user * users + c_exp * exp
        )
        net = inp["valuePerVisit"] * visits - cost
        bec = [
            None if v is None else inp["valuePerVisit"] * v
            for v in (c["vpe"][i], c["vpe_lo"][i], c["vpe_hi"][i])
        ]
        rows.append(
            {
                "pid": pid,
                "net": net,
                "users": users,
                "breakEvenCpm": bec,
                "visits": [visits, c["visits_lo"][i], c["visits_hi"][i]],
            }
        )
    rows.sort(key=lambda r: -r["net"])
    return {"index": i, "estimator": est, "rows": rows}


def py_check(d: dict, inp: dict) -> dict:
    """Python version of estimatorCheck in docs/app.js."""
    res = py_rows(d, inp)
    best = res["rows"][0]["pid"]
    flags = []
    for est in d["meta"]["estimators"]:
        if est == res["estimator"]:
            continue
        rows = py_rows(d, {**inp, "estimator": est})["rows"]
        hi = next(r for r in rows if r["pid"] == best)["visits"][2]
        others = [
            r
            for r in rows
            if r["pid"] != best
            and hi is not None
            and r["visits"][0] is not None
            and r["visits"][0] > hi
        ]
        if others:
            top = max(others, key=lambda r: r["visits"][0])
            flags.append({"estimator": est, "other": top["pid"], "bestHi": hi})
    return {"best": best, "sensitive": bool(flags), "flags": flags}


@pytest.mark.skipif(NODE is None or not CURVES.exists(), reason="needs node and curves.json")
def test_page_numbers_equal_python_recomputation():
    subprocess.run([NODE, "--check", str(DOCS / "app.js")], check=True)
    script = (
        "const app = require(process.argv[1]);"
        "const data = JSON.parse(require('fs').readFileSync(process.argv[2], 'utf8'));"
        "const settings = JSON.parse(process.argv[3]);"
        "console.log(JSON.stringify(settings.map((s) => "
        "[app.computeRows(data, s), app.estimatorCheck(data, s)])));"
    )
    out = subprocess.run(
        [NODE, "-e", script, str(DOCS / "app.js"), str(CURVES), json.dumps(SETTINGS)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    js = json.loads(out)
    d = json.loads(CURVES.read_text())
    for inp, (res, chk) in zip(SETTINGS, js, strict=True):
        py = py_rows(d, inp)
        assert res["estimator"] == py["estimator"] == inp.get("estimator", "ht")
        assert res["index"] == py["index"]
        assert [r["pid"] for r in res["rows"]] == [r["pid"] for r in py["rows"]]
        assert res["best"]["pid"] == py["rows"][0]["pid"]
        for a, b in zip(res["rows"], py["rows"], strict=True):
            assert a["net"] == pytest.approx(b["net"], rel=1e-12, abs=1e-12)
            assert a["users"] == pytest.approx(b["users"], rel=1e-12)
            for x, y in zip(a["breakEvenCpm"], b["breakEvenCpm"], strict=True):
                assert (x is None and y is None) or x == pytest.approx(y, rel=1e-12)
        pc = py_check(d, inp)
        assert chk["best"] == pc["best"] and chk["sensitive"] == pc["sensitive"]
        assert [(f["estimator"], f["other"]) for f in chk["flags"]] == [
            (f["estimator"], f["other"]) for f in pc["flags"]
        ]
        for f, g in zip(chk["flags"], pc["flags"], strict=True):
            assert f["bestHi"] == pytest.approx(g["bestHi"], rel=1e-12)


@pytest.mark.skipif(not CURVES.exists(), reason="run scripts/09_export_demo.py first")
def test_page_defaults_and_the_page_note_hold_on_the_curves():
    """The page opens on per-exposure pricing, a 10% budget, r = 1 and HT-design; its note
    says the baseline, response and reach (ê) rankings and ITT* score much higher under
    HT-design than under the other three estimators at r = 1 (the first two several times
    higher). Both are checked on the exported curves, and the default recommendation, when
    the baseline or response ranking, must carry the flag."""
    html = (DOCS / "index.html").read_text()
    assert re.search(r'<option value="exposure" selected>', html)
    assert re.search(r'id="budget"[^>]*value="10"', html)
    d = json.loads(CURVES.read_text())
    assert d["meta"]["r"][0] == 1 and d["meta"]["primary_estimator"] == "ht"
    i = py_rows(d, SETTINGS[0])["index"]
    assert d["meta"]["grid"][i] == pytest.approx(0.1)
    curves = d["curves"]["b"]["1"]
    for pid, factor in (("P1", 2.5), ("P3", 2.5), ("P4", 1.5), (d["meta"]["itt_star"], 1.5)):
        for est in ("dim", "aipw", "htc"):
            assert curves[pid]["ht"]["visits"][i] >= factor * curves[pid][est]["visits"][i]
    best = py_rows(d, SETTINGS[0])["rows"][0]["pid"]
    if best in ("P1", "P3"):
        assert py_check(d, SETTINGS[0])["sensitive"]


def _close(a, b) -> bool:
    """The export keeps four significant digits (scripts/09_export_demo.py, ``_r``)."""
    return a == float(f"{b:.4g}")


@pytest.mark.skipif(not CURVES.exists(), reason="run scripts/09_export_demo.py first")
def test_curves_at_the_ten_percent_exposure_budget_equal_the_evaluation_results():
    """Same sets, same estimators: the demo's point values at the 10% exposure budget equal
    results/bootstrap_ci.json (r = 1, sets planned with ê) and results/r2.json (r = 5 and 20,
    sets planned with e_r), to the four significant digits the export keeps."""
    d = json.loads(CURVES.read_text())
    i = d["meta"]["grid"].index(0.1)
    boot = json.loads((ROOT / "results" / "bootstrap_ci.json").read_text())["policies"]
    r2 = json.loads((ROOT / "results" / "r2.json").read_text())["by_r"]
    checked = 0
    for r in d["meta"]["r"]:
        src = boot if r == 1 else r2[str(r)]["policies"]
        for pid, c in d["curves"]["b"][str(r)].items():
            if pid not in src:
                continue
            for est in ESTIMATORS:
                ref = src[pid]["per_exposure_budget"][est]["0.1"]
                assert _close(c[est]["visits"][i], ref["value_per_1000_users"]["point"]), (
                    r,
                    pid,
                    est,
                )
                assert _close(c[est]["vpe"][i], ref["vpe"]["point"]), (r, pid, est)
                assert _close(c["users"][i], 1000 * ref["share_of_users"]["point"]), (r, pid)
                checked += 1
    assert checked >= 3 * 6 * len(ESTIMATORS)


def _export_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("x09", ROOT / "scripts" / "09_export_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("r", [1, 5, 20])
def test_export_metrics_match_the_evaluation_formulas(r):
    """The demo's per-estimator metrics equal ceu.evaluation's on random prefix sums."""
    import numpy as np

    from ceu import evaluation as E

    x09 = _export_module()
    r06 = x09._robustness_module()
    names = r06.demo_columns(r)
    rng = np.random.default_rng(r)
    a = rng.uniform(1.0, 2.0, size=(3, 4, len(names)))
    ix = {k: i for i, k in enumerate(names)}
    a[..., ix["cnt"]] = rng.uniform(50, 60, size=(3, 4))
    a[..., ix["vis"]] = rng.uniform(5, 6, size=(3, 4))
    a[..., ix["ty"]] = rng.uniform(4, 5, size=(3, 4))
    a[..., ix["cn"]] = rng.uniform(6, 7, size=(3, 4))
    tot = {"cnt": rng.uniform(500, 600, size=3), "vis": rng.uniform(40, 50, size=3)}
    m = x09.metrics(a, names, tot, float(r))
    for est in ("ht", "dim", "aipw", "htc"):
        ref = E.per_exposure(a, names, tot, est, float(r))
        assert np.allclose(m[est]["vpe"], ref["vpe"])
        assert np.allclose(m[est]["visits"], ref["value_per_1000_users"])
        assert np.allclose(m[est]["visits"], E.value_per_user(a, names, tot, est, float(r)))
    assert np.allclose(m["users"] / 1000, ref["share_of_users"])
