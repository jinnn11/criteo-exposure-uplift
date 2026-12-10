"""The budget planner in docs/: files, vendored library, and the page's numbers.

The page's computation (docs/app.js, computeRows) runs under Node for three input settings
and must equal a Python recomputation from docs/data/curves.json.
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
        "pricing": "user",
        "lambda": 0.01,
        "budgetPct": 5,
        "valuePerVisit": 0.5,
        "cpm": 3.0,
        "costPerUser": 0.004,
        "r": 5,
    },
    {
        "pricing": "mixed",
        "lambda": 0.1,
        "budgetPct": 20,
        "valuePerVisit": 2.0,
        "cpm": 8.0,
        "costPerUser": 0.0,
        "r": 20,
    },
]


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
    assert CURVES.stat().st_size < 2_000_000
    d = json.loads(CURVES.read_text())
    n = len(d["meta"]["grid"])
    assert n == 200
    for mode, by_r in d["curves"].items():
        assert set(by_r) == {str(r) for r in d["meta"]["r"]}, mode
        for curves in by_r.values():
            assert d["meta"]["itt_star"] in curves and "P0" in curves
            for c in curves.values():
                for k in ("visits", "exp", "vpe"):
                    assert len(c[k]) == len(c[f"{k}_lo"]) == len(c[f"{k}_hi"]) == n
                    assert all(
                        lo <= hi
                        for lo, hi in zip(c[f"{k}_lo"], c[f"{k}_hi"], strict=True)
                        if lo is not None and hi is not None
                    )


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
    rows = []
    for pid, c in d["curves"][mk][str(inp["r"])].items():
        users, exp, visits = c["users"][i], c["exp"][i], c["visits"][i]
        cost = {"user": c_user * users, "exposure": c_exp * exp}.get(
            inp["pricing"], c_user * users + c_exp * exp
        )
        net = inp["valuePerVisit"] * visits - cost
        bec = [
            None if v is None else inp["valuePerVisit"] * v
            for v in (c["vpe"][i], c["vpe_lo"][i], c["vpe_hi"][i])
        ]
        rows.append({"pid": pid, "net": net, "users": users, "breakEvenCpm": bec})
    rows.sort(key=lambda r: -r["net"])
    return {"index": i, "rows": rows}


@pytest.mark.skipif(NODE is None or not CURVES.exists(), reason="needs node and curves.json")
def test_page_numbers_equal_python_recomputation():
    subprocess.run([NODE, "--check", str(DOCS / "app.js")], check=True)
    script = (
        "const app = require(process.argv[1]);"
        "const data = JSON.parse(require('fs').readFileSync(process.argv[2], 'utf8'));"
        "const settings = JSON.parse(process.argv[3]);"
        "console.log(JSON.stringify(settings.map((s) => app.computeRows(data, s))));"
    )
    out = subprocess.run(
        [NODE, "-e", script, str(DOCS / "app.js"), str(CURVES), json.dumps(SETTINGS)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    js = json.loads(out)
    d = json.loads(CURVES.read_text())
    for inp, res in zip(SETTINGS, js, strict=True):
        py = py_rows(d, inp)
        assert res["index"] == py["index"]
        assert [r["pid"] for r in res["rows"]] == [r["pid"] for r in py["rows"]]
        assert res["best"]["pid"] == py["rows"][0]["pid"]
        for a, b in zip(res["rows"], py["rows"], strict=True):
            assert a["net"] == pytest.approx(b["net"], rel=1e-12, abs=1e-12)
            assert a["users"] == pytest.approx(b["users"], rel=1e-12)
            for x, y in zip(a["breakEvenCpm"], b["breakEvenCpm"], strict=True):
                assert (x is None and y is None) or x == pytest.approx(y, rel=1e-12)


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
