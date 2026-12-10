"""Smoke test of one release-pipeline simulation replication on a tiny release.

The full grid (scripts/02b_pipeline_sim.py) takes hours; this runs ``ceu.sim_run.run_rep``
end to end on a few thousand rows, with fitted and oracle nuisances, and checks the
structure and the arithmetic that ties its outputs together.
"""

from __future__ import annotations

import json
import math

import pytest

from ceu import sim_run as SR
from ceu.config import RESULTS, load_config

CONTRACT = RESULTS / "contract.json"


def _targets() -> dict[str, float]:
    d = json.loads(CONTRACT.read_text())["derived_released_file"]
    return {
        "visit_rate_treated": d["visit_rate_treated_pct"] / 100,
        "visit_rate_control": d["visit_rate_control_pct"] / 100,
        "exposure_rate_treated": d["exposure_rate_treated_pct"] / 100,
        "visit_rate_exposed_treated": d["visit_rate_exposed_treated_pct"] / 100,
    }


@pytest.fixture(scope="module")
def rep():
    if not CONTRACT.exists():
        pytest.skip("needs results/contract.json")
    cfg = load_config()
    return SR.run_rep(cfg, K=3, q=0.3, rep=0, n_release=6000, targets=_targets(), fit=True)


def test_run_rep_on_a_tiny_release_returns_every_part(rep):
    assert rep["K"] == 3 and rep["q"] == 0.3 and rep["rep"] == 0
    assert abs(rep["rows"] - 6000) <= 0.05 * 6000
    assert set(rep) >= {"released", "truth", "calibration", "oracle", "fitted", "seconds"}
    assert 0.8 < rep["released"]["treated_share"] < 0.9  # re-balanced to 85% treated
    for name in ("oracle", "fitted"):
        out = rep[name]
        assert set(out) >= {"estimates", "F", "balance", "footprint_slope", "p_nv_clip_rate"}
        assert "dim" in out["estimates"]
        assert all(math.isfinite(v) for v in out["F"].values())
        assert 0.0 <= out["p_nv_clip_rate"] <= 1.0


def test_footprint_shares_follow_from_the_estimates(rep):
    from ceu import result0 as R

    for name in ("oracle", "fitted"):
        est, f = rep[name]["estimates"], rep[name]["F"]
        dim, adj = est["dim"]["itt"], est[R.ADJUSTED]["itt"]
        for v, share in f.items():
            itt = rep["truth"]["itt_per_released_row"] if v == "true" else est[v]["itt"]
            assert share == pytest.approx((itt - adj) / (dim - adj), rel=1e-12, abs=1e-12)


def test_the_fingerprint_changes_with_every_setting():
    cfg = load_config()
    base = SR.rep_settings(cfg, "per_test", 3, 0.3, 0, 6000, {"a": 0.1}, True, None)
    keys = {SR.fingerprint(base)["key"]}
    for change in ({"q": 0.5}, {"rep": 1}, {"n_release": 7000}, {"fit": False}):
        keys.add(SR.fingerprint({**base, **change})["key"])
    assert len(keys) == 5
    assert SR.rep_seed(cfg, "per_test", 3, 0.3, 0) != SR.rep_seed(cfg, "unequal_arms", 3, 0.3, 0)
