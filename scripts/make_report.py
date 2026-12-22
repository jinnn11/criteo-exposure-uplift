#!/usr/bin/env python
"""Write the generated sections of the reports from results/*.json.

DATA.md: file facts, the data contract, the sampling-rate box and the Result 0 summary.
RESULTS.md: setup and provenance, Result 0 with its caveats, H1, H2, every policy's
values, R2, the S3 replication, robustness, S1, S2, S4, figures and reproduction (once
results/headline.json exists). README.md: the title, the plain-language summary and
findings, the three results in detail, the dataset facts, robustness, runtime and tests,
every number traced to a results key (ceu.readme_report). With --check, nothing is written
and the exit code is 1 if a report is out of date.
"""

from __future__ import annotations

import argparse
import sys

from ceu.config import RESULTS, ROOT
from ceu.io import read_json
from ceu.readme_report import build_readme, load_results
from ceu.report import build_data_card
from ceu.results_report import build_results
from ceu.robustness_report import build_results_extra

DATA_CARD = ROOT / "DATA.md"
RESULTS_MD = ROOT / "RESULTS.md"
README = ROOT / "README.md"


def reports() -> dict:
    """Report path -> (current text, regenerated text)."""
    contract = read_json(RESULTS / "contract.json")
    audit = read_json(RESULTS / "audit.json")
    sim_file = RESULTS / "pipeline_sim.json"
    sim = read_json(sim_file) if sim_file.exists() else None
    old = DATA_CARD.read_text()
    r3_file = RESULTS / "robustness" / "r3_duplicates.json"
    r3 = read_json(r3_file) if r3_file.exists() else None
    out = {DATA_CARD: (old, build_data_card(old, contract, audit, sim, r3))}
    old = README.read_text()
    out[README] = (old, build_readme(old, load_results(ROOT)))
    if (RESULTS / "headline.json").exists() and RESULTS_MD.exists():
        old = RESULTS_MD.read_text()
        new = build_results(
            old,
            read_json(RESULTS / "headline.json"),
            read_json(RESULTS / "bootstrap_ci.json"),
            read_json(RESULTS / "r2.json"),
            read_json(RESULTS / "replication_fl.json"),
            audit,
            sim,
            read_json(RESULTS / "manifest.json"),
        )
        out[RESULTS_MD] = (old, build_results_extra(new, load_results(ROOT)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="fail if a report is out of date")
    args = ap.parse_args()
    stale = 0
    for p, (old, new) in reports().items():
        if args.check:
            if new != old:
                print(f"{p.name} is out of date; run `make report`", file=sys.stderr)
                stale += 1
            else:
                print(f"{p.name} is up to date")
        elif new != old:
            p.write_text(new)
            print(f"Updated {p.name}")
        else:
            print(f"{p.name} already up to date")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
