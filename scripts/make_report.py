#!/usr/bin/env python
"""Write the generated sections of the reports from results/*.json.

Today this fills DATA.md (file facts, the data contract, the sampling-rate box and
the Result 0 summary).
README.md and RESULTS.md sections are added as their results exist. With
--check, nothing is written and the exit code is 1 if a report is out of date.
"""

from __future__ import annotations

import argparse
import sys

from ceu.config import RESULTS, ROOT
from ceu.io import read_json
from ceu.report import build_data_card

DATA_CARD = ROOT / "DATA.md"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="fail if a report is out of date")
    args = ap.parse_args()
    contract = read_json(RESULTS / "contract.json")
    audit = read_json(RESULTS / "audit.json")
    sim_file = RESULTS / "pipeline_sim.json"
    sim = read_json(sim_file) if sim_file.exists() else None
    old = DATA_CARD.read_text()
    new = build_data_card(old, contract, audit, sim)
    if args.check:
        if new != old:
            print("DATA.md is out of date; run `make report`", file=sys.stderr)
            return 1
        print("DATA.md is up to date")
        return 0
    if new != old:
        DATA_CARD.write_text(new)
        print("Updated DATA.md")
    else:
        print("DATA.md already up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
