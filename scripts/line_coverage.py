#!/usr/bin/env python
"""Line coverage of src/ceu/ and scripts/ under the test suite, measured with Python
3.12's sys.monitoring (PEP 669), so no coverage package is needed.

    uv run python scripts/line_coverage.py [--out results/test_coverage.json] [-- PYTEST ARGS]

Without pytest arguments it runs the fast suite (`-m "not slow"`, as CI does). A file's
executable lines are the line numbers of every code object compiled from it (co_lines),
including `def` and `class` lines and module-level statements; a line counts as covered
when the tests execute it at least once in this process. Code run in a subprocess (the
demo's Node check) is not seen. Each line event is switched off after its first hit, so
the overhead is small.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from types import CodeType

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"src/ceu": sorted((ROOT / "src" / "ceu").glob("*.py")), "scripts": []}
GROUPS["scripts"] = [
    p for p in sorted((ROOT / "scripts").glob("*.py")) if p.name != "line_coverage.py"
]


def executable_lines(path: Path) -> set[int]:
    lines: set[int] = set()
    stack = [compile(path.read_text(), str(path), "exec")]
    while stack:
        co = stack.pop()
        lines.update(ln for _, _, ln in co.co_lines() if ln is not None)
        stack.extend(c for c in co.co_consts if isinstance(c, CodeType))
    return lines


class Outcomes:
    """Counts of test outcomes, as pytest reports them."""

    def __init__(self) -> None:
        self.counts = defaultdict(int)

    def pytest_runtest_logreport(self, report) -> None:
        if report.when == "call":
            self.counts[report.outcome] += 1
        elif report.outcome == "skipped":
            self.counts["skipped"] += 1
        elif report.outcome == "failed":
            self.counts[f"error in {report.when}"] += 1

    def pytest_deselected(self, items) -> None:
        self.counts["deselected"] += len(items)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "results" / "test_coverage.json"))
    ap.add_argument("pytest_args", nargs="*")
    args = ap.parse_args()
    pytest_args = args.pytest_args or ["-q", "-m", "not slow"]

    files = {str(p.resolve()): p for ps in GROUPS.values() for p in ps}
    hits: dict[str, set[int]] = defaultdict(set)
    mon = sys.monitoring
    tool = mon.COVERAGE_ID
    mon.use_tool_id(tool, "ceu-line-coverage")

    def on_line(code: CodeType, line: int):
        f = code.co_filename
        if f not in files:
            f = str(Path(f).resolve()) if f.startswith("/") else f
        if f in files:
            hits[f].add(line)
        return mon.DISABLE

    mon.register_callback(tool, mon.events.LINE, on_line)
    mon.set_events(tool, mon.events.LINE)
    import pytest  # imported after monitoring starts, like the package under test

    outcomes = Outcomes()
    code = pytest.main([*pytest_args, "-p", "no:cacheprovider"], plugins=[outcomes])
    mon.set_events(tool, 0)
    mon.free_tool_id(tool)

    per_file, totals = {}, {}
    for group, paths in GROUPS.items():
        n_exec = n_hit = 0
        for p in paths:
            ex = executable_lines(p)
            hit = hits.get(str(p.resolve()), set()) & ex
            rel = str(p.relative_to(ROOT))
            per_file[rel] = {
                "executable_lines": len(ex),
                "covered_lines": len(hit),
                "percent": round(100 * len(hit) / len(ex), 1) if ex else None,
            }
            n_exec += len(ex)
            n_hit += len(hit)
        totals[group] = {
            "executable_lines": n_exec,
            "covered_lines": n_hit,
            "percent": round(100 * n_hit / n_exec, 1),
        }
    rec = {
        "description": "Line coverage under the test suite, measured with sys.monitoring "
        "(scripts/line_coverage.py). Executable lines are the co_lines of every code object; "
        "code run in subprocesses is not counted.",
        "written_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pytest_args": pytest_args,
        "pytest_exit_code": int(code),
        "test_outcomes": dict(sorted(outcomes.counts.items())),
        "totals": totals,
        "files": per_file,
    }
    Path(args.out).write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({"outcomes": rec["test_outcomes"], "totals": totals}))
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
