#!/usr/bin/env python3
"""Compare a fresh clone's results with this repository's and record the outcome.

    python3 scripts/compare_fresh_run.py --clone DIR --runtime JSON [--out PATH]

DIR is a clone of this repository in which `make all` ran from an empty data/ directory
(scripts/time_make_all.py wrote JSON, its timing file). Every JSON file under results/ and
docs/data/ is compared value by value with the same file as committed at the clone's commit
(or at ``--against``), so that commits made here after the clone are not part of the check. A difference counts as a runtime field when its path passes
through a key that records when, how long, or from which commit something ran (RUNTIME_KEYS)
or an event log; every other difference is listed with its path and both values, for the
write-up to explain. results/robustness/summary.md and the generated reports are compared
as text, line by line, against their versions at the commit the clone was made from.

The output (default results/reproduction.json) holds the comparison, the per-target
times and the hardware, and is the only source of the runtime quoted in the reports.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Keys whose values record when or how long a step ran, or from which commit; a difference
# under any of them is a runtime difference. "events", "scoring_events" and
# "previous_runs" are logs of runs; "_meta" holds the write times of keyed updates.
RUNTIME_KEYS = {
    "_meta",
    "written_utc",
    "started_utc",
    "finished_utc",
    "scored_utc",
    "archived_utc",
    "selection_itt_written_utc",
    "selection_tau_written_utc",
    "seconds",
    "fit_seconds_mean",
    "git_head",
    "git_dirty",
    "git_changed_paths",
    "evaluation_code_commit",
    "events",
    "scoring_events",
    "previous_runs",
}
TEXT_FILES = ["results/robustness/summary.md", "README.md", "RESULTS.md", "DATA.md"]
# Results files that `make all` does not write: this comparison's own output and the test
# coverage record (scripts/line_coverage.py).
NOT_FROM_MAKE_ALL = {"results/reproduction.json", "results/test_coverage.json"}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: UP017


def diff(a, b, path: list[str], out: list[tuple[list[str], object, object]]) -> None:
    """Leaf paths where a and b differ (exact equality; NaN equals NaN)."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            diff(a.get(k, "<missing>"), b.get(k, "<missing>"), [*path, str(k)], out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            diff(x, y, [*path, f"[{i}]"], out)
    elif isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return
    elif a != b or type(a) is not type(b):
        out.append((path, a, b))


def is_runtime(path: list[str]) -> bool:
    return any(p in RUNTIME_KEYS for p in path)


def short(v) -> str:
    s = json.dumps(v)
    return s if len(s) <= 120 else s[:117] + "..."


def committed_results(repo: Path, commit: str) -> dict[str, str]:
    """Every results/*.json (and the demo's curves) as committed at ``commit``: name -> text."""
    r = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", commit, "results", "docs/data"],
        capture_output=True,
        text=True,
        check=True,
    )
    names = [n for n in r.stdout.splitlines() if n.endswith(".json")]
    return {n: committed_text(repo, commit, n) for n in names}


def compare_json(repo: Path, clone: Path, commit: str) -> dict:
    """The clone's results against this repository's results as committed at ``commit`` (the
    commit the clone was made from, so later commits here are not part of the check)."""
    files = {}
    ours = committed_results(repo, commit)
    theirs = {
        str(p.relative_to(clone)): p.read_text()
        for d in ("results", "docs/data")
        for p in (clone / d).rglob("*.json")
    }
    for name in sorted(set(ours) | set(theirs)):
        if name in NOT_FROM_MAKE_ALL:
            continue
        if name not in ours or name not in theirs:
            files[name] = {"status": "missing in " + ("clone" if name in ours else "repository")}
            continue
        out: list = []
        diff(json.loads(ours[name]), json.loads(theirs[name]), [], out)
        runtime = [d for d in out if is_runtime(d[0])]
        other = [d for d in out if not is_runtime(d[0])]
        status = "identical" if not out else ("runtime fields only" if not other else "differs")
        files[name] = {
            "status": status,
            "runtime_paths_differing": len(runtime),
            "runtime_keys_differing": sorted(
                {p for d in runtime for p in d[0] if p in RUNTIME_KEYS}
            ),
            "other_paths_differing": [
                {"path": "/".join(p), "repository": short(x), "clone": short(y)}
                for p, x, y in other
            ],
        }
    return files


def committed_text(repo: Path, commit: str, name: str) -> str:
    r = subprocess.run(
        ["git", "-C", str(repo), "show", f"{commit}:{name}"], capture_output=True, text=True
    )
    return r.stdout if r.returncode == 0 else ""


def compare_text(repo: Path, clone: Path, commit: str) -> dict:
    """The clone's regenerated reports against the same files as committed at the commit
    the clone was made from (later edits to the reports here are not part of the check)."""
    out = {}
    for name in TEXT_FILES:
        a = committed_text(repo, commit, name).splitlines()
        b = (clone / name).read_text().splitlines()
        changed = [
            {"line": i + 1, "repository": x[:200], "clone": y[:200]}
            for i, (x, y) in enumerate(zip(a, b, strict=False))
            if x != y
        ]
        out[name] = {
            "identical": a == b,
            "lines_repository": len(a),
            "lines_clone": len(b),
            "lines_differing": changed,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clone", required=True)
    ap.add_argument("--runtime", required=True, help="the timing JSON of time_make_all.py")
    ap.add_argument("--out", default=str(ROOT / "results" / "reproduction.json"))
    ap.add_argument(
        "--against",
        default=None,
        help="the commit whose committed results are compared (default: the clone's commit)",
    )
    args = ap.parse_args()
    clone = Path(args.clone).resolve()
    timing = json.loads(Path(args.runtime).read_text())
    commit = args.against or timing["repository_head"]
    files = compare_json(ROOT, clone, commit)
    counts = {}
    for f in files.values():
        counts[f["status"]] = counts.get(f["status"], 0) + 1
    ok_runs = [r for r in timing["runs"] if r["exit_code"] == 0]
    rec = {
        "description": "A fresh clone of this repository ran every target of `make all` from "
        "an empty data/ directory, one target at a time (scripts/time_make_all.py); its "
        "results/*.json were then compared value by value with this repository's "
        "(scripts/compare_fresh_run.py), as committed at compared_against_commit. Runtime fields "
        "are times, durations, commit hashes "
        "and run logs (runtime_keys).",
        "compared_utc": utc(),
        "clone_head": timing.get("repository_head"),
        "compared_against_commit": commit,
        "runtime_keys": sorted(RUNTIME_KEYS),
        "runtime": {
            "hardware": timing["hardware"],
            "targets_in_order": timing["targets_in_order"],
            "completed": [r["target"] for r in ok_runs] == timing["targets_in_order"],
            "failed_attempts": [r for r in timing["runs"] if r["exit_code"] != 0],
            "per_target": [
                {
                    k: r[k]
                    for k in (
                        "target",
                        "seconds",
                        "started_utc",
                        "finished_utc",
                        "load_average_start",
                        "load_average_end",
                        "data_gb_after",
                    )
                    if k in r
                }
                for r in ok_runs
            ],
            "total_seconds": round(sum(r["seconds"] for r in ok_runs), 1),
            "first_start_utc": ok_runs[0]["started_utc"] if ok_runs else None,
            "last_finish_utc": ok_runs[-1]["finished_utc"] if ok_runs else None,
            "largest_data_gb_after_a_target": max(
                (r["data_gb_after"] for r in ok_runs), default=None
            ),
        },
        "json_files": files,
        "json_summary": {"files_compared": len(files), **counts},
        "text_files": compare_text(ROOT, clone, commit),
    }
    out = Path(args.out)
    out.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(rec["json_summary"]))
    for name, f in files.items():
        if f["status"] not in ("identical", "runtime fields only"):
            print(name, f["status"], [d["path"] for d in f.get("other_paths_differing", [])][:20])
    for name, t in rec["text_files"].items():
        print(name, "identical" if t["identical"] else f"{len(t['lines_differing'])} lines differ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
