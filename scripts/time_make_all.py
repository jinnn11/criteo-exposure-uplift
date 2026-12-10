#!/usr/bin/env python3
"""Run the targets of `make all` one at a time, time each, and write the times, the
hardware and the size of data/ after each target to a JSON file.

    python3 scripts/time_make_all.py --out PATH [--from TARGET] [--drop-audit-cache]

The targets come from the Makefile: the prerequisites of `all`, where a prerequisite whose
rule has no recipe of its own (`audit`, `train`) is replaced by its own prerequisites, so
every script-running target is timed on its own. The run stops at the first failing
target, like make; `--from TARGET` resumes there and keeps the entries already in PATH.

`--drop-audit-cache` deletes data/audit_cache/ (the audit's out-of-fold predictions, about
3 GB) once `audit-file` has finished. No later target reads it; the option exists to keep a
second copy of the project's data within a disk budget.

Standard library only, so it runs before the project's environment exists.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def utc() -> str:
    # timezone.utc, not datetime.UTC: the script also runs on Python < 3.11.
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: UP017


def make_rules(makefile: Path) -> dict[str, tuple[list[str], bool]]:
    """target -> (prerequisites, has a recipe), for simple `name: prereqs` rules."""
    lines = makefile.read_text().splitlines()
    rules = {}
    for i, line in enumerate(lines):
        m = re.match(r"^([A-Za-z0-9_.-]+):(?!=)\s*(.*)$", line)
        if not m or m.group(1).startswith("."):
            continue
        has_recipe = i + 1 < len(lines) and lines[i + 1].startswith("\t")
        rules[m.group(1)] = (m.group(2).split(), has_recipe)
    return rules


def expand(target: str, rules: dict) -> list[str]:
    prereqs, has_recipe = rules[target]
    if has_recipe or not prereqs:
        return [target]
    return [t for p in prereqs for t in expand(p, rules)]


def targets_of_all(makefile: Path) -> list[str]:
    rules = make_rules(makefile)
    return [t for p in rules["all"][0] for t in expand(p, rules)]


def sysctl(name: str) -> str | None:
    try:
        r = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=False)
    except OSError:
        return None
    return r.stdout.strip() or None if r.returncode == 0 else None


def hardware() -> dict:
    mem = sysctl("hw.memsize")
    return {
        "cpu": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "logical_cpus": os.cpu_count(),
        "performance_cores": sysctl("hw.perflevel0.physicalcpu"),
        "efficiency_cores": sysctl("hw.perflevel1.physicalcpu"),
        "memory_gb": round(int(mem) / 2**30, 1) if mem else None,
        "os": f"{platform.system()} {platform.release()} ({platform.mac_ver()[0] or 'n/a'})",
        "machine": platform.machine(),
        "thread_cap": int(os.environ.get("THREADS", "5")),
    }


def data_gb(root: Path) -> float:
    total = 0
    for dirpath, _, files in os.walk(root / "data"):
        for f in files:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(dirpath, f)).st_size
    return round(total / 1e9, 3)


def git_head(root: Path) -> str | None:
    r = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return r.stdout.strip() if r.returncode == 0 else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="JSON file for the times (outside data/)")
    ap.add_argument("--from", dest="start", default=None, help="resume at this target")
    ap.add_argument("--drop-audit-cache", action="store_true")
    ap.add_argument("--logs", default="logs/make_all", help="one log file per target")
    args = ap.parse_args()

    targets = targets_of_all(ROOT / "Makefile")
    out = Path(args.out)
    rec = json.loads(out.read_text()) if (args.start and out.exists()) else {}
    if not rec:
        rec = {
            "description": "Wall-clock time of every target of `make all`, run one at a "
            "time in this order from an empty data/ directory (scripts/time_make_all.py).",
            "repository_head": git_head(ROOT),
            "hardware": hardware(),
            "targets_in_order": targets,
            "runs": [],
        }
    todo = targets[targets.index(args.start) :] if args.start else targets
    logs = ROOT / args.logs
    logs.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=2) + "\n")
        tmp.replace(out)

    for t in todo:
        entry = {"target": t, "started_utc": utc(), "load_average_start": os.getloadavg()}
        print(f"[{entry['started_utc']}] make {t}", flush=True)
        t0 = time.monotonic()
        with open(logs / f"{t}.log", "a") as fh:
            code = subprocess.run(
                ["make", t], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT
            ).returncode
        entry.update(
            seconds=round(time.monotonic() - t0, 1),
            finished_utc=utc(),
            exit_code=code,
            load_average_end=os.getloadavg(),
            data_gb_after=data_gb(ROOT),
        )
        if code == 0 and t == "audit-file" and args.drop_audit_cache:
            shutil.rmtree(ROOT / "data" / "audit_cache", ignore_errors=True)
            entry["dropped_audit_cache"] = True
            entry["data_gb_after_drop"] = data_gb(ROOT)
        rec["runs"].append(entry)
        save()
        print(f"[{entry['finished_utc']}] make {t}: exit {code}, {entry['seconds']} s", flush=True)
        if code != 0:
            return code
    done = [r for r in rec["runs"] if r["exit_code"] == 0]
    rec["completed"] = [r["target"] for r in done] == targets
    rec["total_seconds_successful_targets"] = round(sum(r["seconds"] for r in done), 1)
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
