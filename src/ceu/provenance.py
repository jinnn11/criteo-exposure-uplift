"""Git state recorded with scoring and evaluation events.

Each event that touches the evaluation set stores the commit it ran from and whether
the working tree differed from it, so the order "code committed, then run" can be
checked from the repository alone (``docs/decisions.md``, Step 3 provenance).
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path

from ceu.config import ROOT

# Manifest keys that belong to one run of the policy pipeline on one data/ directory: the
# one-time scoring of the evaluation set and the evaluation script's events.
RUN_KEYS = ("evaluation_scores", "evaluation")


def _git(root: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    # Only trailing newlines go: porcelain status lines start with a space for unstaged edits.
    return r.stdout.rstrip("\n") if r.returncode == 0 else None


def git_state(root: Path = ROOT) -> dict:
    """HEAD commit, and the paths (tracked or untracked, not ignored) that differ from it."""
    head = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain")
    changed = [line[3:] for line in status.splitlines()] if status else []
    return {
        "git_head": head,
        "git_dirty": None if status is None else bool(changed),
        "git_changed_paths": changed,
    }


def require_committed(paths: Iterable[str], root: Path = ROOT) -> dict:
    """Raise unless every path is tracked and unchanged since HEAD; return the git state."""
    state = git_state(root)
    if state["git_head"] is None:
        raise RuntimeError("not a git checkout: cannot show the code was committed first")
    wanted = [str(p) for p in paths]
    tracked = set((_git(root, "ls-files", "--", *wanted) or "").splitlines())
    bad = [p for p in wanted if p not in tracked or p in state["git_changed_paths"]]
    if bad:
        raise RuntimeError(f"commit these before running: {bad}")
    return state


def archive_previous_run(manifest: dict, when_utc: str) -> bool:
    """Move an earlier run's scoring and evaluation records to ``previous_runs``.

    Called only when the grouped split is created in a data/ directory that has none (a
    fresh clone, or data/ emptied for a full re-run), so that run starts its own record and
    the evaluation set's "scored once" check counts its own scoring events. The earlier
    records stay in the manifest, unchanged. A re-score in the same data/ directory keeps
    the split, so it still appends a second scoring event and the evaluation script
    refuses to run. Returns whether anything was archived.
    """
    old = {k: manifest.pop(k) for k in RUN_KEYS if k in manifest}
    if not old:
        return False
    manifest.setdefault("previous_runs", []).append(
        {
            "archived_utc": when_utc,
            "reason": "the split was created in a data/ directory without one (a fresh "
            "run); these records belong to the run before it",
            **old,
        }
    )
    return True
