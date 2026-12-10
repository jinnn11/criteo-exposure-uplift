"""Git state recorded with scoring and evaluation events.

Each event that touches the evaluation set stores the commit it ran from and whether
the working tree differed from it, so the order "code committed, then run" can be
checked from the repository alone (``docs/decisions.md``, Day 3 provenance).
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path

from ceu.config import ROOT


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
