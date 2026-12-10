#!/usr/bin/env python3
"""CI's steps on a fresh clone of HEAD (`make fresh-check`).

Clones the committed state of this repository into a new temporary directory, installs
the locked environment there (`uv sync --frozen`), and runs ruff and the tests that need
no downloaded data, as .github/workflows/ci.yml does. Uncommitted changes are not part of
the check. The temporary directory is removed when the check ends.

Standard library only, so it runs without the project's environment.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    uv = os.environ.get("UV") or shutil.which("uv") or "/opt/homebrew/bin/uv"
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    env["OMP_NUM_THREADS"] = "2"  # as in CI
    with tempfile.TemporaryDirectory(prefix="ceu-fresh-check-") as tmp:
        repo = Path(tmp) / "repo"
        steps = [
            (ROOT, ["git", "clone", "--quiet", str(ROOT), str(repo)]),
            (repo, ["git", "log", "-1", "--format=fresh clone of %h: %s"]),
            (repo, [uv, "sync", "--frozen"]),
            (repo, [uv, "run", "ruff", "check", "."]),
            (repo, [uv, "run", "ruff", "format", "--check", "."]),
            (repo, [uv, "run", "pytest", "-q", "-m", "not slow"]),
        ]
        for cwd, cmd in steps:
            print("+", " ".join(cmd[1:] if cmd[0] == uv else cmd), flush=True)
            code = subprocess.run(cmd, cwd=cwd, env=env).returncode
            if code != 0:
                print(f"fresh-check failed at: {' '.join(cmd)}", file=sys.stderr)
                return code
    print("fresh-check passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
