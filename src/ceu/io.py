"""JSON results I/O: atomic writes and keyed updates of results files."""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


def _default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Not JSON serializable: {type(o)}")


def _clean(o: Any) -> Any:
    """Replace non-finite floats by None so the JSON stays strict."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    return o


def write_json(obj: Any, dest: str | os.PathLike) -> None:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_clean(json.loads(json.dumps(obj, default=_default))), indent=2)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=dest.name, suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        fh.write(text + "\n")
    os.chmod(tmp, 0o644)  # mkstemp creates 0600 files
    os.replace(tmp, dest)


def read_json(src: str | os.PathLike) -> Any:
    with open(src) as fh:
        return json.load(fh)


def update_json(dest: str | os.PathLike, key: str, value: Any) -> None:
    """Set one top-level key of a JSON results file, keeping the other keys."""
    dest = Path(dest)
    obj = read_json(dest) if dest.exists() else {}
    obj[key] = value
    obj.setdefault("_meta", {})
    obj["_meta"][key] = {"written_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    write_json(obj, dest)
