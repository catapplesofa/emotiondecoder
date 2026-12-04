"""Locates and reads the shared/ data files used by both the backend and the web page."""

import json
import os
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent


def shared_dir() -> Path:
    """The shared/ folder: SHARED_DATA_DIR if set, else next to this file
    (Hugging Face Space / Docker layout), else at the repository root."""
    override = os.getenv("SHARED_DATA_DIR")
    candidates = [Path(override)] if override else [_HERE / "shared", _HERE.parent / "shared"]
    for candidate in candidates:
        if (candidate / "labels.json").is_file():
            return candidate
    raise FileNotFoundError(f"Could not find shared data (labels.json) in: {', '.join(map(str, candidates))}")


def read_json(name: str) -> Any:
    return json.loads((shared_dir() / name).read_text(encoding="utf-8"))
