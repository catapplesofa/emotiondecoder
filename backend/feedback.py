"""Stores "Did this help?" votes as JSON lines.

Only the pattern name and the vote are kept; never the text the person wrote.
"""

import json
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


class FeedbackStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(self, pattern: str, helpful: bool, request_id: str | None = None) -> None:
        entry = {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "pattern": pattern,
            "helpful": helpful,
            "request_id": request_id,
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

    def summary(self) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = defaultdict(lambda: {"helpful": 0, "not_helpful": 0})
        with self._lock:
            if not self.path.exists():
                return {}
            lines = self.path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            counts[entry["pattern"]]["helpful" if entry["helpful"] else "not_helpful"] += 1
        return dict(counts)
