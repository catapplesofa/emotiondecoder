"""Loads the label set and the hand-labeled evaluation rows."""

import csv
from dataclasses import dataclass, field
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = EVAL_DIR / "data"
NONE = "none"


@dataclass(frozen=True)
class Label:
    slug: str           # e.g. "avoidance_coping"
    group: str
    name: str           # e.g. "Avoidance coping"
    model_label: str    # exact string the app sends to the model, emoji included

    @property
    def emoji(self) -> str:
        return self.model_label.split(" ", 1)[0]

    @property
    def description(self) -> str:
        return self.model_label.split(":", 1)[1].strip()


@dataclass(frozen=True)
class Row:
    id: str
    text: str
    primary: str                       # a label slug, or "none"
    also_present: tuple[str, ...] = field(default_factory=tuple)
    split: str = "test"

    @property
    def is_none(self) -> bool:
        return self.primary == NONE

    @property
    def gold(self) -> frozenset[str]:
        """Every label that applies; empty for "none" rows."""
        return frozenset() if self.is_none else frozenset((self.primary, *self.also_present))


def load_labels(path: Path = DATA_DIR / "labels.csv") -> list[Label]:
    with open(path, newline="", encoding="utf-8") as f:
        return [Label(r["slug"], r["group"], r["name"], r["model_label"]) for r in csv.DictReader(f)]


def load_rows(path: Path = DATA_DIR / "handlabeled.csv", labels: list[Label] | None = None) -> list[Row]:
    slugs = {l.slug for l in (labels or load_labels())}
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            also = tuple(a for a in r["also_present"].split("|") if a)
            row = Row(r["id"], r["text"], r["primary"], also, r["split"])
            unknown = [s for s in (row.primary, *also) if s not in slugs | {NONE}]
            if unknown:
                raise ValueError(f"{row.id}: unknown label(s) {unknown}")
            if row.split not in ("dev", "test"):
                raise ValueError(f"{row.id}: split must be dev or test, got {row.split!r}")
            rows.append(row)
    return rows
