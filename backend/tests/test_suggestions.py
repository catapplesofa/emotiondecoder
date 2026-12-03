import json
import re
from pathlib import Path

from model import LABELS

SUGGESTIONS = json.loads((Path(__file__).resolve().parents[1] / "data" / "suggestions.json").read_text())


def label_names():
    # "😨 Fear response: feeling anxious..." -> "Fear response"
    return [re.sub(r"^[^A-Za-z]+", "", label.split(":", 1)[0]).strip() for label in LABELS]


def test_every_label_has_exactly_one_suggestion_entry():
    assert sorted(SUGGESTIONS["labels"]) == sorted(label_names())


def test_entries_are_complete():
    for name, entry in SUGGESTIONS["labels"].items():
        assert entry["question"].strip(), name
        assert entry["practice"]["title"].strip() and entry["practice"]["text"].strip(), name
        assert entry["based_on"].strip(), name
        assert entry["learn_more"]["url"].startswith("https://"), name


def test_crisis_resources_present():
    crisis = SUGGESTIONS["crisis"]
    assert crisis["message"].strip()
    assert any("988" in r["contact"] for r in crisis["resources"])
