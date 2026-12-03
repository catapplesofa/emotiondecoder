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


# --- suggestions in /analyze ------------------------------------------------------

import json as _json  # noqa: E402

import pytest  # noqa: E402

from conftest import label_name, make_classifier  # noqa: E402
from suggestions import mentions_crisis, plain_name, suggestions_for  # noqa: E402


def test_plain_name_strips_emoji():
    assert plain_name("🏃‍♂️ Avoidance coping") == "Avoidance coping"
    assert plain_name("⚫⚪ Black-and-white thinking") == "Black-and-white thinking"


def test_analyze_returns_suggestions_for_top_two_patterns(client_for):
    avoidance, overwhelm, anxiety = label_name(8), label_name(4), label_name(7)
    client = client_for(make_classifier({avoidance: 0.95, overwhelm: 0.9, anxiety: 0.85}))

    body = client.post("/analyze", json={"text": "I keep putting off my essay"}).json()

    assert len(body["patterns"]) == 3
    assert [s["pattern"] for s in body["suggestions"]] == ["Avoidance coping", "Overwhelm"]
    first = body["suggestions"][0]
    assert first["question"] == SUGGESTIONS["labels"]["Avoidance coping"]["question"]
    assert first["practice"]["title"] == "The 5-minute start"
    assert first["learn_more"]["url"].startswith("https://")
    assert body["crisis"] is None


def test_suggestions_for_skips_unknown_patterns_and_respects_limit():
    patterns = [{"name": "Not a real pattern"}, {"name": "😨 Fear response"}, {"name": "💣 Catastrophizing"}]
    result = suggestions_for(patterns, SUGGESTIONS, limit=1)
    assert [s["pattern"] for s in result] == ["Fear response"]


# --- crisis check -------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "I want to kill myself",
    "honestly I don't want to be here anymore",
    "I don’t want to live like this",            # curly apostrophe
    "Sometimes I think everyone would be better off dead without me... I mean me",
    "I've been having suicidal thoughts",
    "I started cutting myself again",
    "I keep thinking about ending it all",
    "There's no reason to live",
    "I want to END MY LIFE",
])
def test_crisis_language_is_detected(text):
    assert mentions_crisis(text)


@pytest.mark.parametrize("text", [
    "I've been scrolling my phone for two hours",
    "I don't want to be here at this party",
    "This deadline is killing me",
    "I skipped the gym and felt bad about myself",
])
def test_ordinary_text_is_not_flagged(text):
    assert not mentions_crisis(text)


def test_crisis_response_skips_the_model_and_shows_resources(client_for):
    calls = []

    def classifier(text, labels, multi_label=True):
        calls.append(text)
        return make_classifier()(text, labels, multi_label)

    client = client_for(classifier)
    res = client.post("/analyze", json={"text": "I don't want to be alive anymore"})

    assert res.status_code == 200
    body = res.json()
    assert body["patterns"] == [] and body["suggestions"] == []
    assert any("988" in r["contact"] for r in body["crisis"]["resources"])
    assert calls == []


def test_crisis_resources_shown_even_while_model_is_loading(client_for, release):
    def slow_loader(_name):
        release.wait(timeout=5)
        return make_classifier()

    client = client_for(loader=slow_loader, load_in_background=True)
    res = client.post("/analyze", json={"text": "I want to kill myself"})
    assert res.status_code == 200
    assert res.json()["crisis"] is not None


# --- feedback -------------------------------------------------------------------------

def test_feedback_is_recorded_without_the_users_text(client_for, settings):
    client = client_for()
    assert client.post("/feedback", json={"pattern": "Overwhelm", "helpful": True}).json() == {"status": "recorded"}
    client.post("/feedback", json={"pattern": "Overwhelm", "helpful": False})
    client.post("/feedback", json={"pattern": "Rumination", "helpful": True})

    lines = [_json.loads(line) for line in open(settings.feedback_path)]
    assert len(lines) == 3
    assert set(lines[0]) == {"time", "pattern", "helpful", "request_id"}
    assert client.get("/feedback/summary").json() == {
        "Overwhelm": {"helpful": 1, "not_helpful": 1},
        "Rumination": {"helpful": 1, "not_helpful": 0},
    }


def test_feedback_rejects_unknown_pattern(client_for):
    res = client_for().post("/feedback", json={"pattern": "Made up", "helpful": True})
    assert res.status_code == 422
    assert res.json() == {"detail": "Unknown pattern."}


def test_feedback_requires_a_boolean_vote(client_for):
    res = client_for().post("/feedback", json={"pattern": "Overwhelm"})
    assert res.status_code == 422
    assert res.json() == {"detail": "Missing required field: helpful."}


def test_feedback_summary_empty_before_any_votes(client_for):
    assert client_for().get("/feedback/summary").json() == {}
