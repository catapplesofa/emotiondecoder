import json
import math
import re
from pathlib import Path

import pytest

from config import DEFAULT_ALLOWED_ORIGINS, Settings
from conftest import label_name, make_classifier
from model import LABELS, analyze_behavior, corrected_scores, load_baselines


RANKING = json.loads((Path(__file__).resolve().parents[2] / "shared" / "test_cases" / "ranking_cases.json").read_text())


def _fixed(scores):
    return lambda text, labels, multi_label=True: {"labels": list(labels), "scores": scores}


def test_analyze_behavior_returns_top_three_with_rank_and_description():
    shame = label_name(1)
    scores = [0.01] * len(LABELS); scores[1] = 0.9
    results = analyze_behavior("I avoided my friends", _fixed(scores))
    assert len(results) == 3
    assert results[0] == {"name": shame, "description": "withdrawing or feeling inadequate due to self-judgment", "rank": 1}


def test_correction_worked_example():
    # Label A usually scores 0.8 (logit +1.386), label B usually 0.2 (logit -1.386).
    labels = ["😨 Fear response: a", "😳 Shame reaction: b"]
    base = {"space": "logit", "baselines": {"Fear response": math.log(4), "Shame reaction": -math.log(4)}}
    adjusted = corrected_scores(labels, [0.85, 0.6], base)
    assert adjusted[labels[0]] == pytest.approx(math.log(0.85 / 0.15) - math.log(4))
    assert adjusted[labels[1]] == pytest.approx(math.log(0.6 / 0.4) + math.log(4))
    assert adjusted[labels[1]] > adjusted[labels[0]]          # the usually-low label wins
    assert corrected_scores(labels, [0.85, 0.6], None) == {labels[0]: 0.85, labels[1]: 0.6}


@pytest.mark.parametrize("model", ["none", "facebook/bart-large-mnli", "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"])
def test_ranking_matches_shared_cases(model):
    base = None if model == "none" else load_baselines(model)
    for case in RANKING["cases"]:
        got = [p["name"] for p in analyze_behavior("x", _fixed(case["scores"]), base)]
        assert got == case["expected_top3"][model]


def test_baselines_cover_every_label_for_both_app_models():
    names = {re.sub(r"^[^A-Za-z]+", "", l.split(":", 1)[0]).strip() for l in LABELS}
    for model in ("facebook/bart-large-mnli", "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"):
        base = load_baselines(model)
        assert base["space"] == "logit" and set(base["baselines"]) == names
    assert load_baselines("some/unknown-model") is None


def test_every_label_has_a_name_and_description():
    for label in LABELS:
        name, description = label.split(":", 1)
        assert name.strip() and description.strip()


def test_settings_defaults(monkeypatch):
    for var in ("MODEL_NAME", "ALLOWED_ORIGINS", "MAX_TEXT_LENGTH", "INFERENCE_TIMEOUT_SECONDS",
                "MAX_CONCURRENT_INFERENCES", "LOG_LEVEL"):
        monkeypatch.delenv(var, raising=False)
    settings = Settings.from_env()
    assert settings.model_name == "facebook/bart-large-mnli"
    assert settings.allowed_origins == list(DEFAULT_ALLOWED_ORIGINS)
    assert settings.max_text_length == 2000


def test_settings_read_from_env(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://a.example, https://b.example ,")
    monkeypatch.setenv("INFERENCE_TIMEOUT_SECONDS", "45")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    settings = Settings.from_env()
    assert settings.allowed_origins == ["https://a.example", "https://b.example"]
    assert settings.inference_timeout_seconds == 45
    assert settings.log_level == "DEBUG"


@pytest.mark.parametrize("value", ["abc", "0", "-5"])
def test_settings_reject_bad_numbers(monkeypatch, value):
    monkeypatch.setenv("MAX_TEXT_LENGTH", value)
    with pytest.raises(ValueError, match="MAX_TEXT_LENGTH"):
        Settings.from_env()
