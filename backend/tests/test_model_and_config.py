import pytest

from config import DEFAULT_ALLOWED_ORIGINS, Settings
from conftest import label_name, make_classifier
from model import LABELS, analyze_behavior, probability_band


@pytest.mark.parametrize(
    ("score", "band"),
    [(0.95, "Very strong"), (0.90, "Very strong"), (0.85, "Strong"), (0.80, "Strong"),
     (0.70, "Moderate"), (0.60, "Moderate"), (0.59, "Weak"), (0.0, "Weak")],
)
def test_probability_band_boundaries(score, band):
    assert probability_band(score) == band


def test_analyze_behavior_splits_name_and_description():
    shame = label_name(1)
    results = analyze_behavior("I avoided my friends", make_classifier({shame: 0.9}))
    assert results == [{
        "name": shame,
        "description": "withdrawing or feeling inadequate due to self-judgment",
        "score": 0.9,
        "band": "Very strong",
    }]


def test_analyze_behavior_sorts_by_score_and_rounds():
    a, b = label_name(2), label_name(3)
    results = analyze_behavior("text", make_classifier({a: 0.812345, b: 0.9}))
    assert [r["name"] for r in results] == [b, a]
    assert results[1]["score"] == 0.8123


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
