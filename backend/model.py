import math
import re
from typing import Any, Callable

from shared_data import read_json

# A zero-shot classifier: called as classifier(text, labels, multi_label=True)
# and returning {"labels": [...], "scores": [...]}, like a transformers pipeline.
Classifier = Callable[..., dict[str, Any]]


def load_classifier(model_name: str) -> Classifier:
    """Load the zero-shot classification pipeline (slow: downloads weights on first run)."""
    # Imported here so the API and its tests can start without loading torch.
    from transformers import pipeline

    return pipeline("zero-shot-classification", model=model_name)


# Defined in shared/labels.json so the web page's in-browser engine uses the
# exact same labels. Each is sent to the model as "<emoji> <name>: <description>".
LABELS = [f'{l["emoji"]} {l["name"]}: {l["description"]}' for l in read_json("labels.json")["labels"]]


# How many patterns the app shows, strongest first.
TOP_K = 3
_EPS = 1e-6


def _logit(p: float) -> float:
    p = min(max(p, _EPS), 1 - _EPS)
    return math.log(p / (1 - p))


def load_baselines(model_name: str) -> dict | None:
    """This model's label baselines from shared/label_baselines.json, or None if
    it has none (then labels are ranked by raw score, without correction)."""
    return read_json("label_baselines.json")["models"].get(model_name)


def corrected_scores(labels: list[str], scores: list[float], baselines: dict | None) -> dict[str, float]:
    """Each label's score minus its usual score on neutral sentences, so labels
    rank by how unusually high they score for this text. Mirrors
    eval/emoeval/debias.py and frontend/engine.js."""
    if baselines is None:
        return dict(zip(labels, scores))
    f = _logit if baselines["space"] == "logit" else (lambda p: p)
    base = baselines["baselines"]
    return {label: f(score) - base[_plain_name(label)] for label, score in zip(labels, scores)}


def _plain_name(label: str) -> str:
    """'😨 Fear response: feeling…' -> 'Fear response'"""
    return re.sub(r"^[^A-Za-z]+", "", label.split(":", 1)[0]).strip()


def analyze_behavior(text: str, classifier: Classifier, baselines: dict | None = None,
                     top_k: int = TOP_K) -> list[dict]:
    """The top_k patterns for this text, strongest first. Scores aren't returned:
    raw zero-shot scores overstate confidence, and corrected scores aren't
    percentages, so the app shows a ranking instead."""
    result = classifier(text, LABELS, multi_label=True)
    adjusted = corrected_scores(result["labels"], result["scores"], baselines)
    ranked = sorted(adjusted, key=lambda label: (-adjusted[label], label))[:top_k]
    patterns = []
    for rank, label in enumerate(ranked, start=1):
        name, _, description = label.partition(":")
        patterns.append({"name": name.strip(), "description": description.strip(), "rank": rank})
    return patterns
