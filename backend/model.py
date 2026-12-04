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


def probability_band(score: float) -> str:
    if score >= 0.90:
        return "Very strong"
    elif score >= 0.80:
        return "Strong"
    elif score >= 0.60:
        return "Moderate"
    else:
        return "Weak"


def analyze_behavior(text: str, classifier: Classifier) -> list[dict]:
    result = classifier(text, LABELS, multi_label=True)
    max_score = max(result["scores"])

    filtered = [
        (label, score)
        for label, score in zip(result["labels"], result["scores"])
        if score >= max_score * 0.7
    ]

    structured_results = []
    for label, score in filtered:
        if ":" in label:
            name, description = label.split(":", 1)
        else:
            name, description = label, ""

        structured_results.append({
            "name": name.strip(),
            "description": description.strip(),
            "score": round(score, 4),
            "band": probability_band(score),
        })

    structured_results.sort(key=lambda x: x["score"], reverse=True)
    return structured_results
