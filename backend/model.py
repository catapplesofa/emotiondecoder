from typing import Any, Callable

# A zero-shot classifier: called as classifier(text, labels, multi_label=True)
# and returning {"labels": [...], "scores": [...]}, like a transformers pipeline.
Classifier = Callable[..., dict[str, Any]]


def load_classifier(model_name: str) -> Classifier:
    """Load the zero-shot classification pipeline (slow: downloads weights on first run)."""
    # Imported here so the API and its tests can start without loading torch.
    from transformers import pipeline

    return pipeline("zero-shot-classification", model=model_name)


LABELS = [
    # === Core Emotional Drivers ===
    "😨 Fear response: feeling anxious or defensive due to perceived threat or insecurity",
    "😳 Shame reaction: withdrawing or feeling inadequate due to self-judgment",
    "😠 Anger defense: reacting with irritation or frustration to protect oneself",
    "😢 Sadness or loss response: low energy or heaviness linked to disappointment or loss",
    "😵 Overwhelm: mental or emotional overload from excessive demands",
    "🥺 Loneliness or attachment distress: emotional discomfort from perceived disconnection",
    "😒 Jealousy or comparison distress: discomfort triggered by perceived threat to status or relationships",
    "😰 Uncertainty anxiety: stress caused by ambiguity or lack of control",

    # === Coping Patterns ===
    "🏃‍♂️ Avoidance coping: delaying or distracting oneself from stressful tasks",
    "🤝 People-pleasing: prioritizing others' approval over personal needs",
    "📋 Control-seeking: attempting to reduce anxiety by excessive planning or organizing",
    "🤐 Emotional suppression: pushing away feelings instead of processing them",
    "🚪 Withdrawal: pulling back socially or emotionally in response to stress",
    "🔄 Rumination: repetitive negative thinking about past mistakes or worries",
    "✨ Perfectionism: setting overly high standards to avoid criticism or failure",
    "⚠️ Self-sabotage: behaviors that undermine goals due to internal conflict",

    # === Cognitive Mechanisms ===
    "🤯 Cognitive distortion: irrational or exaggerated thinking patterns",
    "💣 Catastrophizing: expecting the worst possible outcome",
    "⚫⚪ Black-and-white thinking: viewing situations as all-or-nothing extremes",
    "👀 Mind reading: assuming others have negative thoughts or intentions without evidence",
]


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
