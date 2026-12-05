"""Classifiers under comparison. Each one scores every label for every text:

    clf.score(texts) -> list[dict[label slug, score]]

Specs, as used on the command line:
    random                      floor: random scores (seeded)
    overlap                     floor: word overlap between the text and each label's name + description
    zeroshot:<hf model id>      NLI zero-shot classification (what the app does), e.g. facebook/bart-large-mnli
    embedding:<hf model id>     cosine similarity of sentence embeddings, e.g. sentence-transformers/all-MiniLM-L6-v2
    llm:claude:<model id>       ask Claude for the top 3 (Anthropic API), e.g. llm:claude:claude-opus-5-5
    llm:hf:<hf model id>        ask an open chat model for the top 3, e.g. llm:hf:Qwen/Qwen3-4B-Instruct-2507

Heavy libraries (torch, transformers, sentence-transformers) are imported only
when a model-based classifier is built, so the floors and tests run without them.
"""

import math
import random
import re

from .data import Label

# How each label is written for the model.
#   app        "🏃‍♂️ Avoidance coping: delaying or distracting oneself..." (exactly what the app sends)
#   name_desc  "Avoidance coping: delaying or distracting oneself..."      (no emoji)
#   name       "Avoidance coping"
LABEL_FORMATS = ("app", "name_desc", "name")


def label_text(label: Label, fmt: str) -> str:
    if fmt == "app":
        return label.model_label
    if fmt == "name_desc":
        return f"{label.name}: {label.description}"
    if fmt == "name":
        return label.name
    raise ValueError(f"label format must be one of {LABEL_FORMATS}, got {fmt!r}")


class RandomClassifier:
    """Random scores. Any real method should clearly beat this."""

    def __init__(self, labels: list[Label], seed: int = 0):
        self.labels = labels
        self.rng = random.Random(seed)
        self.name = f"random(seed={seed})"

    def score(self, texts: list[str]) -> list[dict[str, float]]:
        return [{l.slug: self.rng.random() for l in self.labels} for _ in texts]


_STOPWORDS = set("""a an and are as at be by due for from in into is it its of on or
oneself one's others the their them they this to with without about after before""".split())


def _stem(word: str) -> str:
    for suffix in ("ing", "ness", "ion", "ed", "ly", "es", "s", "e"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def _content_words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOPWORDS and len(w) > 2}


class OverlapClassifier:
    """Floor baseline with no machine learning: how many (roughly stemmed) words a
    text shares with a label's name and description. Built only from the label
    definitions, never from the evaluation data."""

    def __init__(self, labels: list[Label], seed: int = 0):
        self.labels = labels
        self.words = {l.slug: _content_words(f"{l.name} {l.description}") for l in labels}
        # Tiny seeded jitter breaks ties (often all zeros) randomly rather than alphabetically.
        self.rng = random.Random(seed)
        self.name = "overlap"

    def score(self, texts: list[str]) -> list[dict[str, float]]:
        out = []
        for text in texts:
            words = _content_words(text)
            out.append({
                slug: len(words & lw) / math.sqrt(len(lw)) + self.rng.random() * 1e-6
                for slug, lw in self.words.items()
            })
        return out


def _device() -> int:
    try:
        import torch
        return 0 if torch.cuda.is_available() else -1
    except ImportError:
        return -1


class ZeroShotClassifier:
    """NLI zero-shot classification, scoring each label independently
    (multi_label=True), exactly like the app's backend."""

    def __init__(self, labels: list[Label], model: str, label_format: str = "app",
                 template: str = "This example is {}.", batch_size: int = 8):
        from transformers import pipeline

        self.labels = labels
        self.candidates = [label_text(l, label_format) for l in labels]
        self.by_text = {label_text(l, label_format): l.slug for l in labels}
        self.template = template
        self.batch_size = batch_size
        self.pipe = pipeline("zero-shot-classification", model=model, device=_device())
        self.name = f"zeroshot:{model} [labels={label_format}, template={template!r}]"

    def score(self, texts: list[str]) -> list[dict[str, float]]:
        results = self.pipe(texts, self.candidates, multi_label=True,
                            hypothesis_template=self.template, batch_size=self.batch_size)
        if isinstance(results, dict):
            results = [results]
        return [{self.by_text[lab]: float(s) for lab, s in zip(r["labels"], r["scores"])} for r in results]


class EmbeddingClassifier:
    """Cosine similarity between the text's embedding and each label's embedding,
    mapped from [-1, 1] to [0, 1]. These are similarities, not probabilities, so
    calibration error is not meaningful for this classifier."""

    def __init__(self, labels: list[Label], model: str, label_format: str = "name_desc"):
        from sentence_transformers import SentenceTransformer

        self.labels = labels
        self.model = SentenceTransformer(model, device="cuda" if _device() == 0 else "cpu")
        self.label_vecs = self.model.encode([label_text(l, label_format) for l in labels],
                                            normalize_embeddings=True)
        self.name = f"embedding:{model} [labels={label_format}]"

    def score(self, texts: list[str]) -> list[dict[str, float]]:
        vecs = self.model.encode(texts, normalize_embeddings=True)
        sims = vecs @ self.label_vecs.T
        return [{l.slug: (float(row[i]) + 1) / 2 for i, l in enumerate(self.labels)} for row in sims]


def build(spec: str, labels: list[Label], label_format: str | None = None,
          template: str | None = None, seed: int = 0, llm_definitions: str = "short", llm_effort: str = "medium"):
    kind, _, model = spec.partition(":")
    if kind == "llm":
        from .llm import ClaudeClassifier, HFChatClassifier

        backend, _, llm_model = model.partition(":")
        if backend == "claude":
            return ClaudeClassifier(labels, llm_model or "claude-opus-5-5", llm_definitions, llm_effort)
        if backend == "hf" and llm_model:
            return HFChatClassifier(labels, llm_model, llm_definitions)
        raise ValueError(f"unknown LLM spec {spec!r}; use llm:claude:<model id> or llm:hf:<hf model id>")
    if kind == "random":
        return RandomClassifier(labels, seed)
    if kind == "overlap":
        return OverlapClassifier(labels, seed)
    if kind == "zeroshot" and model:
        return ZeroShotClassifier(labels, model, label_format or "app", template or "This example is {}.")
    if kind == "embedding" and model:
        return EmbeddingClassifier(labels, model, label_format or "name_desc")
    raise ValueError(f"unknown classifier spec {spec!r}; see emoeval/classifiers.py for the options")
