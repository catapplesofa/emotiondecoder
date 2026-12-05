"""Label-bias correction.

Zero-shot models tend to score some labels high for almost any text (for
example, one model ranked "Sadness or loss" first for 105 of 139 test rows).
The correction measures each label's usual score and subtracts it, so labels
are ranked by how unusually high they score for *this* text.

    adjusted[label] = f(score[label]) - alpha * mean over reference texts of f(score[label])

where f is the identity ("prob" space) or the log-odds log(p / (1 - p)) ("logit"
space, often more stable when scores pile up near 0 or 1).

Reference texts:
  * "dev": the dev rows' texts. Uses only the texts, never their labels.
  * "neutral": a fixed list of everyday sentences (eval/data/neutral_texts.txt),
    a version of "contextual calibration". It needs no evaluation data, so the
    20 resulting numbers could ship with the app.

alpha (0..1) sets how much of the usual score to remove: 1 is the full
correction, 0 is none. A full correction can over-penalize labels a model
favors for good reason, so alpha can be tuned on dev (run_eval.py --tune-alpha).

Adjusted scores are no longer probabilities: the app's 70%-of-top rule and
calibration error (ECE) don't apply to them. Ranking metrics and the dev-tuned
threshold still do.
"""

import math

from .data import DATA_DIR

MODES = ("dev-mean", "dev-mean-logit", "neutral", "neutral-logit")
# Candidate alphas for --tune-alpha: 0.0, 0.1, ..., 1.0
ALPHA_GRID = tuple(round(i / 10, 1) for i in range(11))
_EPS = 1e-6


def load_neutral_texts(path=DATA_DIR / "neutral_texts.txt") -> list[str]:
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines()]
    return [l for l in lines if l and not l.startswith("#")]


def _transform(p: float, space: str) -> float:
    if space == "prob":
        return p
    if space == "logit":
        p = min(max(p, _EPS), 1 - _EPS)
        return math.log(p / (1 - p))
    raise ValueError(f"space must be 'prob' or 'logit', got {space!r}")


def baselines(reference: list[dict[str, float]], space: str = "prob") -> dict[str, float]:
    """Each label's average (transformed) score over the reference texts."""
    if not reference:
        raise ValueError("need at least one reference text to estimate label baselines")
    labels = reference[0].keys()
    return {l: sum(_transform(s[l], space) for s in reference) / len(reference) for l in labels}


def apply(scores: dict[str, float], base: dict[str, float], space: str = "prob",
          alpha: float = 1.0) -> dict[str, float]:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    return {l: _transform(v, space) - alpha * base[l] for l, v in scores.items()}


def parse_mode(mode: str) -> tuple[str, str]:
    """'dev-mean-logit' -> ('dev', 'logit'); 'neutral' -> ('neutral', 'prob')."""
    if mode not in MODES:
        raise ValueError(f"--debias must be one of {MODES}, got {mode!r}")
    source = "dev" if mode.startswith("dev") else "neutral"
    return source, ("logit" if mode.endswith("logit") else "prob")
