"""Evaluation metrics. Every classifier gives each row a score per label; these
functions turn scores into predictions and compare them with the gold labels.

Two ways of turning scores into a predicted label set:
  * ("relative", 0.7): what the app does, keep labels scoring >= 0.7 x the top
    score. It always predicts at least one label, so it can never say "none".
  * ("threshold", t): keep labels scoring >= t. t is tuned on the dev split
    only (see tune_threshold), then applied unchanged to the test split.
"""

from collections import Counter
from typing import Iterable

from .data import Row

Scores = dict[str, float]          # label slug -> score
Rule = tuple[str, float]           # ("relative", 0.7) or ("threshold", t)
APP_RULE: Rule = ("relative", 0.7)


def ranked(scores: Scores) -> list[str]:
    """Label slugs from highest to lowest score (ties broken by slug, for stability)."""
    return sorted(scores, key=lambda s: (-scores[s], s))


def predict_set(scores: Scores, rule: Rule) -> frozenset[str]:
    kind, value = rule
    if kind == "relative":
        top = max(scores.values())
        return frozenset(s for s, v in scores.items() if v >= top * value)
    if kind == "threshold":
        return frozenset(s for s, v in scores.items() if v >= value)
    raise ValueError(f"unknown rule {rule!r}")


def _f1(tp: int, fp: int, fn: int) -> float:
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def set_metrics(rows: list[Row], scores: dict[str, Scores], rule: Rule, slugs: Iterable[str]) -> dict:
    """Multi-label precision / recall / F1 of predicted label sets against gold sets."""
    slugs = list(slugs)
    tp, fp, fn = Counter(), Counter(), Counter()
    none_rows = none_correct = 0
    sizes = []
    for row in rows:
        predicted = predict_set(scores[row.id], rule)
        sizes.append(len(predicted))
        if row.is_none:
            none_rows += 1
            none_correct += not predicted
        for s in predicted & row.gold:
            tp[s] += 1
        for s in predicted - row.gold:
            fp[s] += 1
        for s in row.gold - predicted:
            fn[s] += 1

    per_label = {}
    for s in slugs:
        support = tp[s] + fn[s]
        n_pred = tp[s] + fp[s]
        per_label[s] = {
            "support": support,
            "predicted": n_pred,
            "precision": tp[s] / n_pred if n_pred else 0.0,
            "recall": tp[s] / support if support else 0.0,
            "f1": _f1(tp[s], fp[s], fn[s]),
        }
    # Macro average over labels that appear in the gold data or the predictions;
    # a label absent from both says nothing about the model.
    active = [s for s in slugs if per_label[s]["support"] or per_label[s]["predicted"]]
    TP, FP, FN = sum(tp.values()), sum(fp.values()), sum(fn.values())
    return {
        "micro_precision": TP / (TP + FP) if TP + FP else 0.0,
        "micro_recall": TP / (TP + FN) if TP + FN else 0.0,
        "micro_f1": _f1(TP, FP, FN),
        "macro_f1": sum(per_label[s]["f1"] for s in active) / len(active) if active else 0.0,
        "none_accuracy": none_correct / none_rows if none_rows else None,
        "mean_labels_predicted": sum(sizes) / len(sizes) if sizes else 0.0,
        "per_label": per_label,
    }


def ranking_metrics(rows: list[Row], scores: dict[str, Scores]) -> dict:
    """Top-k accuracy on rows that have a primary label (``none`` rows are skipped)."""
    labeled = [r for r in rows if not r.is_none]
    if not labeled:
        return {"top1_accuracy": None, "top3_accuracy": None, "top1_any_gold": None, "n_labeled": 0}
    top1 = top3 = any_gold = 0
    for row in labeled:
        order = ranked(scores[row.id])
        top1 += order[0] == row.primary
        top3 += row.primary in order[:3]
        any_gold += order[0] in row.gold   # lenient: the top guess is the primary or an also_present label
    n = len(labeled)
    return {"top1_accuracy": top1 / n, "top3_accuracy": top3 / n, "top1_any_gold": any_gold / n, "n_labeled": n}


def expected_calibration_error(rows: list[Row], scores: dict[str, Scores], bins: int = 10) -> float | None:
    """How far the top score is from the actual top-1 accuracy, averaged over
    confidence bins. 0 is perfectly calibrated. Only meaningful for scores that
    behave like probabilities (zero-shot models), not similarity scores."""
    labeled = [r for r in rows if not r.is_none]
    if not labeled:
        return None
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for row in labeled:
        order = ranked(scores[row.id])
        confidence = min(max(scores[row.id][order[0]], 0.0), 1.0)
        buckets[min(int(confidence * bins), bins - 1)].append((confidence, order[0] == row.primary))
    total = len(labeled)
    ece = 0.0
    for bucket in buckets:
        if bucket:
            avg_conf = sum(c for c, _ in bucket) / len(bucket)
            accuracy = sum(ok for _, ok in bucket) / len(bucket)
            ece += len(bucket) / total * abs(avg_conf - accuracy)
    return ece


def tune_threshold(rows: list[Row], scores: dict[str, Scores], slugs: Iterable[str]) -> float:
    """The absolute threshold that maximizes macro-F1 on these rows (use dev only).
    Ties go to higher micro-F1, then to the higher threshold (fewer labels)."""
    slugs = list(slugs)
    candidates = sorted({round(v, 6) for row in rows for v in scores[row.id].values()})
    best = (-1.0, -1.0, 0.0)
    for t in candidates:
        m = set_metrics(rows, scores, ("threshold", t), slugs)
        key = (round(m["macro_f1"], 9), round(m["micro_f1"], 9), t)
        if key > best:
            best = key
    return best[2]


def confusion(rows: list[Row], scores: dict[str, Scores]) -> Counter:
    """(gold primary, predicted top-1) pair counts, for rows with a primary label."""
    return Counter((r.primary, ranked(scores[r.id])[0]) for r in rows if not r.is_none)


def evaluate_split(rows: list[Row], scores: dict[str, Scores], slugs: Iterable[str], threshold: float,
                   probabilistic: bool = True) -> dict:
    """``probabilistic=False`` for bias-corrected scores, which can be negative:
    the app's relative rule and calibration error don't apply to them."""
    slugs = list(slugs)
    return {
        "n_rows": len(rows),
        **ranking_metrics(rows, scores),
        "ece": expected_calibration_error(rows, scores) if probabilistic else None,
        "app_rule": set_metrics(rows, scores, APP_RULE, slugs) if probabilistic else None,
        "tuned_threshold": threshold,
        "threshold_rule": set_metrics(rows, scores, ("threshold", threshold), slugs),
    }
