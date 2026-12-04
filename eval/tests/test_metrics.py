import pytest

from emoeval.data import Row
from emoeval.metrics import (
    APP_RULE, confusion, expected_calibration_error, predict_set, ranked, ranking_metrics,
    set_metrics, tune_threshold,
)

SLUGS = ["a", "b", "c"]
ROWS = [
    Row("r1", "t", "a", ("b",), "dev"),   # gold {a, b}
    Row("r2", "t", "b", (), "dev"),       # gold {b}
    Row("r3", "t", "none", (), "dev"),    # gold {}
]
SCORES = {
    "r1": {"a": 0.9, "b": 0.6, "c": 0.1},
    "r2": {"a": 0.8, "b": 0.7, "c": 0.2},
    "r3": {"a": 0.3, "b": 0.2, "c": 0.1},
}


def test_ranked_breaks_ties_by_slug():
    assert ranked({"b": 0.5, "a": 0.5, "c": 0.9}) == ["c", "a", "b"]


def test_predict_set_rules():
    s = {"a": 1.0, "b": 0.7, "c": 0.69}
    assert predict_set(s, APP_RULE) == {"a", "b"}
    assert predict_set(s, ("threshold", 0.7)) == {"a", "b"}
    assert predict_set(s, ("threshold", 1.5)) == frozenset()
    with pytest.raises(ValueError):
        predict_set(s, ("other", 1))


def test_ranking_metrics_skip_none_rows():
    m = ranking_metrics(ROWS, SCORES)
    # r1: top1 a == primary a. r2: top1 a != primary b, but b is in the top 3.
    assert m == {"top1_accuracy": 0.5, "top3_accuracy": 1.0, "top1_any_gold": 0.5, "n_labeled": 2}


def test_set_metrics_threshold_worked_example():
    # threshold 0.65 -> r1 {a}, r2 {a, b}, r3 {}
    m = set_metrics(ROWS, SCORES, ("threshold", 0.65), SLUGS)
    # tp: r1 a, r2 b = 2.  fp: r2 a = 1.  fn: r1 b = 1.
    assert m["micro_precision"] == pytest.approx(2 / 3)
    assert m["micro_recall"] == pytest.approx(2 / 3)
    assert m["micro_f1"] == pytest.approx(2 / 3)
    # per label: a tp1 fp1 fn0 -> 2/3; b tp1 fp0 fn1 -> 2/3; c never gold or predicted -> excluded
    assert m["per_label"]["a"]["f1"] == pytest.approx(2 / 3)
    assert m["per_label"]["b"]["f1"] == pytest.approx(2 / 3)
    assert m["macro_f1"] == pytest.approx(2 / 3)
    assert m["none_accuracy"] == 1.0
    assert m["mean_labels_predicted"] == pytest.approx(1.0)


def test_app_rule_can_never_predict_none():
    m = set_metrics(ROWS, SCORES, APP_RULE, SLUGS)
    assert m["none_accuracy"] == 0.0


def test_tune_threshold_picks_best_macro_f1():
    t = tune_threshold(ROWS, SCORES, SLUGS)
    best = set_metrics(ROWS, SCORES, ("threshold", t), SLUGS)["macro_f1"]
    for other in (0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 0.9):
        assert set_metrics(ROWS, SCORES, ("threshold", other), SLUGS)["macro_f1"] <= best + 1e-12


def test_ece_perfect_and_overconfident():
    rows = [Row("x", "t", "a"), Row("y", "t", "a")]
    right = {"x": {"a": 1.0, "b": 0.0}, "y": {"a": 1.0, "b": 0.0}}
    assert expected_calibration_error(rows, right) == pytest.approx(0.0)
    half = {"x": {"a": 0.95, "b": 0.0}, "y": {"a": 0.0, "b": 0.95}}   # 95% confident, 50% right
    assert expected_calibration_error(rows, half) == pytest.approx(0.45)


def test_confusion_counts_top1_against_primary():
    assert confusion(ROWS, SCORES) == {("a", "a"): 1, ("b", "a"): 1}
