import csv
import json
from pathlib import Path

import pytest

import run_eval
from emoeval import classifiers
from emoeval.data import load_labels, load_rows

REPO = Path(__file__).resolve().parents[2]


def test_real_data_loads_and_matches_shared_labels():
    labels = load_labels()
    rows = load_rows(labels=labels)
    assert len(labels) == 20 and len(rows) == 208
    shared = json.loads((REPO / "shared" / "labels.json").read_text())["labels"]
    assert sorted(l.model_label for l in labels) == sorted(
        f'{l["emoji"]} {l["name"]}: {l["description"]}' for l in shared)
    assert {r.split for r in rows} == {"dev", "test"}


def test_bad_label_in_data_is_rejected(tmp_path):
    bad = tmp_path / "rows.csv"
    bad.write_text("id,text,primary,also_present,split\nx,hello,not_a_label,,dev\n")
    with pytest.raises(ValueError, match="unknown label"):
        load_rows(bad)


def test_label_formats():
    label = next(l for l in load_labels() if l.slug == "avoidance_coping")
    assert classifiers.label_text(label, "app").startswith("🏃")
    assert classifiers.label_text(label, "name_desc") == \
        "Avoidance coping: delaying or distracting oneself from stressful tasks"
    assert classifiers.label_text(label, "name") == "Avoidance coping"


def test_random_is_reproducible():
    labels = load_labels()
    a = classifiers.build("random", labels, seed=3).score(["x", "y"])
    b = classifiers.build("random", labels, seed=3).score(["x", "y"])
    assert a == b and len(a[0]) == 20


def test_overlap_prefers_label_whose_words_appear():
    labels = load_labels()
    clf = classifiers.build("overlap", labels)
    [scores] = clf.score(["I keep setting overly high standards to avoid any criticism"])
    assert max(scores, key=scores.get) == "perfectionism"


def test_unknown_spec_is_rejected():
    with pytest.raises(ValueError, match="unknown classifier"):
        classifiers.build("zeroshot", load_labels())   # missing model id


def test_run_eval_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "EVAL_DIR", tmp_path)
    run_eval.main(["random"])
    [run_dir] = [p for p in (tmp_path / "results").iterdir() if p.is_dir()]
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["n_dev"] + metrics["n_test"] == 208
    assert set(metrics) >= {"dev", "test", "classifier", "ms_per_item"}
    assert len((run_dir / "predictions.jsonl").read_text().splitlines()) == 208
    summary = list(csv.DictReader(open(tmp_path / "results" / "summary.csv")))
    assert [r["split"] for r in summary] == ["dev", "test"]

    # Recomputing from saved predictions gives the same numbers.
    run_eval.main(["--from-predictions", str(run_dir / "predictions.jsonl")])
    again = json.loads((run_dir / "metrics.json").read_text())
    assert again["test"]["top1_accuracy"] == metrics["test"]["top1_accuracy"]
