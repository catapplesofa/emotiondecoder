import json
import math

import pytest

import run_eval
from emoeval import debias
from emoeval.metrics import ranked


def test_correction_changes_the_ranking_worked_example():
    # "sad" scores high for every text; "pleasing" is usually low.
    reference = [{"sad": 0.8, "pleasing": 0.2}, {"sad": 0.8, "pleasing": 0.2}]
    base = debias.baselines(reference, "prob")
    assert base == pytest.approx({"sad": 0.8, "pleasing": 0.2})
    text = {"sad": 0.85, "pleasing": 0.60}
    assert ranked(text) == ["sad", "pleasing"]                        # raw: sadness first
    adjusted = debias.apply(text, base, "prob")
    assert adjusted == pytest.approx({"sad": 0.05, "pleasing": 0.40})
    assert ranked(adjusted) == ["pleasing", "sad"]                    # corrected: people-pleasing first


def test_logit_space():
    base = debias.baselines([{"a": 0.5}], "logit")
    assert base["a"] == pytest.approx(0.0)
    assert debias.apply({"a": 0.9}, base, "logit")["a"] == pytest.approx(math.log(9))
    # Scores of exactly 0 or 1 are clipped instead of producing infinities.
    assert math.isfinite(debias.apply({"a": 1.0}, base, "logit")["a"])


def test_parse_mode_and_errors():
    assert debias.parse_mode("dev-mean") == ("dev", "prob")
    assert debias.parse_mode("neutral-logit") == ("neutral", "logit")
    with pytest.raises(ValueError):
        debias.parse_mode("other")
    with pytest.raises(ValueError):
        debias.baselines([], "prob")


def test_neutral_texts_load():
    texts = debias.load_neutral_texts()
    assert len(texts) >= 20 and not any(t.startswith("#") for t in texts)


@pytest.mark.parametrize("mode", debias.MODES)
def test_debias_end_to_end(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(run_eval, "EVAL_DIR", tmp_path)
    run_eval.main(["random"])
    [run_dir] = [p for p in (tmp_path / "results").iterdir() if p.is_dir()]
    assert (run_dir / "neutral_predictions.jsonl").exists()

    run_eval.main(["--from-predictions", str(run_dir / "predictions.jsonl"), "--debias", mode])
    out = run_dir.with_name(f"{run_dir.name}__debias-{mode}")
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["debias"] == mode and metrics["classifier"].endswith(f"+debias({mode})")
    # Corrected scores aren't probabilities: no app rule, no calibration error.
    assert metrics["test"]["app_rule"] is None and metrics["test"]["ece"] is None
    assert metrics["test"]["top1_accuracy"] is not None
    assert len(json.loads((out / "label_baselines.json").read_text())) == 20


def test_neutral_mode_needs_neutral_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "EVAL_DIR", tmp_path)
    run_eval.main(["random"])
    [run_dir] = [p for p in (tmp_path / "results").iterdir() if p.is_dir()]
    (run_dir / "neutral_predictions.jsonl").unlink()   # like runs made before this version
    with pytest.raises(SystemExit, match="neutral_predictions"):
        run_eval.main(["--from-predictions", str(run_dir / "predictions.jsonl"), "--debias", "neutral"])


def test_error_analysis_runs_on_saved_predictions(tmp_path, monkeypatch, capsys):
    import error_analysis
    monkeypatch.setattr(run_eval, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(error_analysis, "EVAL_DIR", tmp_path)
    run_eval.main(["random"])
    [run_dir] = [p for p in (tmp_path / "results").iterdir() if p.is_dir()]
    error_analysis.main([f"A={run_dir}:neutral-logit", f"B={run_dir}"])
    out = capsys.readouterr().out
    assert "Gold label in the top 3, per label" in out and "Most common confusions" in out
    assert (tmp_path / "results" / "dev_misses.csv").exists()


def test_partial_correction_worked_example():
    # Matches the README example: usual scores Anger -1.6, Rumination -6.7 (log-odds).
    base = {"anger": -1.6, "rumination": -6.7}
    raw_logits = {"anger": -0.5, "rumination": -3.0}
    to_p = lambda x: 1 / (1 + math.exp(-x))   # noqa: E731
    scores = {k: to_p(v) for k, v in raw_logits.items()}
    full = debias.apply(scores, base, "logit", alpha=1.0)
    partial = debias.apply(scores, base, "logit", alpha=0.3)
    none = debias.apply(scores, base, "logit", alpha=0.0)
    assert ranked(full) == ["rumination", "anger"]
    assert ranked(partial) == ["anger", "rumination"]
    assert none == pytest.approx(raw_logits)
    assert partial["anger"] == pytest.approx(-0.5 + 0.3 * 1.6)


def test_alpha_must_be_between_0_and_1():
    with pytest.raises(ValueError):
        debias.apply({"a": 0.5}, {"a": 0.0}, "prob", alpha=1.5)


def test_tune_alpha_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "EVAL_DIR", tmp_path)
    run_eval.main(["random"])
    [run_dir] = [p for p in (tmp_path / "results").iterdir() if p.is_dir()]
    run_eval.main(["--from-predictions", str(run_dir / "predictions.jsonl"), "--debias", "neutral-logit", "--tune-alpha"])
    [out] = [p for p in (tmp_path / "results").iterdir() if p.name.endswith("-tuned")]
    metrics = json.loads((out / "metrics.json").read_text())
    grid = json.loads((out / "alpha_tuning.json").read_text())
    assert [g["alpha"] for g in grid] == list(debias.ALPHA_GRID)
    best = max(grid, key=lambda g: (round(g["dev_top3"], 9), round(g["dev_top1"], 9), g["alpha"]))
    assert metrics["alpha"] == best["alpha"] and metrics["alpha_tuned_on_dev"] is True


def test_alpha_flags_need_debias():
    with pytest.raises(SystemExit):
        run_eval.main(["random", "--tune-alpha"])
