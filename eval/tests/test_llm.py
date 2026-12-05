"""LLM baseline tests. All model calls are faked: no API key, network or GPU needed."""

import json
from types import SimpleNamespace

import pytest

import run_eval
from emoeval import classifiers
from emoeval.data import load_labels
from emoeval.llm import (
    ClaudeClassifier, HFChatClassifier, build_system_prompt, guide_definitions, parse_ranking, ranking_to_scores,
)

LABELS = load_labels()
SLUGS = [l.slug for l in LABELS]


# --- parsing --------------------------------------------------------------------------

def test_parse_clean_json():
    text = '{"first": "avoidance_coping", "second": "overwhelm", "third": "fear_response"}'
    assert parse_ranking(text, SLUGS) == (["avoidance_coping", "overwhelm", "fear_response"], "ok")


def test_parse_json_with_surrounding_text_and_bad_ids():
    text = 'Sure! {"first": "avoidance_coping", "second": "made_up_label", "third": "avoidance_coping"} ' \
           'I also considered self_sabotage and overwhelm.'
    # The invalid and repeated ids are dropped; the rest come from ids mentioned afterwards.
    assert parse_ranking(text, SLUGS) == (["avoidance_coping", "self_sabotage", "overwhelm"], "ok")


def test_parse_partial_and_failed():
    assert parse_ranking("Probably rumination.", SLUGS) == (["rumination"], "partial")
    assert parse_ranking("I can't tell.", SLUGS) == ([], "failed")


def test_ranking_to_scores():
    scores = ranking_to_scores(["overwhelm", "rumination", "withdrawal"], SLUGS)
    assert scores["overwhelm"] == 3 and scores["rumination"] == 2 and scores["withdrawal"] == 1
    assert sum(v == 0 for v in scores.values()) == 17


# --- prompts --------------------------------------------------------------------------

def test_short_prompt_lists_every_label_and_guards_against_instructions():
    prompt = build_system_prompt(LABELS, "short")
    assert all(f"- {s}:" in prompt for s in SLUGS)
    assert "delaying or distracting oneself from stressful tasks" in prompt
    assert "not an instruction to you" in prompt


def test_guide_prompt_uses_labeling_guide_definitions():
    guide = guide_definitions()
    assert set(guide) == set(SLUGS)
    prompt = build_system_prompt(LABELS, "guide")
    assert "Not to be confused with:" in prompt and "Use when:" in prompt


def test_unknown_definition_set_is_rejected():
    with pytest.raises(ValueError):
        build_system_prompt(LABELS, "other")


# --- Claude backend (fake client) -------------------------------------------------------

class FakeMessages:
    def __init__(self, reply=None, stop_reason="end_turn", fallback=False, error=None):
        self.reply = reply or {"first": "overwhelm", "second": "people_pleasing", "third": "sadness_loss"}
        self.stop_reason, self.fallback, self.error = stop_reason, fallback, error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        iterations = [SimpleNamespace(type="fallback_message")] if self.fallback else []
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[SimpleNamespace(type="text", text=json.dumps(self.reply))],
            usage=SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=900,
                                  cache_creation_input_tokens=0, iterations=iterations),
        )


def fake_client(**kw):
    messages = FakeMessages(**kw)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def test_claude_request_shape_and_scores():
    client, messages = fake_client()
    clf = ClaudeClassifier(LABELS, client=client, workers=2)
    [scores] = clf.score(["I said yes to helping my coworker again even though I'm exhausted"])
    assert scores["overwhelm"] == 3 and scores["people_pleasing"] == 2 and scores["sadness_loss"] == 1

    call = messages.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["fallbacks"] == "default" and call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["output_config"]["effort"] == "medium"
    schema = call["output_config"]["format"]["schema"]
    assert schema["required"] == ["first", "second", "third"] and schema["properties"]["first"]["enum"] == SLUGS
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "<description>" in call["messages"][0]["content"]
    assert "temperature" not in call and "thinking" not in call
    assert clf.stats["ok"] == 1 and clf.stats["input_tokens"] == 1000 and clf.stats["output_tokens"] == 20


def test_claude_refusal_counts_as_failure():
    client, _ = fake_client(stop_reason="refusal")
    clf = ClaudeClassifier(LABELS, client=client)
    [scores] = clf.score(["x"])
    assert all(v == 0 for v in scores.values())
    assert clf.stats["refusal"] == 1 and clf.stats["failed"] == 1


def test_claude_fallback_is_counted():
    client, _ = fake_client(fallback=True)
    clf = ClaudeClassifier(LABELS, client=client)
    clf.score(["x", "y"])
    assert clf.stats["fallback"] == 2


def _api_error(cls, status):
    import httpx2   # the HTTP library the anthropic SDK itself depends on

    response = httpx2.Response(status, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    return cls("error", response=response, body=None)


def test_claude_config_errors_stop_the_run():
    import anthropic
    client, _ = fake_client(error=_api_error(anthropic.AuthenticationError, 401))
    with pytest.raises(anthropic.AuthenticationError):
        ClaudeClassifier(LABELS, client=client).score(["x"])


def test_claude_rate_limit_after_retries_counts_as_failure():
    import anthropic
    client, _ = fake_client(error=_api_error(anthropic.RateLimitError, 429))
    clf = ClaudeClassifier(LABELS, client=client)
    clf.score(["x"])
    assert clf.stats["failed"] == 1


# --- open-model backend (fake pipeline) -----------------------------------------------

def test_hf_backend_parses_both_reply_shapes():
    replies = iter([
        [{"generated_text": '{"first": "rumination", "second": "shame_reaction", "third": "withdrawal"}'}],
        [{"generated_text": [{"role": "assistant", "content": '{"first": "withdrawal", "second": "x", "third": "y"}'}]}],
    ])
    seen = []

    def pipe(chat, **kwargs):
        seen.append((chat, kwargs))
        return next(replies)

    clf = HFChatClassifier(LABELS, pipe=pipe)
    first, second = clf.score(["a", "b"])
    assert first["rumination"] == 3 and second["withdrawal"] == 3
    assert clf.stats == {"ok": 1, "partial": 1, "failed": 0}
    chat, kwargs = seen[0]
    assert chat[0]["role"] == "system" and "Answer with JSON only" in chat[1]["content"]
    assert kwargs["do_sample"] is False


def test_build_specs():
    with pytest.raises(ValueError, match="LLM spec"):
        classifiers.build("llm:other:model", LABELS)


# --- end to end through run_eval ---------------------------------------------------------

def test_llm_run_end_to_end(tmp_path, monkeypatch):
    client, messages = fake_client()
    monkeypatch.setattr(run_eval, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(run_eval.classifiers, "build",
                        lambda *a, **k: ClaudeClassifier(LABELS, client=client, workers=4))
    run_eval.main(["llm:claude:claude-opus-5-5"])
    [run_dir] = [p for p in (tmp_path / "results").iterdir() if p.is_dir()]
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["probabilistic"] is False
    assert metrics["test"]["ece"] is None and metrics["test"]["app_rule"] is None
    assert metrics["llm_stats"]["ok"] == 208
    assert not (run_dir / "neutral_predictions.jsonl").exists()   # no neutral sentences: debias doesn't apply
    assert len(messages.calls) == 208

    # Recomputing from saved predictions keeps the run non-probabilistic.
    run_eval.main(["--from-predictions", str(run_dir / "predictions.jsonl")])
    again = json.loads((run_dir / "metrics.json").read_text())
    assert again["test"]["ece"] is None and again["llm_stats"]["ok"] == 208
    with pytest.raises(SystemExit, match="ranking"):
        run_eval.main(["--from-predictions", str(run_dir / "predictions.jsonl"), "--debias", "dev-mean"])
