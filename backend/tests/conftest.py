import sys
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Make backend/ importable as top-level modules, the same way uvicorn runs it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Settings  # noqa: E402
from main import create_app  # noqa: E402
from model import LABELS  # noqa: E402


def make_classifier(scores=None, error=None, delay=None):
    """A stand-in for the transformers pipeline with predictable output.

    `scores` maps a label's short name (text before the colon, emoji included)
    to a score; every other label gets 0.01.
    """
    scores = scores or {}

    def classifier(text, labels, multi_label=True):
        if delay is not None:
            delay.wait(timeout=5)
        if error is not None:
            raise error
        pairs = []
        for label in labels:
            name = label.split(":", 1)[0]
            pairs.append((label, scores.get(name, 0.01)))
        pairs.sort(key=lambda p: p[1], reverse=True)
        return {"sequence": text, "labels": [p[0] for p in pairs], "scores": [p[1] for p in pairs]}

    return classifier


def label_name(index):
    return LABELS[index].split(":", 1)[0]


@pytest.fixture
def settings(tmp_path):
    return Settings(
        # No baselines exist for this name, so API tests rank by raw scores;
        # the correction itself is tested in test_model_and_config.py.
        model_name="test/no-baselines",
        allowed_origins=["http://localhost:5500"],
        inference_timeout_seconds=2,
        feedback_path=str(tmp_path / "feedback.jsonl"),
    )


@pytest.fixture
def client_for(settings):
    """Build a TestClient around an app using the given stub classifier."""
    clients = []

    def build(classifier=None, loader=None, app_settings=None, load_in_background=False):
        loader = loader or (lambda _name: classifier or make_classifier())
        app = create_app(app_settings or settings, loader=loader, load_in_background=load_in_background)
        client = TestClient(app, raise_server_exceptions=False)
        client.__enter__()
        clients.append(client)
        return client

    yield build
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def release():
    """An event tests set to let a blocked stub loader or classifier finish."""
    event = threading.Event()
    yield event
    event.set()
