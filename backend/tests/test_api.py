import time

from config import Settings
from conftest import label_name, make_classifier


# --- /health -----------------------------------------------------------------

def test_health_ok_when_model_ready(client_for):
    client = client_for()
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "model": "test/no-baselines"}


def test_health_reports_loading_while_model_loads(client_for, release):
    def slow_loader(_name):
        release.wait(timeout=5)
        return make_classifier()

    client = client_for(loader=slow_loader, load_in_background=True)
    res = client.get("/health")
    assert res.status_code == 503
    assert res.json()["status"] == "loading"

    release.set()
    for _ in range(50):
        if client.get("/health").status_code == 200:
            break
        time.sleep(0.05)
    assert client.get("/health").json()["status"] == "ok"


def test_health_reports_load_failure(client_for):
    def broken_loader(_name):
        raise OSError("weights not found")

    client = client_for(loader=broken_loader)
    res = client.get("/health")
    assert res.status_code == 503
    assert res.json()["status"] == "error"
    assert "weights not found" in res.json()["error"]


# --- /analyze: success ---------------------------------------------------------

def test_analyze_returns_top_three_patterns_ranked(client_for):
    avoidance, overwhelm, fear = label_name(8), label_name(4), label_name(0)
    client = client_for(make_classifier({avoidance: 0.95, overwhelm: 0.7, fear: 0.5}))

    res = client.post("/analyze", json={"text": "I have been scrolling my phone for two hours"})

    assert res.status_code == 200
    patterns = res.json()["patterns"]
    assert [p["name"] for p in patterns] == [avoidance, overwhelm, fear]
    assert patterns[0] == {
        "name": avoidance,
        "description": "delaying or distracting oneself from stressful tasks",
        "rank": 1,
    }
    assert [p["rank"] for p in patterns] == [1, 2, 3]
    assert "score" not in patterns[0]   # percentages are no longer shown


def test_app_applies_the_models_label_correction(client_for, settings):
    # BART's baselines (shared/label_baselines.json) strongly favor Avoidance coping,
    # so a high raw Avoidance score counts for less once corrected.
    from dataclasses import replace
    from model import LABELS, corrected_scores, load_baselines

    avoidance, overwhelm, fear = label_name(8), label_name(4), label_name(0)
    raw = {avoidance: 0.95, overwhelm: 0.9, fear: 0.85}
    client = client_for(make_classifier(raw), app_settings=replace(settings, model_name="facebook/bart-large-mnli"))
    names = [p["name"] for p in client.post("/analyze", json={"text": "x"}).json()["patterns"]]

    scores = [raw.get(l.split(":", 1)[0], 0.01) for l in LABELS]
    adjusted = corrected_scores(LABELS, scores, load_baselines("facebook/bart-large-mnli"))
    expected = [l.split(":", 1)[0] for l in sorted(adjusted, key=lambda l: (-adjusted[l], l))[:3]]
    assert names == expected
    assert names[0] != avoidance


def test_analyze_strips_whitespace_before_classifying(client_for):
    seen = []
    inner = make_classifier()

    def recording_classifier(text, labels, multi_label=True):
        seen.append(text)
        return inner(text, labels, multi_label)

    client = client_for(recording_classifier)
    client.post("/analyze", json={"text": "   I skipped the party   "})
    assert seen == ["I skipped the party"]


# --- /analyze: input errors ------------------------------------------------------

def test_empty_text_is_rejected_with_readable_message(client_for):
    res = client_for().post("/analyze", json={"text": "   "})
    assert res.status_code == 422
    assert res.json() == {"detail": "Text must not be empty."}


def test_missing_text_field_is_rejected(client_for):
    res = client_for().post("/analyze", json={})
    assert res.status_code == 422
    assert res.json() == {"detail": "Missing required field: text."}


def test_non_string_text_is_rejected(client_for):
    res = client_for().post("/analyze", json={"text": 42})
    assert res.status_code == 422
    assert isinstance(res.json()["detail"], str)


def test_invalid_json_is_rejected(client_for):
    res = client_for().post(
        "/analyze", content="{not json", headers={"Content-Type": "application/json"}
    )
    assert res.status_code == 422
    assert res.json() == {"detail": "Request body must be valid JSON."}


def test_too_long_text_is_rejected(client_for):
    client = client_for(app_settings=Settings(max_text_length=10))
    res = client.post("/analyze", json={"text": "x" * 11})
    assert res.status_code == 422
    assert res.json() == {"detail": "Text must be under 10 characters."}


# --- /analyze: server-side failures ---------------------------------------------

def test_analyze_returns_503_while_model_loading(client_for, release):
    def slow_loader(_name):
        release.wait(timeout=5)
        return make_classifier()

    client = client_for(loader=slow_loader, load_in_background=True)
    res = client.post("/analyze", json={"text": "I keep checking my email"})
    assert res.status_code == 503
    assert "still loading" in res.json()["detail"]


def test_analyze_returns_503_when_model_failed_to_load(client_for):
    def broken_loader(_name):
        raise OSError("weights not found")

    res = client_for(loader=broken_loader).post("/analyze", json={"text": "I keep checking my email"})
    assert res.status_code == 503
    assert "unavailable" in res.json()["detail"]


def test_classifier_error_returns_generic_500_without_leaking_details(client_for):
    client = client_for(make_classifier(error=RuntimeError("CUDA out of memory at 0xdeadbeef")))
    res = client.post("/analyze", json={"text": "I cancelled plans again"})
    assert res.status_code == 500
    assert res.json() == {"detail": "Something went wrong while analyzing. Please try again."}
    assert "deadbeef" not in res.text


def test_error_responses_keep_cors_headers_so_the_browser_can_read_them(client_for):
    client = client_for(make_classifier(error=RuntimeError("boom")))
    origin = {"Origin": "http://localhost:5500"}
    for res in (
        client.post("/analyze", json={"text": "I cancelled plans again"}, headers=origin),  # 500
        client.post("/analyze", json={"text": " "}, headers=origin),  # 422
    ):
        assert res.headers.get("access-control-allow-origin") == "http://localhost:5500", res.status_code


def test_slow_analysis_times_out_with_504(client_for, release):
    client = client_for(
        make_classifier(delay=release),
        app_settings=Settings(inference_timeout_seconds=1),
    )
    res = client.post("/analyze", json={"text": "I reorganized my desk for the third time"})
    assert res.status_code == 504
    assert "took too long" in res.json()["detail"]


# --- CORS and request IDs --------------------------------------------------------

def test_cors_allows_configured_origin(client_for):
    res = client_for().options(
        "/analyze",
        headers={"Origin": "http://localhost:5500", "Access-Control-Request-Method": "POST"},
    )
    assert res.status_code == 200
    assert res.headers["access-control-allow-origin"] == "http://localhost:5500"


def test_cors_rejects_unknown_origin(client_for):
    res = client_for().options(
        "/analyze",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in res.headers


def test_response_includes_request_id(client_for):
    client = client_for()
    assert client.get("/health").headers["X-Request-ID"]
    res = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert res.headers["X-Request-ID"] == "abc123"


# --- serving the frontend in development --------------------------------------------

FRONTEND_DIR = str(__import__("pathlib").Path(__file__).resolve().parents[2] / "frontend")


def test_frontend_not_served_by_default(client_for):
    assert client_for().get("/app/").status_code == 404


def test_frontend_served_at_app_when_enabled(client_for):
    client = client_for(app_settings=Settings(serve_frontend_dir=FRONTEND_DIR))
    page = client.get("/app/")
    assert page.status_code == 200
    assert "What is your" in page.text
    assert client.get("/app/config.js").status_code == 200
    redirect = client.get("/app", follow_redirects=False)
    assert redirect.status_code in (301, 302, 307) and redirect.headers["location"].endswith("/app/")
    # The API keeps working alongside it.
    assert client.get("/health").status_code == 200


def test_frontend_dir_without_index_is_rejected(tmp_path):
    import pytest
    from main import create_app

    with pytest.raises(ValueError, match="index.html"):
        create_app(Settings(serve_frontend_dir=str(tmp_path)), loader=lambda _n: make_classifier())
