"""AI analysis: prompt payload, answer validation, model fallback and API-key rotation.

OpenRouter is never called: `_call` is replaced by a fake that scripts each response.
"""
from __future__ import annotations

import json
import os

import pytest

from app import ai_analysis
from app.activity import detect
from app.parsing import parse_sensor_csv

SAMPLES = os.path.join(os.path.dirname(__file__), "..", "..", "samples")
GOOD = {"overall_risk": "moderate", "risk_score": 55, "confidence": "medium", "iwgdf_risk_category": 1,
        "summary": "Walking session with left forefoot load concentration.", "key_findings": ["left met share 43%"],
        "left_foot": {"risk": "high", "findings": ["focal load"]}, "right_foot": {"risk": "low", "findings": []},
        "recommendations": ["foot check"], "data_quality_issues": []}


def ok(answer=GOOD, model="m"):
    return 200, json.dumps({"model": model, "choices": [{"message": {"content": json.dumps(answer)}}],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 50}})


def err(status, message):
    return status, json.dumps({"error": {"code": status, "message": message}})


@pytest.fixture
def session():
    rd = lambda n: open(os.path.join(SAMPLES, n), encoding="utf-8").read()  # noqa: E731
    left, right = parse_sensor_csv(rd("left_walking_normal.txt")), parse_sensor_csv(rd("right_walking_normal.txt"))
    return {"age": 60, "sex": "Male", "weight_kg": 75}, left, right, {"selected": "walking", "detected": detect(left, right)}


@pytest.fixture
def fake(monkeypatch):
    """Script responses per (model, key number); records the call order."""
    monkeypatch.setenv("OPENROUTER_API_KEYS", "k1,k2,k3")
    monkeypatch.setattr(ai_analysis, "load_settings", lambda: {"models": ["m1", "m2", "m3"], "request_timeout_s": 5,
                                                               "total_budget_s": 60, "model_skip_s": 600})
    ai_analysis._key_state.update(current=0, since=0.0, dead={})
    ai_analysis._model_skip.clear()
    script, calls = {}, []

    def _call(model, key, payload, settings, timeout, max_tokens=None):
        k = int(key[1:])
        calls.append((model, k))
        return script.get((model, k), script.get(model, ok(model=model)))
    monkeypatch.setattr(ai_analysis, "_call", _call)
    return script, calls


def test_payload_is_deidentified_summary(session):
    meta, left, right, act = session
    p = ai_analysis.build_payload({**meta, "name": None}, left, right, act)
    text = json.dumps(p)
    assert "patient_id" not in text and "name" not in p["patient_profile"]
    assert p["left_foot"]["readings"] == 60 and p["right_foot"]["skin_temperature_c"]["mean"] > 30
    assert p["activity"]["detected_from_data"] == "walking" and len(text) < 8000  # compact


def test_first_model_and_key_answer(fake, session):
    script, calls = fake
    out = ai_analysis.analyse(*session)
    assert out["result"]["overall_risk"] == "moderate" and out["keyNumber"] == 1 and calls == [("m1", 1)]


def test_key_switches_when_usage_is_exhausted_and_stays_switched(fake, session):
    script, calls = fake
    script[("m1", 1)] = err(402, "This request's maximum cost exceeds your available credits.")
    out = ai_analysis.analyse(*session)
    assert out["keyNumber"] == 2 and calls == [("m1", 1), ("m1", 2)]
    calls.clear()
    ai_analysis.analyse(*session)  # next request starts directly with key 2
    assert calls == [("m1", 2)]


def test_all_keys_exhausted_moves_to_next_model(fake, session):
    script, calls = fake
    for k in (1, 2, 3):
        script[("m1", k)] = err(402, "insufficient credits")
    out = ai_analysis.analyse(*session)
    assert out["requestedModel"] == "m2" and calls[:3] == [("m1", 1), ("m1", 2), ("m1", 3)]


def test_low_credit_retries_with_the_tokens_the_key_can_afford(fake, session, monkeypatch):
    script, calls = fake
    sent = []
    low = err(402, "This request requires more credits, or fewer max_tokens. You requested up to 4000 tokens, "
                   "but can only afford 2112.")
    fake_call = ai_analysis._call

    def _call(model, key, payload, settings, timeout, max_tokens=None):
        sent.append(max_tokens)
        if max_tokens is None and model == "m1":
            calls.append((model, int(key[1:])))
            return low
        return fake_call(model, key, payload, settings, timeout, max_tokens)
    monkeypatch.setattr(ai_analysis, "_call", _call)
    out = ai_analysis.analyse(*session)
    assert out["requestedModel"] == "m1" and out["keyNumber"] == 1 and sent == [None, 2062]
    assert [a["status"] for a in out["attempts"]] == ["HTTP 402", "ok"]
    # too little credit for a full answer -> no retry, next key as before
    assert ai_analysis._affordable_tokens(402, "but can only afford 656.") is None
    assert ai_analysis._affordable_tokens(500, "but can only afford 3000.") is None


def test_model_errors_and_bad_answers_fall_through_to_the_next_model(fake, session):
    script, calls = fake
    script["m1"] = err(500, "provider error")
    script["m2"] = (200, json.dumps({"choices": [{"message": {"content": "Sorry, I cannot help with that."}}]}))
    out = ai_analysis.analyse(*session)
    assert out["requestedModel"] == "m3" and [a["status"] for a in out["attempts"]] == ["HTTP 500", "bad answer", "ok"]


def test_invalid_key_is_skipped_on_later_requests(fake, session):
    script, calls = fake
    script[("m1", 1)] = err(401, "Invalid API key")
    ai_analysis.analyse(*session)
    calls.clear()
    ai_analysis.analyse(*session)
    assert ("m1", 1) not in calls


def test_everything_failing_raises_with_attempts(fake, session):
    script, calls = fake
    for m in ("m1", "m2", "m3"):
        script[m] = err(503, "unavailable")
    with pytest.raises(ai_analysis.AIAnalysisError) as e:
        ai_analysis.analyse(*session)
    assert len(e.value.attempts) == 3


def test_answer_validation():
    assert ai_analysis._parse_answer("```json\n" + json.dumps(GOOD) + "\n```")["risk_score"] == 55
    for bad in ({**GOOD, "overall_risk": "severe"}, {**GOOD, "risk_score": 150}, {**GOOD, "summary": ""}):
        with pytest.raises(ValueError):
            ai_analysis._parse_answer(json.dumps(bad))


def test_predict_with_ai_selected(client_factory, fake, session):
    script, calls = fake
    meta, left, right, act = session
    rd = lambda n: open(os.path.join(SAMPLES, n), encoding="utf-8").read()  # noqa: E731
    base = {"meta": meta, "left_csv": rd("left_walking_normal.txt"), "right_csv": rd("right_walking_normal.txt")}
    with client_factory() as c:
        assert "ai_analysis" not in c.post("/predict", json=base).json()["modelsUsed"]       # opt-in only
        only_ai = c.post("/predict", json={**base, "models": ["ai_analysis"]}).json()
        assert only_ai["overallStatus"] == "Moderate risk (AI analysis)" and only_ai["ai"]["result"]["risk_score"] == 55
        for m in ("m1", "m2", "m3"):
            script[m] = err(503, "down")
        mixed = c.post("/predict", json={**base, "models": ["isolation_forest", "ai_analysis"]}).json()
        assert mixed["ai"]["error"] and mixed["pattern"]["anomalyIndex"] is not None          # other models unaffected
        assert c.post("/predict", json={**base, "models": ["ai_analysis"]}).status_code == 503
        listed = {m["id"]: m for m in c.get("/models").json()}
        assert listed["ai_analysis"]["available"] is True


def test_requests_use_temperature_zero(monkeypatch, session):
    """Repeatable answers: the shipped config sends temperature 0 to OpenRouter."""
    sent = {}

    class FakeResp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return ok()[1].encode()

    def fake_urlopen(req, timeout=None):
        sent.update(json.loads(req.data))
        return FakeResp()
    monkeypatch.setenv("OPENROUTER_API_KEYS", "k1")
    monkeypatch.setattr(ai_analysis.urllib.request, "urlopen", fake_urlopen)
    ai_analysis._key_state.update(current=0, since=0.0, dead={})
    ai_analysis._model_skip.clear()
    ai_analysis.analyse(*session)
    assert sent["temperature"] == 0 and ai_analysis.load_settings()["temperature"] == 0
