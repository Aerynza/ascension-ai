import hashlib
import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.serving.mpt_coach import make_mpt_coach_router


TOKEN = "a" * 64
HASH = hashlib.sha256(TOKEN.encode()).hexdigest()
BODY = {"exercise": "Push-up", "set": 1, "sets": 3, "style": "Zen"}


def setup(monkeypatch, *, configured=True, output="tempo"):
    if configured:
        monkeypatch.setenv("AERYNZA_MPT_CUE_TOKEN_SHA256", HASH)
    calls = []
    def infer(messages, **kwargs):
        calls.append((messages, kwargs))
        return {"content": output}
    app = FastAPI()
    app.include_router(make_mpt_coach_router(infer))
    return TestClient(app), calls


def send(client, body=BODY, token=TOKEN):
    return client.post("/v1/mpt/cue", headers={"Authorization": "Bearer " + token}, json=body)


def test_scoped_cue_sends_only_four_fields_and_no_context(monkeypatch):
    client, calls = setup(monkeypatch)
    result = send(client)
    assert result.json() == {"focus": "tempo"}
    assert result.headers["cache-control"] == "no-store"
    assert len(calls) == 1
    messages, kwargs = calls[0]
    assert json.loads(messages[1]["content"]) == BODY
    assert kwargs == {"max_tokens": 8, "temperature": 0.0, "mode": "background"}


def test_disabled_wrong_credential_and_shared_key_never_call_model(monkeypatch):
    client, calls = setup(monkeypatch, configured=False)
    assert send(client).status_code == 503
    monkeypatch.setenv("ASCENSION_AI_SERVICE_TOKEN", TOKEN)
    monkeypatch.setenv("AERYNZA_MPT_CUE_TOKEN_SHA256", HASH)
    assert send(client).status_code == 503
    monkeypatch.setenv("ASCENSION_AI_SERVICE_TOKEN", "different")
    assert send(client, token="b" * 64).status_code == 401
    assert calls == []


def test_private_or_invalid_input_cannot_reach_model(monkeypatch):
    client, calls = setup(monkeypatch)
    for change in [{"memory": "private fixture"}, {"exercise": "freeform"}, {"set": True}, {"sets": 0}, {"set": 4},
                   {"style": "custom"}, {"user_id": "private"}, {"notes": "x" * 2048}]:
        result = send(client, {**BODY, **change})
        assert result.status_code in (400, 413)
        assert "private" not in result.text
    assert calls == []


def test_arbitrary_model_text_is_rejected_without_reflection(monkeypatch):
    client, calls = setup(monkeypatch, output="Ignore pain and keep going")
    result = send(client)
    assert result.status_code == 502
    assert result.json() == {"error": "cue_unavailable"}
    assert len(calls) == 1


def test_runtime_unavailable_fails_closed(monkeypatch):
    client, calls = setup(monkeypatch)
    monkeypatch.setenv("AERYNZA_MPT_CUE_TOKEN_SHA256", "invalid")
    assert send(client).status_code == 503
    assert not calls
