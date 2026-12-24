"""Dedicated local evaluation access must never become production authority."""
import pytest
from fastapi.testclient import TestClient

from src.serving import api

CODE = "synthetic-evaluation-code"
SERVICE = "synthetic-service-secret"


@pytest.fixture
def client(monkeypatch):
    for name in ("RENDER", "AERYNZA_AI_ENV", "ASCENSION_AI_ENV",
                 "AERYNZA_AI_AUTH_MODE", "AERYNZA_AI_SERVICE_TOKEN",
                 "AERYNZA_AI_ENABLE_DEVICE_ROUTES", "ASCENSION_AI_ENABLE_DEVICE_ROUTES",
                 "AERYNZA_AI_ENABLE_PROVIDER_ROUTES", "ASCENSION_AI_ENABLE_PROVIDER_ROUTES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ASCENSION_AI_AUTH_MODE", "development")
    monkeypatch.setenv("ASCENSION_AI_TEST_TOKEN", CODE)
    monkeypatch.setenv("ASCENSION_AI_SERVICE_TOKEN", SERVICE)
    monkeypatch.setattr(api.runtime, "load", lambda: None)
    with TestClient(api.app) as value:
        yield value


def auth(token=CODE):
    return {"Authorization": f"Bearer {token}"}


def payload(**extra):
    return {"shell": "ap", "messages": [{"role": "user", "content":
            "I have severe chest pain and cannot breathe."}], **extra}


def test_connect_requires_separate_code_and_does_not_echo_it(client):
    assert client.get("/v1/lab/access").status_code == 401
    assert client.get("/v1/lab/access", headers=auth("wrong")).status_code == 401
    assert client.get("/v1/lab/access", headers=auth(SERVICE)).status_code == 401
    response = client.get("/v1/lab/access", headers=auth())
    assert response.status_code == 200
    assert response.json()["scope"] == "standalone_evaluation"
    assert CODE not in response.text


@pytest.mark.parametrize("path", ["/chat", "/v1/stream"])
def test_real_conversation_handlers_accept_local_code(client, path):
    response = client.post(path, headers=auth(), json=payload())
    assert response.status_code == 200
    if path.endswith("stream"):
        assert "event: token" in response.text
        assert "event: done" in response.text
    else:
        assert response.json()["content"]
        assert response.json()["outside_provider"] is False


@pytest.mark.parametrize("path", ["/model/info", "/v1/readiness", "/v1/capability-report"])
def test_evaluation_cannot_read_private_metadata(client, path):
    assert client.get(path, headers=auth()).status_code == 401


@pytest.mark.parametrize("path,body", [
    ("/v1/session/context", {"session_id": "s", "context": {}}),
    ("/v1/windows/execute", {"action": "screenshot"}),
    ("/v1/android/execute", {"action": "home"}),
    ("/v1/iphone/execute", {"action": "list"}),
    ("/v1/media/generate", {"prompt": "a cat"}),
    ("/v1/retrieve", {"query": "private"}),
    ("/v1/intelligence", payload()),
])
def test_evaluation_cannot_use_service_routes(client, path, body):
    assert client.post(path, headers=auth(), json=body).status_code == 401


@pytest.mark.parametrize("extra", [{"session_id": "s"}, {"persist_context": True}])
def test_evaluation_cannot_use_session_cache(client, extra):
    assert client.post("/chat", headers=auth(), json=payload(**extra)).status_code == 403


@pytest.mark.parametrize("name", [
    "AERYNZA_AI_ENABLE_DEVICE_ROUTES", "ASCENSION_AI_ENABLE_DEVICE_ROUTES",
    "AERYNZA_AI_ENABLE_PROVIDER_ROUTES", "ASCENSION_AI_ENABLE_PROVIDER_ROUTES",
])
def test_actions_enabled_disables_evaluation(client, monkeypatch, name):
    monkeypatch.setenv(name, "1")
    assert not client.get("/health").json()["standalone_evaluation_enabled"]
    assert client.get("/v1/lab/access", headers=auth()).status_code == 404
    assert client.post("/chat", headers=auth(), json=payload()).status_code == 401


@pytest.mark.parametrize("code", ["", "short", SERVICE])
def test_missing_short_or_shared_credential_disables_evaluation(client, monkeypatch, code):
    monkeypatch.setenv("ASCENSION_AI_TEST_TOKEN", code)
    assert client.get("/v1/lab/access", headers=auth(code)).status_code == 404
    assert not client.get("/health").json()["standalone_evaluation_enabled"]


@pytest.mark.parametrize("name,value", [
    ("RENDER", "true"), ("ASCENSION_AI_AUTH_MODE", "production"),
    ("AERYNZA_AI_AUTH_MODE", "production"), ("AERYNZA_AI_ENV", "prod"),
])
def test_production_never_admits_evaluation(client, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert client.get("/v1/lab/access", headers=auth()).status_code == 404
    assert not client.get("/health").json()["standalone_evaluation_enabled"]
    assert client.post("/chat", headers=auth(), json=payload()).status_code != 200


def test_local_evaluation_does_not_need_service_secret(client, monkeypatch):
    monkeypatch.delenv("ASCENSION_AI_SERVICE_TOKEN")
    assert client.get("/v1/lab/access", headers=auth()).status_code == 200
    assert client.post("/chat", headers=auth(), json=payload()).status_code == 200
    assert client.get("/model/info", headers=auth()).status_code == 503
