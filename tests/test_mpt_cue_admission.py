"""Exercise the actual production app, middleware and native admission."""
import asyncio
import base64
import hashlib
import json
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from src.serving import api, mpt_coach


TOKEN = "a" * 64
DIGEST = hashlib.sha256(TOKEN.encode()).hexdigest()
BODY = {"exercise": "Push-up", "set": 1, "sets": 3, "style": "Zen"}
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def production(monkeypatch):
    for name in ("AERYNZA_MPT_CUE_TOKEN_SHA256",
                 "AERYNZA_MPT_CONVERSATION_TOKEN_SHA256",
                 "ASCENSION_AI_TEST_TOKEN", "AERYNZA_AI_TEST_TOKEN",
                 "AERYNZA_AI_SERVICE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AERYNZA_AI_AUTH_MODE", "production")
    monkeypatch.setenv("ASCENSION_AI_REQUIRE_SIGNED_REQUESTS", "true")
    monkeypatch.setenv("ASCENSION_AI_SERVICE_TOKEN", "private-service-fixture")
    monkeypatch.setenv("ASCENSION_AI_TRUSTED_ISSUER", "aerynza-product")
    monkeypatch.setenv("ASCENSION_AI_SIGNING_KEY_ID", "current")
    monkeypatch.setenv("ASCENSION_AI_SERVICE_SHELLS", "ap")
    monkeypatch.setenv("ASCENSION_AI_SIGNING_KEY_BASE64", base64.b64encode(b"z" * 32).decode())
    monkeypatch.setenv("ASCENSION_AI_REPLAY_REDIS_URL", "redis://unreachable.invalid/0")
    monkeypatch.delenv("ASCENSION_AI_REPLAY_POSTGRES_URL", raising=False)
    monkeypatch.setattr(api.runtime, "load", lambda: None)
    calls = []

    class Model:
        output = "tempo"

        def create_chat_completion(self, **kwargs):
            calls.append(kwargs)
            return {"choices": [{"message": {"content": self.output}}]}

    model = Model()
    monkeypatch.setattr(api.runtime, "model", model)
    with TestClient(api.app) as client:
        yield client, calls, model


def send(client, *, token=TOKEN, body=BODY, path="/v1/mpt/cue"):
    return client.post(path, headers={"Authorization": f"Bearer {token}"}, json=body)


def test_default_production_refuses_before_model(production):
    client, calls, _ = production
    response = send(client)
    assert response.status_code == 503
    assert response.json() == {"error": "cue_unavailable"}
    assert response.headers["cache-control"] == "no-store"
    assert not calls


def test_own_credential_works_without_private_identity(production, monkeypatch):
    client, calls, _ = production
    monkeypatch.setenv("AERYNZA_MPT_CUE_TOKEN_SHA256", DIGEST)
    response = send(client)
    assert response.status_code == 200, response.text
    assert response.json() == {"focus": "tempo"}
    assert len(calls) == 1
    assert calls[0]["max_tokens"] == 8
    assert calls[0]["temperature"] == 0.0
    assert json.loads(calls[0]["messages"][-1]["content"]) == BODY
    assert all("private-service-fixture" not in m["content"]
               for m in calls[0]["messages"])
    assert "session" not in response.text
    assert "/v1/mpt/cue" not in api.app.openapi()["paths"]


@pytest.mark.parametrize("credential", [
    "ASCENSION_AI_SERVICE_TOKEN", "AERYNZA_AI_SERVICE_TOKEN",
    "ASCENSION_AI_TEST_TOKEN", "AERYNZA_AI_TEST_TOKEN",
])
def test_reused_general_or_evaluation_credential_refuses(production, monkeypatch, credential):
    client, calls, _ = production
    monkeypatch.setenv("AERYNZA_MPT_CUE_TOKEN_SHA256", DIGEST)
    monkeypatch.setenv(credential, TOKEN)
    assert send(client).status_code == 503
    assert not calls


def test_conversation_hash_cannot_be_reused(production, monkeypatch):
    client, calls, _ = production
    monkeypatch.setenv("AERYNZA_MPT_CUE_TOKEN_SHA256", DIGEST)
    monkeypatch.setenv("AERYNZA_MPT_CONVERSATION_TOKEN_SHA256", DIGEST)
    assert send(client).status_code == 503
    assert not calls


def test_cross_scope_tokens_never_authorize(production, monkeypatch):
    client, calls, _ = production
    monkeypatch.setenv("AERYNZA_MPT_CUE_TOKEN_SHA256", DIGEST)
    for token in ("", "b" * 64, "private-service-fixture"):
        assert send(client, token=token).status_code == 401
    for path in ("/chat", "/v1/memory/candidates", "/v1/intelligence",
                 "/v1/mpt/cue/extra", "/v1/mpt/cue/"):
        # No prefix or slash redirect can turn this credential into a private
        # capability, even when private signing configuration is unavailable.
        assert send(client, path=path).status_code == 401
    assert not calls


def test_exact_method_and_query_scope(production, monkeypatch):
    client, calls, _ = production
    monkeypatch.setenv("AERYNZA_MPT_CUE_TOKEN_SHA256", DIGEST)
    for method in ("GET", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"):
        assert client.request(method, "/v1/mpt/cue", headers=HEADERS).status_code == 405
    assert send(client, path="/v1/mpt/cue?user_id=fixture").status_code == 400
    assert not calls


@pytest.mark.parametrize("change", [
    {"memory": "private-fixture"}, {"context": {}}, {"user_id": "17"},
    {"exercise": "custom"}, {"set": True}, {"set": 4}, {"sets": 0},
    {"style": "custom"}, {"notes": "x" * 2048},
])
def test_bounded_schema_never_reaches_native_model(production, monkeypatch, change):
    client, calls, _ = production
    monkeypatch.setenv("AERYNZA_MPT_CUE_TOKEN_SHA256", DIGEST)
    response = send(client, body={**BODY, **change})
    assert response.status_code in (400, 413)
    assert "private-fixture" not in response.text
    assert not calls


def test_json_and_output_fail_closed(production, monkeypatch):
    client, calls, model = production
    monkeypatch.setenv("AERYNZA_MPT_CUE_TOKEN_SHA256", DIGEST)
    for content, content_type, status in (
        ("{}", "text/plain", 400), ("{", "application/json", 400),
        (" " * 1025, "application/json", 413),
    ):
        response = client.post("/v1/mpt/cue", headers={**HEADERS, "Content-Type": content_type},
                               content=content)
        assert response.status_code == status
    assert not calls
    model.output = "Unapproved arbitrary model text"
    response = send(client)
    assert response.status_code == 502
    assert response.json() == {"error": "cue_unavailable"}
    assert len(calls) == 1


def test_background_yields_to_foreground(production, monkeypatch):
    client, calls, _ = production
    monkeypatch.setenv("AERYNZA_MPT_CUE_TOKEN_SHA256", DIGEST)
    assert api.runtime.lock.acquire(blocking=False)
    try:
        response = send(client)
        assert response.status_code == 503
    finally:
        api.runtime.lock.release()
    assert not calls
    assert send(client).status_code == 200


def test_only_own_configuration_controls_stateless_capability(production, monkeypatch):
    client, calls, _ = production
    monkeypatch.setenv("AERYNZA_MPT_CUE_TOKEN_SHA256", DIGEST)
    monkeypatch.delenv("ASCENSION_AI_SERVICE_TOKEN", raising=False)
    monkeypatch.delenv("ASCENSION_AI_SIGNING_KEY_BASE64", raising=False)
    assert send(client).status_code == 200
    assert len(calls) == 1
    assert send(client, path="/v1/memory/candidates").status_code == 503


def test_slow_upload_deadline_and_chunked_size_bound(monkeypatch):
    monkeypatch.setenv("AERYNZA_MPT_CUE_TOKEN_SHA256", DIGEST)
    monkeypatch.delenv("AERYNZA_MPT_CONVERSATION_TOKEN_SHA256", raising=False)
    monkeypatch.setattr(mpt_coach, "_BODY_TIMEOUT_SECONDS", 0.02)
    calls = []

    def infer(*args, **kwargs):
        calls.append(args)
        return {"content": "tempo"}

    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(mpt_coach.make_mpt_coach_router(infer))

    async def slow():
        yield b"{"
        await asyncio.sleep(0.1)
        yield b"}"

    async def large():
        yield b" " * 600
        yield b" " * 600

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test") as client:
            for stream, status in ((slow(), 503), (large(), 413)):
                response = await client.post("/v1/mpt/cue", content=stream,
                    headers={**HEADERS, "Content-Type": "application/json"})
                assert response.status_code == status
        assert not calls

    asyncio.run(scenario())


@pytest.mark.parametrize("cancel", [False, True])
def test_timeout_or_disconnect_retains_busy_until_native_finishes(monkeypatch, cancel):
    monkeypatch.setenv("AERYNZA_MPT_CUE_TOKEN_SHA256", DIGEST)
    monkeypatch.delenv("AERYNZA_MPT_CONVERSATION_TOKEN_SHA256", raising=False)
    monkeypatch.setattr(mpt_coach, "_INFERENCE_TIMEOUT_SECONDS", 0.05)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    calls = []

    def infer(*args, **kwargs):
        calls.append(kwargs)
        entered.set()
        try:
            assert release.wait(2)
            return {"content": "tempo"}
        finally:
            finished.set()

    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(mpt_coach.make_mpt_coach_router(infer))

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test") as client:
            first = asyncio.create_task(client.post("/v1/mpt/cue", headers=HEADERS, json=BODY))
            assert await asyncio.to_thread(entered.wait, 1)
            if cancel:
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
            else:
                assert (await first).status_code == 503
            try:
                second = await client.post("/v1/mpt/cue", headers=HEADERS, json=BODY)
                assert second.status_code == 503
                assert len(calls) == 1
            finally:
                release.set()
            assert await asyncio.to_thread(finished.wait, 1)
            third = await client.post("/v1/mpt/cue", headers=HEADERS, json=BODY)
            assert third.status_code == 200
            assert len(calls) == 2

    asyncio.run(scenario())
