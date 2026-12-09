"""Offline two-process verification of the real Aerynza signed HTTP gate.

Starts a private loopback Redis with temporary storage and uses two independent
ASGI workers. No external URL, provider, checkpoint, or real account is used.
Requires redis-server 7.x and the project's serving dependencies (plus httpx).
"""
import asyncio
import base64
from contextlib import contextmanager
import hashlib
import hmac
import json
import multiprocessing as mp
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
from tempfile import TemporaryDirectory
import time

import httpx
import redis

from src.serving.request_integrity import canonical_payload, payload_sha256

PATH = "/v1/retrieve"
PAYLOAD = {"shell": "ap", "query": "synthetic reminder", "context": {}}



async def exercised_upload(app, headers, mode):
    """Feed real ASGI chunks for normal, cut-off, slow, and oversized uploads."""
    raw = json.dumps(PAYLOAD).encode("utf-8")
    wire = [(k.lower().encode("ascii"), v.encode("ascii")) for k, v in headers.items()]
    wire.append((b"content-type", b"application/json"))
    if mode == "advertised_oversize":
        wire.append((b"content-length", str(1_048_577).encode("ascii")))
    elif mode not in {"chunk_oversize", "valid_chunks"}:
        wire.append((b"content-length", str(len(raw)).encode("ascii")))
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
             "http_version": "1.1", "method": "POST", "scheme": "http", "path": PATH,
             "raw_path": PATH.encode("ascii"), "query_string": b"", "root_path": "",
             "headers": wire, "client": ("127.0.0.1", 1), "server": ("synthetic.invalid", 80)}
    reads = 0
    status = []
    body = []

    async def receive():
        nonlocal reads
        reads += 1
        if mode == "advertised_oversize":
            raise AssertionError("Oversized Content-Length should reject before reading the body")
        if mode == "chunk_oversize" and reads == 1:
            return {"type": "http.request", "body": b" " * 1_048_577, "more_body": True}
        if reads == 1:
            return {"type": "http.request", "body": raw[:1], "more_body": True}
        if mode == "valid_chunks":
            if reads == 2:
                return {"type": "http.request", "body": raw[1:], "more_body": False}
            await asyncio.Event().wait()
        if mode == "disconnect":
            return {"type": "http.disconnect"}
        if reads <= len(raw):
            await asyncio.sleep(0.075)
            return {"type": "http.request", "body": raw[reads - 1:reads], "more_body": reads < len(raw)}
        await asyncio.Event().wait()

    async def send(message):
        if message["type"] == "http.response.start":
            status.append(message["status"])
        if message["type"] == "http.response.body":
            body.append(message.get("body", b""))

    # Independent test safety cap; the middleware must return a 408 first.
    await asyncio.wait_for(app(scope, receive, send), timeout=2)
    return status[0], json.loads(b"".join(body))


def worker(conn, settings):
    for name in list(os.environ):
        if name.startswith(("ASCENSION_AI_", "AERYNZA_AI_")) or name == "RENDER":
            del os.environ[name]
    os.environ.update(settings)

    async def run():
        from src.serving import api
        app = api.app
        api.SIGNED_BODY_READ_TIMEOUT_SECONDS = 0.25  # deterministic, local-only fixture
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://synthetic.invalid") as client:
            conn.send(os.getpid())
            while (command := conn.recv()) is not None:
                if isinstance(command, tuple):
                    mode, headers = command
                    try:
                        conn.send(await exercised_upload(app, headers, mode))
                    except asyncio.TimeoutError:
                        conn.send((0, {"detail": "Test cap expired before the middleware replied"}))
                else:
                    response = await client.post(PATH, json=PAYLOAD, headers=command, timeout=8)
                    conn.send((response.status_code, response.json()))

    asyncio.run(run())


def receive(conn):
    if not conn.poll(12):
        raise RuntimeError("Local ASGI worker did not respond")
    return conn.recv()


@contextmanager
def isolated_redis(server, directory, port):
    process = subprocess.Popen([
        server, "--bind", "127.0.0.1", "--protected-mode", "yes", "--port", str(port),
        "--dir", str(directory), "--save", "", "--appendonly", "yes",
        "--appendfsync", "always",
    ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with redis.Redis(host="127.0.0.1", port=port, socket_connect_timeout=0.25,
                         socket_timeout=0.25) as client:
            for _ in range(100):
                if process.poll() is not None:
                    raise RuntimeError("Local Redis exited before startup")
                try:
                    server_info = client.info("server")
                except (redis.ConnectionError, redis.TimeoutError):
                    time.sleep(0.05)
                    continue
                if server_info["process_id"] != process.pid:
                    raise RuntimeError("Refusing to use a Redis instance not owned by this probe")
                break
            else:
                raise RuntimeError("Local Redis did not start")
        yield server_info["redis_version"]
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def run():
    binary = shutil.which("redis-server")
    if not binary:
        raise RuntimeError("Install redis-server locally before running this offline proof")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    key = secrets.token_bytes(32)
    token = secrets.token_urlsafe(32)
    settings = {
        "AERYNZA_AI_AUTH_MODE": "production",
        "ASCENSION_AI_SERVICE_TOKEN": token,
        "ASCENSION_AI_REQUIRE_SIGNED_REQUESTS": "true",
        "ASCENSION_AI_TRUSTED_ISSUER": "aerynza-synthetic-local",
        "ASCENSION_AI_SIGNING_KEY_ID": "test-key",
        "ASCENSION_AI_SIGNING_KEY_BASE64": base64.b64encode(key).decode("ascii"),
        "ASCENSION_AI_REPLAY_REDIS_URL": f"redis://127.0.0.1:{port}/0",
        "ASCENSION_AI_SERVICE_SHELLS": "ap",
    }

    def fresh_request():
        issued = int(time.time())
        envelope = {"request_id": secrets.token_hex(16), "nonce": secrets.token_hex(16),
                    "issuer": settings["ASCENSION_AI_TRUSTED_ISSUER"],
                    "subject": "user:101", "shell": "ap", "key_id": "test-key",
                    "issued_at": issued, "expires_at": issued + 120,
                    "payload_hash": payload_sha256(PAYLOAD), "http_method": "POST", "http_path": PATH}
        signature = hmac.new(key, canonical_payload(envelope), hashlib.sha256).hexdigest()
        return {"Authorization": "Bearer " + token, "X-Aerynza-Envelope": json.dumps(envelope),
                "X-Aerynza-Signature": signature}

    def expect(conn, headers, code, detail=None):
        conn.send(headers)
        verify(receive(conn), code, detail)

    def verify(result, code, detail=None):
        status, body = result
        if status != code or (detail is not None and body.get("detail") != detail):
            raise AssertionError(f"Expected HTTP {code}; received {status}")
        if code == 200 and (body.get("query") != PAYLOAD["query"] or body.get("outside_provider") is not False):
            raise AssertionError("Expected a completed deterministic retrieval response")

    spawn = mp.get_context("spawn")
    workers = []
    with TemporaryDirectory(prefix="aerynza-replay-proof-") as tmp:
        try:
            with isolated_redis(binary, Path(tmp), port) as redis_version:
                for _ in range(2):
                    parent, child = spawn.Pipe()
                    process = spawn.Process(target=worker, args=(child, settings))
                    process.start()
                    child.close()
                    workers.append((process, parent))
                ids = [receive(conn) for _, conn in workers]
                if len(set(ids)) != 2:
                    raise AssertionError("Expected independent ASGI processes")
                a, b = [conn for _, conn in workers]
                used = fresh_request()
                a.send(used)
                b.send(used)
                results = sorted([receive(a), receive(b)], key=lambda row: row[0])
                verify(results[0], 200)
                verify(results[1], 401, "Invalid signed request")
                expect(a, fresh_request(), 200)
                expect(b, fresh_request(), 200)
                a.send(("valid_chunks", fresh_request()))
                verify(receive(a), 200)
                for mode, status, detail in (
                    ("advertised_oversize", 413, "Request too large"),
                    ("chunk_oversize", 413, "Request too large"),
                    ("disconnect", 400, "Signed request body interrupted"),
                    ("trickle", 408, "Signed request body timed out"),
                ):
                    unfinished = fresh_request()
                    a.send((mode, unfinished))
                    verify(receive(a), status, detail)
                    expect(b, unfinished, 200)
                    expect(a, unfinished, 401, "Invalid signed request")

            during_outage = fresh_request()
            for conn in (a, b):
                expect(conn, during_outage, 503, "Signed request verification unavailable")
            with isolated_redis(binary, Path(tmp), port):
                for conn in (a, b):
                    expect(conn, used, 401, "Invalid signed request")
                # The request denied while Redis was down can be admitted only
                # after durable nonce storage returns.
                expect(a, during_outage, 200)
                expect(b, during_outage, 401, "Invalid signed request")

            print(json.dumps({"redis": redis_version, "processes": 2,
                              "simultaneous_single_winner": True, "outage_fail_closed": True,
                              "used_nonce_survives_restart": True,
                              "new_request_accepted_once_after_recovery": True,
                              "cut_off_upload_leaves_nonce_unused": True,
                              "slow_trickle_hits_total_body_deadline": True,
                              "byte_limits_and_valid_chunking_preserved": True}))
        finally:
            for proc, conn in workers:
                if proc.is_alive():
                    try:
                        conn.send(None)
                    except (BrokenPipeError, OSError):
                        pass
                conn.close()
                proc.join(timeout=3)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=3)


if __name__ == "__main__":
    run()
