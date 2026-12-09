# Distributed replay admission — bounded staging evidence

**Status:** Local signed HTTP evidence is available below; staging and production replica behavior remain unverified. The native model is not approved to replace outside AI. Neither an offline unit test nor a staging nonce acceptance test proves user/resource ownership, signed five-shell inference quality, cancellation recovery, or complete production admission.

## Existing authorized infrastructure only

The optional script `scripts/distributed_replay_probe.py` tests whether **separate backend client instances** atomically consume the same nonce. It accepts a real Redis/Redis-over-TLS URL or an authenticated PostgreSQL URL. The PostgreSQL client performs its existing least-privilege role preflight; no new schema is created. The probe writes two unique, **non-user** nonce records with a 120-second expiry, using the same prefix and nonce-store behavior as the serving code. PostgreSQL expired records use the existing bounded cleanup policy.

The probe intentionally **does not run during CI, server startup, deployment, or routine health checks**. Offline pytest regressions exercise its evidence logic, outage behavior, bounds and log redaction without opening a connection.

To use an **approved staging replay backend**, an operator first supplies the URL privately through the local process environment or a secret manager (never in a command pasted to chat, a PR, logs or an issue):

```bash
# Configure AERYNZA_AI_REPLAY_PROBE_URL outside shell history.
export AERYNZA_AI_REPLAY_PROBE_APPROVAL=staging-test-only
python scripts/distributed_replay_probe.py
```

The URL is deliberately excluded from console output and failure details. Redis uses distinct clients for competing claims. PostgreSQL uses distinct connections under the dedicated restricted role; the probe never changes end-user records, billing, subscriptions, model artifacts, or production configuration.

## What constitutes evidence

A valid run requires exactly **one** accepted nonce claim among eight concurrent independent clients, seven atomic rejections, rejection by a freshly created client, and acceptance of a **different** nonce. A connection error, non-boolean outcome, local per-client nonce store, privilege failure or timeout **fails the probe**. Keep the run's exact code commit, backend category, test environment, time, concurrency and summary; **do not** record connection URLs or credentials.

## Local signed HTTP evidence

The separate offline command below starts its own loopback-only Redis 7.x
with a temporary persistence directory. It ignores inherited service configuration
and has no external URL setting. Two independent Python processes run the actual
FastAPI app and production signed-request middleware over in-process ASGI
transport, using synthetic identities and the deterministic retrieval route.
It does not run app lifespan or load a model.

```bash
# Requires a local redis-server 7.x, the serving dependencies, and httpx.
python -m scripts.offline_http_replay_proof
```

December 9, 2026: three consecutive runs on baseline
`f84ab0945b92a818f7bad6194a3649d53d35b9cf`, Redis 7.2.4 and redis-py 5.2.1
each gave one HTTP 200 and one 401 on a simultaneous duplicate, HTTP 503 from
both processes during the outage, continued rejection of the consumed nonce
after Redis restarted with its append-only log, and one successful acceptance
of the previously unavailable request after recovery. Independent fresh
requests worked on both processes. No cloud endpoint or account was accessed.

The same proof also checks the total signed-body read deadline, disconnects,
valid chunked JSON, and both advertised and streaming byte limits. In the
test only, the timeout is shortened to 250 ms. A timed-out, disconnected or
oversized upload never consumes the nonce; a complete retry may use it once.
The service uses a 15-second total limit for the bounded body read. This is not
an inference timeout and does not prove how a hosted proxy buffers requests.

## Known limits and follow-up gates

- This probe uses fresh backend client instances, not two running native AI service replicas with signed HTTP envelopes. The local ASGI result does not establish deployed multi-replica request admission.
- Redis outage fail-closed behavior requires an actual controlled staging outage test or correlated service logs; the local outage result does not prove behavior with a hosted backend or proxy.
- Proxy buffering, slow clients, connection quotas, body-limit handling, concurrent native inference, five-shell user ownership and consent, privacy-safe metrics, and checkpoint-bound release quality/safety/latency still belong to [issue #10](https://github.com/Aerynza/ascension-ai/issues/10).
- No outside-AI fallback removal or native release-flag change is authorized by these tests.
