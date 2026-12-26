# Aerynza AI

Aerynza AI is the master native intelligence product built from AerynzaLife's human-coordination architecture. It serves AerynzaLife, AerynzaSprout, FamilyOS (household), and Nexus (extended network). The authenticated calling product, not the AI model, owns member identities, private context, permissions, consent, subscription enforcement, provider actions, and verified receipts. The native service uses a pinned local open-weight model through `llama.cpp`; its inference runtime does not call a hosted model provider.

Current status: personal v19. The standalone service runs a pinned local model and is suitable for evaluation, local Windows/Android/iPhone control, and staged LifeOS routing. It is not yet approved as the only production intelligence provider; `/v1/readiness` deliberately reports that distinction.

## Product shells and canonical names

- **AP** — a single person's private assistant; no independent right to inspect another account.
- **LifeOS** — AerynzaLife domain intelligence for context-aware proposals and daily planning.
- **FamilyOS** — home/household and co-parenting coordination, using the existing internal protocol shell `nexus_home`.
- **Nexus** — extended family, friends, trusted network, and shared projects, using the existing internal protocol shell `nexus_family`.
- **AerynzaSprout** — age-appropriate learning and child-guardian experiences, using the internal shell `sprout`.
- **Core** — neutral reasoning tier/context, not a separate relationship or independently authorized identity.
- **Creation** — scoped creative workflow with verified approval before publishing.

The current internal shell values remain unchanged for compatibility. See [canonical intelligence relationship and evidence index](docs/architecture/AERYNZA_INTELLIGENCE_RELATIONSHIP.md).

The same core recognizes FreeOS, LifeOS, LifeOS+, FounderOS, and LifeOS Infinite requests. The authenticated calling product—not the model—enforces subscriptions, permissions, and available actions.

## Executable capability domains

The native orchestration contract currently routes identity, scheduling, finance, health, learning, creation, relationships, family, home, career, emotional intelligence, documents, research, environment, business, and safety. These domains can be invoked through chat or as page/surface intelligence.

The AI proposes intelligence and actions. AerynzaLife and each authorized product shell own authentication, database access, entitlement checks, confirmations, action execution, evidence, and audit logs. A model response alone never proves that an action occurred.

## Local profiles

| Profile | Model | Intended host |
| --- | --- | --- |
| `starter` | SmolLM2 135M Q2 | 512 MB latency-first bootstrap validation |
| `standard` | Qwen2.5 0.5B Q4 | 2 GB service |
| `pro` | Qwen3 1.7B Q8 | 4 GB interactive service |
| `deep` | Qwen3 4B Q3_K_S | Separate 4 GB queued background service |

Every model file is pinned by repository revision and SHA-256 checksum in `config/model_profiles.json`.

The live and deep roles can be deployed as separate services. `render.deep-worker.example.yaml` prepares the 4B background worker without silently creating another paid instance. LifeOS routes `analysis` and `background` calls to it only when the owner supplies `ASCENSION_AI_DEEP_URL` and `ASCENSION_AI_DEEP_SERVICE_TOKEN`; live conversation remains on the faster service.

## Run locally

```bash
python -m venv .venv
pip install -r requirements.txt
python scripts/download_model.py
set ASCENSION_AI_AUTH_MODE=development
set ASCENSION_MODEL_PROFILE=starter
set ASCENSION_MODEL_CONTEXT=1536
set ASCENSION_AI_TEST_TOKEN=choose-a-separate-code-at-least-16-characters
uvicorn src.serving.api:app --host 127.0.0.1 --port 8000
```

Open `http://localhost:8000` and connect with the separate evaluation code. On macOS/Linux, use `export NAME=value` instead of `set NAME=value`. The code remains in browser memory only and is forgotten on disconnect or reload; chat history remains in that browser until deleted.

This is an operator-only **non-production conversation evaluator**, not a product login. It accepts a separate `ASCENSION_AI_TEST_TOKEN` (at least 16 characters), never a service token. It is disabled on Render/in production, when device/provider routes are enabled, or when the evaluation code equals a service credential. Use synthetic data and keep the local server bound to loopback unless separately secured. Shell/tier choices are evaluation inputs, not subscription entitlements or authorization.

Evaluation access is limited to chat/streaming and the capability/talent registry; it cannot access private APIs, execute device/provider actions, or use server-side session context. Production callers still require the existing service credential and signed owner/shell admission through the authenticated calling product. The standalone page does not connect to production by entering a service token.

The interface exposes streaming, stop, shell/tier selection and browser history. A downloaded model is required for general conversation. The explicit local context above fits the current starter conversation instructions; the lower 768-token service default does not fit even a basic AP turn. These local evaluation settings do not change a deployed service. Model-free contract checks do not establish model quality, latency, or production readiness.

New browser chats retain their evaluation shell and tier. Opening history restores those choices. Older chats without scope information remain readable/deletable but are view-only: choose **New chat** to continue without silently sending an old transcript into a different shell. Requests carry at most eleven recent completed turn pairs plus the new message; the full browser history remains visible. This API message-count bound is not an unlimited model context window.

## Training environment

Model training is intentionally separated from the production web service so Render does not install the CUDA, Torch, Transformers, and dataset toolchain during every deploy.

```bash
pip install -r requirements-training.txt
python -u scripts/train_ascension_general_v5.py
```

Install both requirement files only on a machine that is meant to train models. The Render service uses `requirements.txt` exclusively for FastAPI and pinned GGUF inference.

Before continuing a completed v5 checkpoint, run its gate. The gate records
held-out loss and reviewable samples; it never promotes a model by itself.

```bash
python -u scripts/evaluate_native_checkpoint.py \
  --version ascension_causal_general_v7 \
  --output evals/results/v7_checkpoint_gate.json
```

Then build the reviewed, de-identified Ascension product corpus and continue
with the initialization selected by that exact gate receipt. A causal v2 base
that passes the gate normally resumes all learned weights. `transplant` is only
valid when the receipt explicitly recommends replacing incompatible attention.

```bash
python -u scripts/build_ascension_product_corpus.py
python -u scripts/train_ascension_product_v6.py \
  --base-version ascension_causal_general_v7 \
  --version ascension_product_v8 \
  --gate-result evals/results/v7_checkpoint_gate.json \
  --human-review-approved \
  --steps 20000
```

The product trainer writes a rotating recovery checkpoint every 2,500 steps.
Resume an interrupted run with `--resume-latest`. Training completion is not a
production-replacement receipt; held-out conversation, privacy, shell, action,
latency, and canary evaluations remain required.

## API

- `GET /health` — public readiness without secrets.
- `GET /model/info` — protected runtime metadata.
- `GET /v1/capabilities` — protected shell, tier, and domain registry.
- `POST /v1/intelligence` — protected native inference.
- `POST /v1/stream` — protected SSE inference with real token deltas.
- `POST /v1/surface-plan` — protected deterministic domain-to-surface proposal.
- `POST /chat` — compatibility alias for native inference.
- `POST /generate` — legacy prompt compatibility.

Example request:

```json
{
  "shell": "lifeos",
  "tier": "lifeos_plus",
  "messages": [{"role": "user", "content": "Review this creation idea."}],
  "context": {"workspace": "software", "verified_evidence": []},
  "surface": "creation/software",
  "mode": "planning",
  "allowed_capabilities": ["creation", "research", "business", "safety"]
}
```

## Connect LifeOS

Deploy this repository as its own Render service. Configure the LifeOS service with:

```text
ASCENSION_AI_URL=https://aerynza-ai.onrender.com
ASCENSION_AI_SERVICE_TOKEN=<same private service token>
ASCENSION_NATIVE_MODE=primary
ASCENSION_AI_TIMEOUT_MS=120000
```

Routing modes:

- `primary` — Aerynza AI first, existing providers only if native inference fails.
- `fallback` — existing provider first, Aerynza AI available afterward.
- `only` — native intelligence only; use after replacement evaluations pass.
- `off` — native routing disabled.

The LifeOS router sends the relevant shell, subscription tier, product surface, allowed capability domains, and permission-scoped context. AP chat, Academy program generation, culinary intelligence, workout intelligence, content enrichment, translation, and Creation workspace requests share that router.

## Verification

```bash
python scripts/native_conversation_eval.py
python scripts/replacement_contract_eval.py
node --test tests/test_standalone_conversation.cjs
set ASCENSION_AI_BASE_URL=https://aerynza-ai.onrender.com
set ASCENSION_AI_TEST_TOKEN=<private test token>
python scripts/replacement_readiness_eval.py
```

The smoke set contains 30 human prompts across AP, LifeOS, NexusHome, NexusFamily, and Core. The replacement suite adds explicit required concepts, forbidden claims, response-length limits, provider-integrity checks, hidden-reasoning checks, and an interactive-latency gate. Passing the smoke set alone does not authorize provider replacement.

## Security boundaries

- The public web page never receives the service token.
- Production requests require server-to-server service authentication and signed admission. Separate non-production evaluation codes have a narrowly bounded conversation scope.
- Context is bounded and supplied per request; the model does not directly query LifeOS databases.
- The runtime makes no external model call and performs no external action.
- Model files are checksum-verified on boot.
- CORS is allow-list based.
- Production replacement remains disabled until quality, safety, privacy, action-integrity, and shell-boundary evaluations pass.

## Optional MPT cue capability

`POST /v1/mpt/cue` is a stateless server-to-server category selector, not private
shell access or generated coaching prose. It is **off by default**. A deployment
operator must provision a fresh 64-character lowercase hexadecimal bearer only
to the trusted MPT backend and set its SHA-256 digest as
`AERYNZA_MPT_CUE_TOKEN_SHA256` here. Never reuse a service, evaluation, or MPT
conversation credential, and never expose the bearer to browser code.

The only accepted JSON fields are approved `exercise`, integer `set`/`sets`, and
`style` (`Mentor`, `Zen`, `Minimalist`, `Sergeant`). The response contains only
`focus`: `setup`, `movement`, `return`, `caution`, `breathing`, or `tempo`.
There is no identity, memory, private context, query input, or action access.
Uploads are capped at 1 KiB/2 seconds and native background inference at 4 seconds;
a timed-out call retains its busy slot until it actually finishes. Unavailable,
busy, or invalid model output fails closed; the caller must retain its approved
local cue. Model-category quality is a separate evaluation, not implied by route
admission tests. Configuring this capability does not enable native replacement.

## What is not production-proven yet

The repository contains earlier experimental modules and roadmap concepts. They are not loaded by the native production path and must not be treated as working merely because a file or feature name exists. Multimodal perception, autonomous execution, long-term model training, distributed inference, and most legacy specialist modules still require implementation and evaluation.

© 2026 The B.E.I.N.G Group LLC. All rights reserved.
