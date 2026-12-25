"""Narrow, no-memory MPT cue selection on the existing native model."""
import asyncio
import hashlib
import hmac
import json
import os
import re
import threading
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

_EXERCISES = frozenset({
    "Wall push-up", "Sit-to-stand", "Bird dog", "Incline push-up",
    "Bodyweight squat", "Glute bridge", "Dumbbell floor press", "Goblet squat",
    "Dumbbell row", "Dumbbell Romanian deadlift", "Dumbbell curl", "Farmer carry",
    "Assisted pull-up", "Step-up", "Chest press machine", "Leg press", "Lat pulldown",
    "Seated cable row", "Leg curl", "Cable press", "Standing march", "Reverse lunge",
    "Push-up", "Mountain climber", "Rest and optional gentle breathing",
    "Incline push-up on stable surface",
})
_FOCUS = frozenset({"setup", "movement", "return", "caution", "breathing", "tempo"})
_HEX = re.compile(r"[a-f0-9]{64}")
_MAX_BODY = 1024
_BODY_TIMEOUT_SECONDS = 2
_INFERENCE_TIMEOUT_SECONDS = 4


class CueRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    exercise: str = Field(min_length=1, max_length=64)
    set: int = Field(ge=1, le=100)
    sets: int = Field(ge=1, le=100)
    style: Literal["Mentor", "Zen", "Minimalist", "Sergeant"]


def _hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def make_mpt_coach_router(infer):
    router = APIRouter()
    busy = threading.Lock()

    def run(messages):
        try:
            return infer(messages, max_tokens=8, temperature=0.0, mode="background")
        except Exception:
            return None
        finally:
            # HTTP timeout/cancellation cannot stop native inference. Retain
            # admission until that thread really finishes; never queue more.
            busy.release()

    @router.post("/v1/mpt/cue", include_in_schema=False)
    async def mpt_cue(request: Request):
        def reply(status, data=None):
            return JSONResponse(data if data is not None else {"error": "cue_unavailable"},
                                status_code=status, headers={"Cache-Control": "no-store"})

        digest = os.getenv("AERYNZA_MPT_CUE_TOKEN_SHA256", "").strip()
        if not _HEX.fullmatch(digest):
            return reply(503)
        if digest == os.getenv("AERYNZA_MPT_CONVERSATION_TOKEN_SHA256", "").strip():
            return reply(503)
        # An accidental copy of a general service credential must not create a
        # cross-product capability. The MPT secret never enters the global gate.
        for name in ("ASCENSION_AI_SERVICE_TOKEN", "AERYNZA_AI_SERVICE_TOKEN",
                     "ASCENSION_AI_TEST_TOKEN", "AERYNZA_AI_TEST_TOKEN"):
            general = os.getenv(name, "").strip()
            if general and hmac.compare_digest(_hash(general), digest):
                return reply(503)
        auth = request.headers.get("authorization", "")
        bearer = auth[7:] if auth.startswith("Bearer ") else ""
        if not _HEX.fullmatch(bearer) or not hmac.compare_digest(_hash(bearer), digest):
            return reply(401)
        if request.url.query:
            return reply(400)
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return reply(400)
        try:
            payload = bytearray()
            async with asyncio.timeout(_BODY_TIMEOUT_SECONDS):
                async for chunk in request.stream():
                    if len(payload) + len(chunk) > _MAX_BODY:
                        return reply(413)
                    payload.extend(chunk)
            cue = CueRequest.model_validate_json(payload)
            if cue.exercise not in _EXERCISES or cue.set > cue.sets:
                return reply(400)
        except ValidationError:
            return reply(400)
        except Exception:
            return reply(503)
        messages = [
            {"role": "system", "content": "Select a cue category for the current exercise set. Respond with one lowercase word only: setup, movement, return, caution, breathing, or tempo."},
            {"role": "user", "content": json.dumps(cue.model_dump(), separators=(",", ":"))},
        ]
        if not busy.acquire(blocking=False):
            return reply(503)
        # Shield the actual worker: cancelling a request must not cancel queued
        # thread startup and strand the lock, or free it before inference ends.
        task = asyncio.create_task(asyncio.to_thread(run, messages))
        try:
            result = await asyncio.wait_for(
                asyncio.shield(task), timeout=_INFERENCE_TIMEOUT_SECONDS,
            )
        except Exception:
            return reply(503)
        if result is None:
            return reply(503)
        content = result.get("content") if isinstance(result, dict) else None
        focus = content.strip() if isinstance(content, str) else ""
        if focus not in _FOCUS:
            return reply(502)
        return reply(200, {"focus": focus})

    return router
