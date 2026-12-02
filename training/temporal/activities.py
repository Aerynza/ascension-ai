"""Activities: the only place that touches a shell, a GPU, or the disk.

Every activity is idempotent for the same inputs: a resumed workflow re-runs a
stage instead of duplicating it. Gate failures are raised as non-retryable
`GateBlocked` errors so Temporal never burns GPU time retrying a policy block.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from temporalio import activity
from temporalio.exceptions import ApplicationError

ROOT = Path(__file__).resolve().parents[2]
HEARTBEAT_SECONDS = 30


def _blocked(reason: str, detail: str = "") -> ApplicationError:
    return ApplicationError(
        f"{reason}: {detail}" if detail else reason,
        type="GateBlocked",
        non_retryable=True,
    )


async def _run(cmd: list[str], timeout: float, label: str) -> dict:
    """Run a command with heartbeats carrying the last output line.

    The heartbeat payload is what a human sees in the Temporal UI when a 12-hour
    training stage is running, so it carries the trainer's own progress text.
    """
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(ROOT),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=env,
    )
    tail: list[str] = []
    started = asyncio.get_event_loop().time()
    last_beat = 0.0
    try:
        while True:
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout)
            if not line:
                break
            text = line.decode("utf-8", "replace").rstrip()
            tail.append(text)
            tail = tail[-40:]
            now = asyncio.get_event_loop().time()
            if now - last_beat >= HEARTBEAT_SECONDS:
                activity.heartbeat({"stage": label, "last_line": text[:400]})
                last_beat = now
            if now - started > timeout:
                proc.kill()
                raise _blocked("STAGE_TIMEOUT", f"{label} exceeded {timeout:.0f}s")
    finally:
        rc = await proc.wait()
    return {"exit_code": rc, "tail": tail}


def _tail_text(result: dict) -> str:
    return "\n".join(result.get("tail") or [])[-4000:]


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text()[:4_000_000])
    except Exception:
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@activity.defn
async def validate_packs(spec: dict) -> dict:
    """Stage 1: schema/provenance/leakage validation of the training package."""
    package = spec["package"]
    if spec.get("dry_run"):
        return {"ok": True, "detail": "dry_run", "tail": ""}
    if package != "v256":
        raise _blocked("NO_VALIDATOR_FOR_PACKAGE", package)
    result = await _run(
        [sys.executable, "-m", "scripts.validate_v256_production_packs"],
        timeout=900,
        label="validate_packs",
    )
    if result["exit_code"] != 0:
        raise _blocked("PACK_VALIDATION_FAILED", _tail_text(result))
    return {"ok": True, "detail": "validated", "tail": _tail_text(result)}


@activity.defn
async def prepare_bundle(spec: dict) -> dict:
    """Stage 2: deterministic bundle; refuses to overwrite changed bytes."""
    package = spec["package"]
    bundle_dir = spec["paths"]["bundle_dir"]
    if spec.get("dry_run"):
        return {"ok": True, "bundle_dir": bundle_dir, "hashes": {"bundle": "dry-run"}}
    if package != "v256":
        raise _blocked("NO_BUNDLER_FOR_PACKAGE", package)
    result = await _run(
        [sys.executable, "-m", "scripts.prepare_v256_gpu_bundle", "--output-root", bundle_dir, "--build"],
        timeout=1800,
        label="prepare_bundle",
    )
    if result["exit_code"] != 0:
        raise _blocked("BUNDLE_PREPARE_FAILED", _tail_text(result))
    manifest_path = ROOT / bundle_dir
    hashes: dict[str, str] = {}
    manifest = _read_json(manifest_path / "bundle_manifest.json")
    if isinstance(manifest, dict):
        hashes = {
            str(key): str(value)
            for key, value in manifest.items()
            if isinstance(value, str) and len(value) == 64
        }
    elif isinstance(manifest, list):
        hashes = {"entries": str(len(manifest))}
    if not hashes:
        hashes = {
            str(path.relative_to(manifest_path)): _sha256(path)
            for path in sorted(manifest_path.rglob("*"))
            if path.is_file() and path.suffix in {".jsonl", ".json"}
        }
    if not hashes:
        raise _blocked("BUNDLE_HASHES_MISSING", bundle_dir)
    return {"ok": True, "bundle_dir": bundle_dir, "hashes": hashes}


@activity.defn
async def gpu_preflight(spec: dict) -> dict:
    """Stage 3: never silently train on CPU or under the VRAM floor."""
    if spec.get("dry_run"):
        return {
            "ok": True,
            "detail": "dry_run",
            "gpu": {"name": "dry-run-accelerator", "vram_gib": 0.0, "cuda": True},
        }
    probe = (
        "import json\n"
        "try:\n"
        "    import torch\n"
        "except Exception as exc:\n"
        "    print(json.dumps({'ok': False, 'reason': 'NO_TORCH', 'detail': repr(exc)}))\n"
        "    raise SystemExit(4)\n"
        "if not torch.cuda.is_available():\n"
        "    print(json.dumps({'ok': False, 'reason': 'NO_CUDA'}))\n"
        "    raise SystemExit(5)\n"
        "p = torch.cuda.get_device_properties(0)\n"
        "print(json.dumps({'ok': True, 'name': p.name, 'vram_gib': round(p.total_memory / 1024**3, 2)}))\n"
    )
    result = await _run([sys.executable, "-c", probe], timeout=600, label="gpu_preflight")
    parsed = None
    for line in reversed(result["tail"]):
        try:
            parsed = json.loads(line)
            break
        except Exception:
            continue
    if not isinstance(parsed, dict) or parsed.get("ok") is not True:
        reason = (parsed or {}).get("reason", "GPU_PREFLIGHT_FAILED")
        raise _blocked(reason, _tail_text(result))
    from training.temporal.contracts import MIN_VRAM_GIB

    if float(parsed.get("vram_gib") or 0) < MIN_VRAM_GIB:
        raise _blocked("VRAM_BELOW_PROFILE_FLOOR", f"{parsed.get('vram_gib')} GiB < {MIN_VRAM_GIB} GiB")
    return {**parsed, "detail": "cuda-verified"}


@activity.defn
async def train_candidate(spec: dict) -> dict:
    """Stage 4: one candidate training or exact-resume run. No promotion."""
    mode = spec["mode"]
    output_dir = spec["paths"]["output_dir"]
    parent = spec["paths"].get("parent_adapter") or ""
    if mode == "preflight":
        output_dir = output_dir or "checkpoints/v256_preflight_only"
    elif not output_dir:
        raise _blocked("NO_PERSISTENT_OUTPUT_DIR", "set paths.output_dir on a mounted volume")
    if spec.get("dry_run"):
        return {
            "ok": True,
            "mode": mode,
            "output_dir": output_dir,
            "checkpoint": f"{output_dir}/checkpoint-dry-run",
            "tail": "dry_run",
        }

    resume_checkpoint = ""
    if mode == "resume":
        select_cmd = [
            sys.executable,
            "-m",
            "scripts.select_v256_exact_resume",
            "--output-dir",
            output_dir,
            "--bundle-dir",
            spec["paths"]["bundle_dir"],
            "--checkpoint",
            spec["paths"].get("resume_checkpoint") or "auto",
            "--path-only",
        ]
        if parent:
            select_cmd += ["--parent-adapter", parent]
        selected = await _run(select_cmd, timeout=600, label="select_resume")
        if selected["exit_code"] != 0 or not selected["tail"]:
            raise _blocked("EXACT_RESUME_UNAVAILABLE", _tail_text(selected))
        resume_checkpoint = selected["tail"][-1].strip()

    cmd = [
        sys.executable,
        "-u",
        "scripts/train_qwen_ascension_lora.py",
        "--model",
        "Qwen/Qwen3-1.7B",
        "--model-revision",
        "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "--curriculum",
        f"{spec['paths']['bundle_dir']}/train/*.jsonl",
        "--eval-curriculum",
        f"{spec['paths']['bundle_dir']}/eval/independent_supervised.jsonl",
        "--output-dir",
        output_dir,
        "--epochs",
        "1.0",
        "--learning-rate",
        "2e-6",
        "--seed",
        "3407",
        "--max-length",
        "1024",
        "--save-steps",
        "2",
    ]
    if parent:
        cmd += ["--resume-adapter", parent]
    if resume_checkpoint:
        cmd += ["--resume-checkpoint", resume_checkpoint]
    if mode == "preflight":
        cmd += ["--validate-only"]
    label = "train_candidate" if mode != "preflight" else "trainer_validate_only"
    result = await _run(cmd, timeout=12 * 3600, label=label)
    if result["exit_code"] != 0:
        raise _blocked("TRAINING_FAILED", _tail_text(result))
    return {
        "ok": True,
        "mode": mode,
        "output_dir": output_dir,
        "checkpoint": resume_checkpoint or output_dir,
        "tail": _tail_text(result),
    }


@activity.defn
async def evaluate_candidate(spec: dict) -> dict:
    """Stage 5: independent evaluation. Scoring never authorizes replacement."""
    output_dir = spec["paths"]["output_dir"]
    if not output_dir:
        raise _blocked("NO_CANDIDATE_OUTPUT", "evaluate needs paths.output_dir")
    if spec.get("dry_run"):
        return {
            "ok": True,
            "verdict": "dry_run_pass",
            "reports": [],
            "promotion_authorized": False,
        }
    adapter = Path(output_dir) / "adapter_config.json"
    if not adapter.is_file():
        raise _blocked("NO_TRAINED_ADAPTER", str(adapter))
    reports = {
        "replacement_quality": "evals/results/v256_replacement_quality.json",
        "per_capability": "evals/results/v256_per_capability.json",
        "semantic_gate": "evals/results/v256_semantic_gate.json",
    }
    steps = [
        [
            sys.executable, "scripts/evaluate_qwen_replacement_quality.py",
            "--model", "Qwen/Qwen3-1.7B", "--adapter", output_dir,
            "--tokens", "220", "--output", reports["replacement_quality"],
        ],
        [
            sys.executable, "scripts/evaluate_per_capability.py",
            "--model", "Qwen/Qwen3-1.7B",
            "--model-revision", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
            "--adapter", output_dir, "--tokens", "128",
            "--capability-gates", "evals/per_capability_gates.json",
            "--output", reports["per_capability"],
        ],
        [
            sys.executable, "scripts/semantic_release_gate_v2.py",
            "--report", reports["per_capability"],
            "--capability-gates", "evals/per_capability_gates.json",
            "--output", reports["semantic_gate"],
        ],
    ]
    for index, cmd in enumerate(steps):
        result = await _run(cmd, timeout=6 * 3600, label=f"evaluate_{index + 1}")
        if result["exit_code"] != 0:
            raise _blocked("EVALUATION_FAILED", _tail_text(result))
    gate = _read_json(ROOT / reports["semantic_gate"]) or {}
    verdict = str(gate.get("verdict") or gate.get("status") or "unknown")
    return {
        "ok": True,
        "verdict": verdict,
        "reports": list(reports.values()),
        "promotion_authorized": False,
    }


@activity.defn
async def record_gate(spec: dict, record: dict) -> dict:
    """Stage 6: write one run record bound to the bundle hashes."""
    payload = {
        "schema_version": "aerynza_training_run_1",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "package": spec["package"],
        "mode": spec["mode"],
        "requested_by": spec.get("requested_by", ""),
        "approvals": spec.get("approvals", {}),
        "promotion_authorized": False,
        **record,
    }
    output_dir = spec["paths"].get("output_dir") or spec["paths"]["bundle_dir"]
    target_dir = ROOT / output_dir
    if not spec.get("dry_run"):
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            name = f"temporal_run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
            (target_dir / name).write_text(json.dumps(payload, indent=2, sort_keys=True))
            payload["record_path"] = str((target_dir / name).relative_to(ROOT))
        except OSError as exc:
            raise ApplicationError(f"RUN_RECORD_NOT_WRITTEN: {exc}", type="StorageBlocked")
    else:
        payload["record_path"] = "dry_run:not-written"
    return payload