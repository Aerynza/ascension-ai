"""Shared contract for the durable Aerynza training pipeline.

Every stage of the existing v256 launcher is a gate: pack validation, an
immutable bundle, a CUDA/VRAM check, explicit human approvals, exact resume,
and independent evaluation. Those gates live in shell scripts today, so a
crashed host loses the whole run and nobody can answer "what ran, on which
bytes, and with which approval" from one record.

The workflow keeps the same gates in code and binds every stage result to the
exact bundle hashes. It never authorizes production promotion.
"""

from __future__ import annotations

from datetime import timedelta

TASK_QUEUE = "aerynza-training"

MODES = ("preflight", "train", "resume", "evaluate")

# Mirrors scripts/launch_v256_production_readiness.sh
MIN_VRAM_GIB = 12.0
MODEL_NAME = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"

STAGE_TIMEOUTS = {
    "validate_packs": timedelta(minutes=15),
    "prepare_bundle": timedelta(minutes=30),
    "gpu_preflight": timedelta(minutes=10),
    "train_candidate": timedelta(hours=12),
    "evaluate_candidate": timedelta(hours=6),
    "record_gate": timedelta(minutes=10),
}

# Approval keys are supplied by a human, never inferred by the workflow.
APPROVAL_KEYS = ("data_review", "persistent_storage", "parent_gate")

TERMINAL_STATUSES = (
    "preflight_only",
    "trained_pending_evaluation",
    "evaluated_hold",
    "evaluated_pass_pending_human_promotion",
    "blocked",
)


def default_spec(package: str = "v256", mode: str = "preflight", dry_run: bool = False) -> dict:
    """Canonical run spec. Callers override only what they mean to change."""
    return {
        "package": package,
        "mode": mode,
        "dry_run": dry_run,
        "approvals": {key: False for key in APPROVAL_KEYS},
        "paths": {
            "bundle_dir": f"training_packs/next_gpu/bundles/{package}",
            "output_dir": "",
            "parent_adapter": "",
            "resume_checkpoint": "auto",
        },
        "requested_by": "",
    }


def validate_spec(spec: dict) -> dict:
    """Reject a malformed spec before any activity or paid GPU time runs."""
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    mode = spec.get("mode")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    package = spec.get("package")
    if not isinstance(package, str) or not package.strip():
        raise ValueError("package must be a non-empty string")
    approvals = spec.get("approvals")
    if approvals is None:
        spec["approvals"] = {key: False for key in APPROVAL_KEYS}
    elif not isinstance(approvals, dict):
        raise ValueError("approvals must be an object")
    for key in APPROVAL_KEYS:
        spec["approvals"].setdefault(key, False)
    paths = spec.setdefault("paths", {})
    for key, fallback in (
        ("bundle_dir", f"training_packs/next_gpu/bundles/{package}"),
        ("output_dir", ""),
        ("parent_adapter", ""),
        ("resume_checkpoint", "auto"),
    ):
        paths.setdefault(key, fallback)
    spec.setdefault("dry_run", False)
    spec.setdefault("requested_by", "")
    return spec


def missing_approvals(spec: dict, required: tuple[str, ...]) -> list[str]:
    approvals = spec.get("approvals") or {}
    return [key for key in required if approvals.get(key) is not True]