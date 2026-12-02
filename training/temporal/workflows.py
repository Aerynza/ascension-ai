"""Durable training workflow for the Aerynza native model.

Mirrors scripts/launch_v256_production_readiness.sh stage for stage, but the
gates are workflow state instead of shell exits: a crashed worker resumes with
the same approvals, the same bundle hashes, and the same exact checkpoint.

The workflow can plan a run, verify its environment, train, evaluate, and write
one run record. It cannot promote a model: `promotion_authorized` is always
false in its result, by construction.
"""

from __future__ import annotations

from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from training.temporal import activities
    from training.temporal.contracts import (
        APPROVAL_KEYS,
        STAGE_TIMEOUTS,
        TASK_QUEUE,
        missing_approvals,
        validate_spec,
    )

PASS_VERDICTS = {"pass", "passed", "green", "ok", "approved"}


@workflow.defn
class AerynzaTrainingPipeline:
    """One candidate run, from pack validation to a recorded gate verdict."""

    def __init__(self) -> None:
        self.stages: list[dict] = []
        self.status = "pending"

    @workflow.query
    def progress(self) -> dict:
        return {
            "status": self.status,
            "stages": [stage["stage"] for stage in self.stages],
            "last": self.stages[-1]["stage"] if self.stages else None,
        }

    def _record(self, stage: str, result: dict) -> dict:
        self.stages.append({"stage": stage, "result": result})
        return result

    @workflow.run
    async def run(self, spec: dict) -> dict:
        spec = validate_spec(spec)
        mode = spec["mode"]
        required: tuple[str, ...] = ()
        if mode in ("train", "resume"):
            required = ("data_review", "persistent_storage")
        if mode == "resume" or spec["paths"].get("parent_adapter"):
            required = tuple(set(required) | {"parent_gate"})

        missing = missing_approvals(spec, required)
        if missing:
            self.status = "blocked"
            return {
                "package": spec["package"],
                "mode": mode,
                "status": "blocked",
                "blocked_reason": "APPROVALS_MISSING",
                "missing_approvals": missing,
                "promotion_authorized": False,
                "stages": [],
            }

        if mode in ("train", "resume") and not spec["paths"].get("output_dir"):
            self.status = "blocked"
            return {
                "package": spec["package"],
                "mode": mode,
                "status": "blocked",
                "blocked_reason": "NO_PERSISTENT_OUTPUT_DIR",
                "missing_approvals": [],
                "promotion_authorized": False,
                "stages": [],
            }

        retry = RetryPolicy(
            maximum_attempts=3,
            non_retryable_error_types=["GateBlocked", "StorageBlocked"],
        )

        validated = await workflow.execute_activity(
            activities.validate_packs,
            spec,
            start_to_close_timeout=STAGE_TIMEOUTS["validate_packs"],
            retry_policy=retry,
        )
        self._record("validate_packs", validated)

        bundled = await workflow.execute_activity(
            activities.prepare_bundle,
            spec,
            start_to_close_timeout=STAGE_TIMEOUTS["prepare_bundle"],
            retry_policy=retry,
        )
        self._record("prepare_bundle", bundled)

        if mode == "preflight":
            preflight_train = await workflow.execute_activity(
                activities.train_candidate,
                {**spec, "mode": "preflight"},
                start_to_close_timeout=STAGE_TIMEOUTS["train_candidate"],
                heartbeat_timeout=timedelta(minutes=5),
                retry_policy=retry,
            )
            self._record("trainer_validate_only", preflight_train)
            record = await workflow.execute_activity(
                activities.record_gate,
                args=[spec, {"bundle_hashes": bundled.get("hashes", {}), "gate_verdict": "preflight_only"}],
                start_to_close_timeout=STAGE_TIMEOUTS["record_gate"],
                retry_policy=retry,
            )
            self.status = "preflight_only"
            return {
                "package": spec["package"],
                "mode": mode,
                "status": "preflight_only",
                "bundle_hashes": bundled.get("hashes", {}),
                "promotion_authorized": False,
                "record": record,
                "stages": self.stages,
            }

        gpu: dict = {"ok": True, "detail": "not-required-for-evaluate"}
        if mode in ("train", "resume"):
            gpu = await workflow.execute_activity(
                activities.gpu_preflight,
                spec,
                start_to_close_timeout=STAGE_TIMEOUTS["gpu_preflight"],
                retry_policy=retry,
            )
            self._record("gpu_preflight", gpu)

        trained: dict = {}
        if mode in ("train", "resume"):
            trained = await workflow.execute_activity(
                activities.train_candidate,
                spec,
                start_to_close_timeout=STAGE_TIMEOUTS["train_candidate"],
                heartbeat_timeout=timedelta(minutes=5),
                retry_policy=retry,
            )
            self._record("train_candidate", trained)
            self.status = "trained_pending_evaluation"

        evaluated = await workflow.execute_activity(
            activities.evaluate_candidate,
            spec,
            start_to_close_timeout=STAGE_TIMEOUTS["evaluate_candidate"],
            heartbeat_timeout=timedelta(minutes=10),
            retry_policy=retry,
        )
        self._record("evaluate_candidate", evaluated)

        verdict = str(evaluated.get("verdict", "")).strip().lower()
        passed = any(token in verdict for token in PASS_VERDICTS)
        status = "evaluated_pass_pending_human_promotion" if passed else "evaluated_hold"
        record = await workflow.execute_activity(
            activities.record_gate,
            args=[
                spec,
                {
                    "bundle_hashes": bundled.get("hashes", {}),
                    "gpu": gpu,
                    "checkpoint": trained.get("checkpoint", ""),
                    "gate_verdict": evaluated.get("verdict"),
                    "evaluation_reports": evaluated.get("reports", []),
                },
            ],
            start_to_close_timeout=STAGE_TIMEOUTS["record_gate"],
            retry_policy=retry,
        )
        self.status = status
        return {
            "package": spec["package"],
            "mode": mode,
            "status": status,
            "bundle_hashes": bundled.get("hashes", {}),
            "gate_verdict": evaluated.get("verdict"),
            "checkpoint": trained.get("checkpoint", ""),
            "promotion_authorized": False,
            "record": record,
            "stages": self.stages,
        }