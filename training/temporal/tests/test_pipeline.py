"""Contract tests for the durable training pipeline.

These run against a real Temporal server (the SDK's test server) with fixture
activities, so the assertions are about workflow state, gating order and the
run record, not about a mocked SDK.
"""

from __future__ import annotations

import uuid

import pytest

from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from training.temporal import activities
from training.temporal.contracts import TASK_QUEUE, default_spec, validate_spec
from training.temporal.workflows import AerynzaTrainingPipeline

ACTIVITIES = [
    activities.validate_packs,
    activities.prepare_bundle,
    activities.gpu_preflight,
    activities.train_candidate,
    activities.evaluate_candidate,
    activities.record_gate,
]


async def run_pipeline(spec: dict) -> dict:
    async with await WorkflowEnvironment.start_time_skipping() as env:
        async with Worker(
            env.client,
            task_queue=TASK_QUEUE,
            workflows=[AerynzaTrainingPipeline],
            activities=ACTIVITIES,
        ):
            return await env.client.execute_workflow(
                AerynzaTrainingPipeline.run,
                spec,
                id=f"test-{uuid.uuid4()}",
                task_queue=TASK_QUEUE,
            )


def stage_names(result: dict) -> list[str]:
    return [stage["stage"] for stage in result.get("stages", [])]


def test_validate_spec_defaults_and_rejects_unknown_mode():
    spec = validate_spec({"package": "v256", "mode": "preflight"})
    assert spec["approvals"]["data_review"] is False
    assert spec["paths"]["bundle_dir"] == "training_packs/next_gpu/bundles/v256"
    with pytest.raises(ValueError):
        validate_spec({"package": "v256", "mode": "deploy"})


@pytest.mark.asyncio
async def test_preflight_validates_and_bundles_without_training():
    result = await run_pipeline(default_spec("v256", "preflight", dry_run=True))

    assert result["status"] == "preflight_only"
    assert stage_names(result) == ["validate_packs", "prepare_bundle", "trainer_validate_only"]
    assert result["promotion_authorized"] is False
    assert result["record"]["promotion_authorized"] is False


@pytest.mark.asyncio
async def test_train_without_approvals_never_reaches_gpu_or_disk():
    spec = default_spec("v256", "train", dry_run=True)
    spec["paths"]["output_dir"] = "checkpoints/should-not-be-touched"

    result = await run_pipeline(spec)

    assert result["status"] == "blocked"
    assert result["blocked_reason"] == "APPROVALS_MISSING"
    assert set(result["missing_approvals"]) == {"data_review", "persistent_storage"}
    assert result["stages"] == []
    assert result["promotion_authorized"] is False


@pytest.mark.asyncio
async def test_train_with_approvals_runs_in_order_and_holds_promotion():
    spec = default_spec("v256", "train", dry_run=True)
    spec["paths"]["output_dir"] = "checkpoints/v256-test"
    spec["approvals"]["data_review"] = True
    spec["approvals"]["persistent_storage"] = True
    spec["requested_by"] = "aerynzaos@gmail.com"

    result = await run_pipeline(spec)

    assert result["status"] in {
        "evaluated_pass_pending_human_promotion",
        "evaluated_hold",
    }
    assert stage_names(result) == [
        "validate_packs",
        "prepare_bundle",
        "gpu_preflight",
        "train_candidate",
        "evaluate_candidate",
    ]
    assert result["promotion_authorized"] is False
    assert result["record"]["approvals"]["data_review"] is True
    assert result["record"]["bundle_hashes"]


@pytest.mark.asyncio
async def test_train_with_parent_adapter_requires_parent_gate():
    spec = default_spec("v256", "train", dry_run=True)
    spec["paths"]["output_dir"] = "checkpoints/v256-test"
    spec["paths"]["parent_adapter"] = "checkpoints/v255"
    spec["approvals"]["data_review"] = True
    spec["approvals"]["persistent_storage"] = True

    result = await run_pipeline(spec)

    assert result["status"] == "blocked"
    assert result["missing_approvals"] == ["parent_gate"]


@pytest.mark.asyncio
async def test_evaluate_mode_needs_no_gpu_and_reports_verdict():
    spec = default_spec("v256", "evaluate", dry_run=True)
    spec["paths"]["output_dir"] = "checkpoints/v256-test"

    result = await run_pipeline(spec)

    assert "gpu_preflight" not in stage_names(result)
    assert stage_names(result) == [
        "validate_packs",
        "prepare_bundle",
        "evaluate_candidate",
    ]
    assert result["gate_verdict"] == "dry_run_pass"
    assert result["promotion_authorized"] is False