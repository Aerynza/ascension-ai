"""Let the contract tests run offline when a test-server binary is already present.

The SDK downloads a Temporal test server on first use. On CI that download is
fine. On an air-gapped box (or a locked-down sandbox) it is the only network
call the test file makes, so `TEMPORAL_TEST_SERVER_PATH` points at a binary the
operator already has and nothing is fetched.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from training.temporal.tests import test_pipeline


@pytest.fixture(autouse=True)
def _offline_test_server(monkeypatch):
    existing = os.environ.get("TEMPORAL_TEST_SERVER_PATH", "").strip()
    if existing and Path(existing).is_file():
        original = test_pipeline.run_pipeline

        async def offline_run_pipeline(spec: dict) -> dict:
            import uuid

            from temporalio.testing import WorkflowEnvironment
            from temporalio.worker import Worker

            from training.temporal.contracts import TASK_QUEUE
            from training.temporal.workflows import AerynzaTrainingPipeline

            async with await WorkflowEnvironment.start_time_skipping(
                test_server_existing_path=existing
            ) as env:
                async with Worker(
                    env.client,
                    task_queue=TASK_QUEUE,
                    workflows=[AerynzaTrainingPipeline],
                    activities=test_pipeline.ACTIVITIES,
                ):
                    return await env.client.execute_workflow(
                        AerynzaTrainingPipeline.run,
                        spec,
                        id=f"test-{uuid.uuid4()}",
                        task_queue=TASK_QUEUE,
                    )

        monkeypatch.setattr(test_pipeline, "run_pipeline", offline_run_pipeline)