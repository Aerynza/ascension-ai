"""Worker entrypoint for the Aerynza training task queue.

Run this on the machine that actually holds the GPU and the persistent
checkpoint volume. Nothing else in the pipeline needs to be co-located.

Cloud:
    TEMPORAL_ADDRESS=<namespace>.<account>.tmprl.cloud:7233
    TEMPORAL_NAMESPACE=<namespace>.<account>
    TEMPORAL_API_KEY=<api key>
Local dev:
    TEMPORAL_ADDRESS=localhost:7233 TEMPORAL_NAMESPACE=default
"""

from __future__ import annotations

import asyncio
import os

from temporalio.client import Client
from temporalio.worker import Worker

from training.temporal.activities import (
    evaluate_candidate,
    gpu_preflight,
    prepare_bundle,
    record_gate,
    train_candidate,
    validate_packs,
)
from training.temporal.contracts import TASK_QUEUE
from training.temporal.workflows import AerynzaTrainingPipeline

ACTIVITIES = [
    validate_packs,
    prepare_bundle,
    gpu_preflight,
    train_candidate,
    evaluate_candidate,
    record_gate,
]


def connection_options() -> dict:
    address = os.environ.get("TEMPORAL_ADDRESS", "localhost:7233")
    namespace = os.environ.get("TEMPORAL_NAMESPACE", "default")
    api_key = os.environ.get("TEMPORAL_API_KEY") or None
    # Cloud always needs TLS; a local dev server does not. An API key implies TLS.
    tls = api_key is not None or address.endswith(":443")
    return {"target_host": address, "namespace": namespace, "api_key": api_key, "tls": tls}


async def main() -> None:
    client = await Client.connect(**connection_options())
    worker = Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[AerynzaTrainingPipeline],
        activities=ACTIVITIES,
    )
    print(f"aerynza training worker polling {os.environ.get('TEMPORAL_ADDRESS', 'localhost:7233')}"
          f" queue={TASK_QUEUE}", flush=True)
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())