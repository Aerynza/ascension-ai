"""Start a durable Aerynza training run.

Examples (local dev server):
    python -m training.temporal.start --mode preflight --dry-run
    python -m training.temporal.start --mode preflight
    python -m training.temporal.start --mode train --output-dir checkpoints/v256 \
        --approve data_review,persistent_storage --requested-by aerynzaos@gmail.com --wait

The same command against Temporal Cloud only needs TEMPORAL_ADDRESS,
TEMPORAL_NAMESPACE and TEMPORAL_API_KEY in the environment.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from temporalio.client import Client

from training.temporal.contracts import APPROVAL_KEYS, TASK_QUEUE, default_spec, validate_spec
from training.temporal.worker import connection_options
from training.temporal.workflows import AerynzaTrainingPipeline


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start the Aerynza durable training pipeline")
    parser.add_argument("--package", default="v256")
    parser.add_argument("--mode", default="preflight", choices=["preflight", "train", "resume", "evaluate"])
    parser.add_argument("--bundle-dir", default=None)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--parent-adapter", default="")
    parser.add_argument("--resume-checkpoint", default="auto")
    parser.add_argument("--approve", default="", help=f"comma list of {APPROVAL_KEYS}")
    parser.add_argument("--requested-by", default="")
    parser.add_argument("--dry-run", action="store_true", help="fixture activities, no GPU, no disk writes")
    parser.add_argument("--wait", action="store_true", help="wait for the result and print it")
    parser.add_argument("--workflow-id", default="")
    parser.add_argument(
        "--worker",
        action="store_true",
        help="run a worker in this process too (CI/one-box use); the GPU host normally runs worker.py",
    )
    return parser.parse_args(argv)


def build_spec(args: argparse.Namespace) -> dict:
    spec = default_spec(package=args.package, mode=args.mode, dry_run=args.dry_run)
    if args.bundle_dir:
        spec["paths"]["bundle_dir"] = args.bundle_dir
    spec["paths"]["output_dir"] = args.output_dir
    spec["paths"]["parent_adapter"] = args.parent_adapter
    spec["paths"]["resume_checkpoint"] = args.resume_checkpoint
    requested = {name.strip() for name in args.approve.split(",") if name.strip()}
    unknown = requested - set(APPROVAL_KEYS)
    if unknown:
        raise SystemExit(f"unknown approval keys: {sorted(unknown)}")
    for key in requested:
        spec["approvals"][key] = True
    spec["requested_by"] = args.requested_by
    return validate_spec(spec)


async def main(argv: list[str]) -> int:
    args = parse_args(argv)
    spec = build_spec(args)
    workflow_id = args.workflow_id or (
        f"aerynza-training-{spec['package']}-{spec['mode']}-"
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    )
    client = await Client.connect(**connection_options())
    worker_task = None
    if args.worker:
        from temporalio.worker import Worker

        from training.temporal.worker import ACTIVITIES

        worker = Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[AerynzaTrainingPipeline],
            activities=ACTIVITIES,
        )
        worker_task = asyncio.create_task(worker.run())
    try:
        handle = await client.start_workflow(
            AerynzaTrainingPipeline.run,
            spec,
            id=workflow_id,
            task_queue=TASK_QUEUE,
        )
        print(json.dumps({"workflow_id": workflow_id, "run_id": handle.result_run_id, "started": True}))
        if not args.wait:
            return 0
        result = await handle.result()
        print(json.dumps(result, indent=2, default=str))
        return 0 if result.get("status") != "blocked" else 2
    finally:
        if worker_task is not None:
            worker_task.cancel()
            try:
                await worker_task
            except asyncio.CancelledError:
                pass


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1:])))