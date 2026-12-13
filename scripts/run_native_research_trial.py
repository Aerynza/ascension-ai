"""Run or explicitly resume a bounded local training trial."""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path


def write_receipt(path, receipt):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    temporary.replace(path)


def stop_trial_group(child):
    # The trainer may have local workers. Stop the entire trial session
    # before releasing its lock or recording that the trial has stopped.
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait()


def run(command, output, seconds, *, resume=False):
    if type(seconds) is not int or not 1 <= seconds <= 7200:
        raise ValueError("invalid time budget")
    if not command or not all(isinstance(arg, str) for arg in command):
        raise ValueError("explicit argument list required")
    if "--resume-latest" in command:
        raise ValueError("use the runner's explicit --resume option")

    output = Path(output).resolve()
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    receipt_path = output / "receipt.json"
    digest = hashlib.sha256(json.dumps(command).encode("utf-8")).hexdigest()
    env = dict(os.environ, AERYNZA_TRIAL_OUTPUT=str(output),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               WANDB_MODE="disabled")

    with (output / ".trial.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("trial is already running") from error

        attempt = 1
        argv = command
        if resume:
            previous = json.loads(receipt_path.read_text(encoding="utf-8"))
            if previous.get("command_sha256") != digest:
                raise ValueError("trial command identity does not match")
            if previous.get("status") not in {"running", "timed_out", "failed"}:
                raise ValueError("trial is not resumable")
            attempt = previous["attempt"] + 1
            argv = [*command, "--resume-latest"]

        receipt = {"status": "running", "attempt": attempt, "command_sha256": digest,
                   "production_promotion_authorized": False}
        write_receipt(receipt_path, receipt)
        with (output / "trial.log").open("ab" if resume else "wb") as log:
            try:
                with subprocess.Popen(argv, cwd=output, env=env,
                                      stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True, pass_fds=(lock.fileno(),)) as child:
                    try:
                        returncode = child.wait(timeout=seconds)
                    except subprocess.TimeoutExpired:
                        stop_trial_group(child)
                        receipt["status"] = "timed_out"
                    except KeyboardInterrupt:
                        stop_trial_group(child)
                        receipt["status"] = "failed"
                        raise
                    else:
                        receipt.update(status="completed" if returncode == 0 else "failed",
                                       returncode=returncode)
            except OSError:
                receipt["status"] = "failed"
                raise
            finally:
                write_receipt(receipt_path, receipt)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--seconds", required=True, type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    result = run(command, a.output, a.seconds, resume=a.resume)
    print(json.dumps(result))
    sys.exit(0 if result["status"] == "completed" else 1)
