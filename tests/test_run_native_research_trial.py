import fcntl
import json
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from scripts.run_native_research_trial import run

class TrialRunnerTests(unittest.TestCase):
    def test_success_and_isolation(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "trial"
            result = run([sys.executable, "-c", "import os; print(os.environ['HF_HUB_OFFLINE'])"], output, 10)
            self.assertEqual(result["status"], "completed")
            self.assertFalse(result["production_promotion_authorized"])
            self.assertEqual((output / "trial.log").read_text().strip(), "1")
            self.assertEqual(json.loads((output / "receipt.json").read_text()), result)
            with self.assertRaises(FileExistsError):
                run([sys.executable, "-c", "pass"], output, 10)

    def test_failure_and_timeout(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(run([sys.executable, "-c", "raise SystemExit(3)"], Path(root)/"fail", 10)["returncode"], 3)
            self.assertEqual(run([sys.executable, "-c", "import time; time.sleep(5)"], Path(root)/"timeout", 1)["status"], "timed_out")

    def test_interrupted_trial_children_cannot_write_after_receipt(self):
        helper = """
from pathlib import Path
import time
Path("helper-ready").touch()
until = time.monotonic() + 5
while time.monotonic() < until:
    if Path("after-stop").exists():
        Path("late-write").write_text("helper continued after trial stopped")
        break
    time.sleep(0.03)
"""
        launch = (
            "import subprocess,sys,time;"
            "subprocess.Popen([sys.executable,'-c',sys.argv[1]]);"
            "time.sleep(10)"
        )
        command = [sys.executable, "-c", launch, helper]
        for mode in ("timeout", "interrupt"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as root:
                output = Path(root) / "trial"
                if mode == "timeout":
                    self.assertEqual(run(command, output, 1)["status"], "timed_out")
                else:
                    script = Path(__file__).resolve().parents[1] / "scripts" / "run_native_research_trial.py"
                    runner = subprocess.Popen(
                        [sys.executable, str(script), "--output", str(output), "--seconds", "8", "--", *command],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    try:
                        deadline = time.monotonic() + 3
                        while not (output / "helper-ready").exists() and time.monotonic() < deadline:
                            time.sleep(0.025)
                        self.assertTrue((output / "helper-ready").exists(), "child did not start")
                        runner.send_signal(signal.SIGINT)
                        self.assertNotEqual(runner.wait(timeout=4), 0)
                    finally:
                        if runner.poll() is None:
                            runner.kill()
                            runner.wait()
                self.assertTrue((output / "helper-ready").exists(), "child did not start")
                (output / "after-stop").touch()
                deadline = time.monotonic() + 0.5
                while time.monotonic() < deadline and not (output / "late-write").exists():
                    time.sleep(0.025)
                self.assertFalse((output / "late-write").exists(), "a stopped trial wrote after its receipt")
                if mode == "interrupt":
                    self.assertEqual(json.loads((output / "receipt.json").read_text())["status"], "failed")

    def test_explicit_resume_checks_identity_and_appends_to_log(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "trial"
            command = [sys.executable, "-c", """
from pathlib import Path
import sys
checkpoint = Path("checkpoint")
if "--resume-latest" not in sys.argv:
    checkpoint.write_text("step 1")
    print("interrupted")
    raise SystemExit(3)
assert checkpoint.read_text() == "step 1"
print("resumed")
"""]
            first = run(command, output, 10)
            self.assertEqual(first["status"], "failed")
            with self.assertRaisesRegex(ValueError, "identity"):
                run([*command, "different"], output, 10, resume=True)
            with (output / ".trial.lock").open("ab") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(ValueError, "already running"):
                    run(command, output, 10, resume=True)
            resumed = run(command, output, 10, resume=True)
            self.assertEqual((resumed["status"], resumed["attempt"]), ("completed", 2))
            self.assertEqual((output / "trial.log").read_text().splitlines(), ["interrupted", "resumed"])
            with self.assertRaisesRegex(ValueError, "not resumable"):
                run(command, output, 10, resume=True)

    def test_invalid_budget(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                run([sys.executable], Path(root)/"invalid", 0)

if __name__ == "__main__":
    unittest.main()
