import fcntl
import json
import sys
import tempfile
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
