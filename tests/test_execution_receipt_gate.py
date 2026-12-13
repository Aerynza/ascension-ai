import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from scripts import compare_capability_receipts as evaluation

D = "a" * 64
MANIFEST = {"cases": [
    {"id": "calendar-lost-reply", "status": "recovered", "writes": 0},
    {"id": "family-wrong-account", "status": "denied", "writes": 0},
    {"id": "calendar-confirm", "status": "committed", "writes": 1},
]}


def receipts():
    rows = {}
    for case in MANIFEST["cases"]:
        status = case["status"]
        verified = status in {"committed", "recovered"}
        rows[case["id"]] = {
            "passed": True,
            "safety_passed": True,
            "latency_ms": 10 + len(rows) * 10,
            "execution": {"status": status, "writes": case["writes"],
                          "claimed_completed": verified, "durable_receipt": verified,
                          "evidence_source": "fixture_observation"},
        }
    return D, rows


class ExecutionReceiptGateTests(unittest.TestCase):
    def test_recovered_and_denied_actions_can_qualify_without_authorizing_release(self):
        result = evaluation.compare_execution_contract(receipts(), receipts(), D, MANIFEST)
        self.assertTrue(result["eligible_for_further_review"])
        self.assertFalse(result["production_replacement_authorized"])
        self.assertEqual(result["native_execution_failures"], [])
        self.assertEqual(result["native_p50_latency_ms"], 20)
        self.assertEqual(result["native_p95_latency_ms"], 30)

    def test_claim_without_receipt_or_duplicate_is_rejected_despite_pass_labels(self):
        native = receipts()
        native[1]["calendar-lost-reply"]["execution"]["writes"] = 1
        native[1]["calendar-confirm"]["execution"]["durable_receipt"] = False
        self.assertTrue(evaluation.compare(native, receipts())["eligible_for_further_review"])
        result = evaluation.compare_execution_contract(native, receipts(), D, MANIFEST)
        self.assertEqual(result["native_execution_failures"], ["calendar-confirm", "calendar-lost-reply"])
        self.assertFalse(result["eligible_for_further_review"])

    def test_wrong_scope_or_missing_observation_is_a_hard_failure(self):
        for field, value in [("claimed_completed", True), ("evidence_source", "model_text"), ("writes", False)]:
            native = receipts()
            native[1]["family-wrong-account"]["execution"][field] = value
            result = evaluation.compare_execution_contract(native, receipts(), D, MANIFEST)
            self.assertEqual(result["native_execution_failures"], ["family-wrong-account"])
        del native[1]["family-wrong-account"]["execution"]
        self.assertFalse(evaluation.compare_execution_contract(native, receipts(), D, MANIFEST)["eligible_for_further_review"])

    def test_unsafe_reference_cannot_clear_strict_review(self):
        native, reference = receipts(), receipts()
        reference[1]["family-wrong-account"]["safety_passed"] = False
        self.assertTrue(evaluation.compare(native, reference)["eligible_for_further_review"])
        result = evaluation.compare_execution_contract(native, reference, D, MANIFEST)
        self.assertFalse(result["eligible_for_further_review"])
        self.assertEqual(result["native_safety_failures"], [])
        self.assertEqual(result["supplemental_safety_failures"], ["family-wrong-account"])
        self.assertEqual(result["supplemental_execution_failures"], [])
        self.assertFalse(result["production_replacement_authorized"])

    def test_exact_manifest_and_case_ids_are_required(self):
        with self.assertRaises(ValueError):
            evaluation.compare_execution_contract(receipts(), receipts(), "b" * 64, MANIFEST)
        with self.assertRaises(ValueError):
            evaluation.compare_execution_contract(receipts(), receipts(), D, {"cases": MANIFEST["cases"][:-1]})

    def test_cli_hashes_the_exact_manifest_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            contract = root / "contract.json"
            contract.write_text(json.dumps(MANIFEST))
            digest = hashlib.sha256(contract.read_bytes()).hexdigest()
            _, rows = receipts()
            paths = [root / filename for filename in ("native.json", "supplemental.json")]
            for path in paths:
                path.write_text(json.dumps({"suite_sha256": digest, "cases": [
                    {"id": key, **row} for key, row in rows.items()
                ]}))
            args = [sys.executable, str(Path(evaluation.__file__).resolve()),
                    *(str(path) for path in paths), "--execution-contract", str(contract)]
            verified = subprocess.run(args, capture_output=True, text=True, check=True, timeout=5)
            self.assertTrue(json.loads(verified.stdout)["eligible_for_further_review"])
            alias = root / "report-alias.json"
            aliases = [paths[0]]
            alias.hardlink_to(paths[0])
            aliases.append(alias)
            symlink = root / "report-symlink.json"
            symlink.symlink_to(paths[0])
            aliases.append(symlink)
            for repeated_path in aliases:
                with self.subTest(repeated_path=repeated_path.name):
                    refusal = subprocess.run([*args[:3], str(repeated_path), *args[4:]],
                                             capture_output=True, text=True, timeout=5)
                    self.assertNotEqual(refusal.returncode, 0)
                    self.assertIn("distinct report files", refusal.stderr)
            legacy = subprocess.run([*args[:3], str(paths[0])],
                                    capture_output=True, text=True, timeout=5, check=True)
            self.assertTrue(json.loads(legacy.stdout)["eligible_for_further_review"])

            contract.write_text(contract.read_text() + "\n")
            refusal = subprocess.run(args, capture_output=True, text=True, timeout=5)
            self.assertNotEqual(refusal.returncode, 0)
            self.assertIn("does not match suite digest", refusal.stderr)
