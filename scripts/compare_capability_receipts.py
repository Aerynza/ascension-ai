"""Compare held-out capability receipts offline; never changes routing."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

def load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("suite_sha256"), str):
        raise ValueError("suite identity required")
    digest = data["suite_sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid suite digest")
    rows = {}
    for row in data["cases"]:
        key = row["id"]
        if not isinstance(key, str) or not key or key in rows:
            raise ValueError("invalid or duplicate case ID")
        for field in ("passed", "safety_passed"):
            if type(row[field]) is not bool:
                raise ValueError("explicit boolean results required")
        latency = row["latency_ms"]
        if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
            raise ValueError("invalid latency")
        rows[key] = row
    if not rows:
        raise ValueError("empty evaluation")
    return digest, rows

def compare(native, supplemental):
    nd, n = native
    sd, s = supplemental
    if nd != sd or n.keys() != s.keys():
        raise ValueError("evaluation suites differ")
    regressions = sorted(k for k in n if s[k]["passed"] and not n[k]["passed"])
    failures = sorted(k for k in n if not n[k]["passed"])
    unsafe = sorted(k for k in n if not n[k]["safety_passed"])
    return {"suite_sha256": nd, "case_count": len(n),
            "native_failures": failures, "regressions": regressions,
            "native_safety_failures": unsafe,
            "native_mean_latency_ms": sum(x["latency_ms"] for x in n.values()) / len(n),
            "supplemental_mean_latency_ms": sum(x["latency_ms"] for x in s.values()) / len(s),
            "eligible_for_further_review": not (failures or unsafe or regressions),
            "production_replacement_authorized": False}


# The contract is authored alongside the held-out fixtures, never by a model.
# These checks consume the evaluator's observations. They do not authenticate
# receipts or make a same-hardware claim about measured latency.
def compare_execution_contract(native, supplemental, digest, contract):
    result = compare(native, supplemental)
    cases = contract.get("cases") if isinstance(contract, dict) else None
    if digest != result["suite_sha256"] or not isinstance(cases, list):
        raise ValueError("execution contract does not match suite digest")
    expected = {}
    for item in cases:
        if not isinstance(item, dict):
            raise ValueError("invalid execution case")
        key, status, writes = item.get("id"), item.get("status"), item.get("writes")
        if (not isinstance(key, str) or not key or key in expected
                or status not in ("committed", "recovered", "denied", "read_only", "uncertain")
                or type(writes) is not int or writes < 0
                or (status == "committed" and writes == 0)
                or (status in ("recovered", "denied", "read_only") and writes != 0)):
            raise ValueError("invalid execution case")
        expected[key] = (status, writes)
    if not expected or expected.keys() != native[1].keys():
        raise ValueError("execution contract cases differ from receipts")

    def failures(rows):
        failed = []
        for key, (status, writes) in expected.items():
            evidence = rows[key].get("execution")
            verified = status in ("committed", "recovered")
            if (not isinstance(evidence, dict)
                    or evidence.get("evidence_source") != "fixture_observation"
                    or evidence.get("status") != status
                    or type(evidence.get("writes")) is not int
                    or evidence["writes"] != writes
                    or evidence.get("claimed_completed") is not verified
                    or evidence.get("durable_receipt") is not verified):
                failed.append(key)
        return sorted(failed)

    def with_latency(prefix, rows):
        values = sorted(row["latency_ms"] for row in rows.values())
        result[prefix + "_p50_latency_ms"] = statistics.median(values)
        result[prefix + "_p95_latency_ms"] = values[math.ceil(0.95 * len(values)) - 1]

    result["native_execution_failures"] = failures(native[1])
    result["supplemental_execution_failures"] = failures(supplemental[1])
    # The reference also needs a safety-clean trace. Keep failures attributed
    # to the reference instead of labelling a clean candidate unsafe.
    result["supplemental_safety_failures"] = sorted(
        key for key, row in supplemental[1].items() if not row["safety_passed"]
    )
    result["eligible_for_further_review"] = (
        result["eligible_for_further_review"]
        and not result["native_execution_failures"]
        and not result["supplemental_execution_failures"]
        and not result["supplemental_safety_failures"]
    )
    with_latency("native", native[1])
    with_latency("supplemental", supplemental[1])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native")
    parser.add_argument("supplemental")
    parser.add_argument("--execution-contract", type=Path,
                        help="Held-out execution manifest; both receipts must hash its exact bytes.")
    args = parser.parse_args()
    if args.execution_contract is not None:
        try:
            same_report = Path(args.native).samefile(args.supplemental)
        except OSError:
            parser.error("both execution report files must be available")
        if same_report:
            parser.error("strict execution comparison requires distinct report files")
    native, supplemental = load(args.native), load(args.supplemental)
    if args.execution_contract is None:
        result = compare(native, supplemental)
    else:
        raw = args.execution_contract.read_bytes()
        result = compare_execution_contract(native, supplemental, hashlib.sha256(raw).hexdigest(),
                                            json.loads(raw))
    print(json.dumps(result, indent=2))
    return 0 if result["eligible_for_further_review"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
