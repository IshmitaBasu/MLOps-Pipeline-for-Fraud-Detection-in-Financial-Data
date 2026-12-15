"""Validation-only candidate checks; passing never approves deployment."""

from __future__ import annotations

import math
import json
import re
import argparse
from pathlib import Path
from typing import Any, Mapping

from fraud_detection.serving.contract import MODEL_FEATURES

METRICS = ("validation_average_precision", "workload_5pct_fraud_count_recall", "workload_5pct_fraud_value_recall")


def assess_candidate(candidate: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, Any]:
    """Check comparable validation evidence and the existing serving interface.

    Evidence is a documented assertion supplied by the caller, not independent
    verification of provenance. A passing result is a review input only.
    """
    failures = []
    for name, evidence in (("candidate", candidate), ("reference", reference)):
        if evidence.get("evidence_scope") != "full_data" or evidence.get("partition") != "validation":
            failures.append(f"{name}: full-data validation evidence required")
        if evidence.get("test_split_evaluated") is not False:
            failures.append(f"{name}: test isolation must be declared")
        if any(str(key).lower().startswith("test_") and key != "test_split_evaluated" for key in evidence):
            failures.append(f"{name}: test metrics are prohibited")
        for field in ("run_id", "split_sha256", "dataset_sha256"):
            value = evidence.get(field)
            if not isinstance(value, str) or not value.strip():
                failures.append(f"{name}: missing {field}")
        for field in ("split_sha256", "dataset_sha256"):
            if not isinstance(evidence.get(field), str) or not re.fullmatch(r"[0-9a-f]{64}", evidence[field]):
                failures.append(f"{name}: invalid {field}")
        for metric in METRICS:
            value = evidence.get(metric)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                failures.append(f"{name}: invalid {metric}")
    for field in ("split_sha256", "dataset_sha256"):
        if not candidate.get(field) or candidate.get(field) != reference.get(field):
            failures.append(f"candidate and reference {field} differ")
    if candidate.get("model_features") != MODEL_FEATURES:
        failures.append("candidate: feature names or order differ from serving contract")
    if candidate.get("classes") != [0, 1]:
        failures.append("candidate: binary class order must be [0, 1]")
    for metric in METRICS:
        a, b = candidate.get(metric), reference.get(metric)
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (a, b)) and a < b:
            failures.append(f"candidate: {metric} is below reference")
    return {"passed": not failures, "failures": failures, "deployment_approved": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path, help="Candidate validation evidence JSON")
    parser.add_argument("reference", type=Path, help="Reference validation evidence JSON")
    args = parser.parse_args()
    try:
        candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        if not isinstance(candidate, dict) or not isinstance(reference, dict):
            raise ValueError("Evidence must be JSON objects.")
        result = assess_candidate(candidate, reference)
    except (OSError, ValueError) as exc:
        result = {"passed": False, "failures": [str(exc)], "deployment_approved": False}
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
