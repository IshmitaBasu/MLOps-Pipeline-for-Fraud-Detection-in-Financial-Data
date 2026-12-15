"""Candidate review gate behavior, including fail-closed evidence checks."""
from copy import deepcopy
import json
import subprocess
import sys

from fraud_detection.evaluation.release_gate import assess_candidate
from fraud_detection.serving.contract import MODEL_FEATURES


def evidence():
    return {"evidence_scope": "full_data", "partition": "validation", "test_split_evaluated": False,
            "run_id": "run-1", "split_sha256": "a" * 64, "dataset_sha256": "b" * 64,
            "validation_average_precision": 0.05, "workload_5pct_fraud_count_recall": 0.08,
            "workload_5pct_fraud_value_recall": 0.07, "model_features": list(MODEL_FEATURES), "classes": [0, 1]}


def test_comparable_candidate_passes_but_does_not_approve_deployment():
    result = assess_candidate(evidence(), evidence())
    assert result == {"passed": True, "failures": [], "deployment_approved": False}


def test_gate_rejects_invalid_or_incomparable_evidence():
    for key, value in (("evidence_scope", "smoke_test"), ("partition", "test"),
                       ("test_split_evaluated", True), ("split_sha256", "other"),
                       ("dataset_sha256", ""), ("validation_average_precision", float("nan")),
                       ("model_features", list(reversed(MODEL_FEATURES))), ("classes", [1, 0]),
                       ("workload_5pct_fraud_count_recall", 0.01), ("test_metric", 0.9)):
        candidate = deepcopy(evidence())
        candidate[key] = value
        assert not assess_candidate(candidate, evidence())["passed"], key


def test_command_returns_nonzero_for_failed_candidate(tmp_path):
    candidate = evidence()
    candidate["validation_average_precision"] = 0.0
    candidate_path = tmp_path / "candidate.json"
    reference_path = tmp_path / "reference.json"
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
    reference_path.write_text(json.dumps(evidence()), encoding="utf-8")
    result = subprocess.run([sys.executable, "-m", "fraud_detection.evaluation.release_gate",
                             str(candidate_path), str(reference_path)], capture_output=True, text=True, check=False)
    assert result.returncode == 1
    assert json.loads(result.stdout)["deployment_approved"] is False
