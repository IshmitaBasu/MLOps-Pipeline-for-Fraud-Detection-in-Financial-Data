# CI and model review gates

The GitHub Actions workflow `.github/workflows/ci.yml` runs on pushes, pull requests and manual requests after it is pushed to GitHub and Actions is enabled. It runs a focused Ruff check for syntax and critical errors, a small synthetic ingestion/LightGBM validation smoke test, and the full test suite. A separate job builds the existing API Docker image and starts the real API with a disposable synthetic model and Feast state, then checks `/health/ready` and `/predict`. That fixture deliberately imitates the frozen manifest to exercise checks; it is not the evaluated model, does not contain real data and is not evidence of research performance or real-bundle readiness.

Locally, from the repository root, run:

```powershell
..\masters_thesis\Scripts\python.exe -m ruff check --select E9,F63,F7,F82 fraud_detection automation stages tests tools
..\masters_thesis\Scripts\python.exe -m pytest tests/test_ci_smoke.py tests/test_release_gate.py -q
..\masters_thesis\Scripts\python.exe -m pytest tests -q
docker build -t fraud-research-ci .
docker run --rm -e PYTHONPATH=/app -v "${PWD}/tools:/ci:ro" fraud-research-ci python /ci/ci_container_check.py
```

Ruff version 0.12.12 is used in CI. The full dependency list is installed from `requirements.txt`; the Docker image uses `requirements-serving.txt`. The workflow installs packages but neither commits data nor deploys a model. A local result is not proof that the hosted workflow ran; inspect the GitHub Actions run after pushing.

## Review gate for future candidates

`python -m fraud_detection.evaluation.release_gate candidate.json reference.json` compares two evidence objects and exits 0 only when the checks pass. Each JSON object must contain:

```json
{
  "evidence_scope": "full_data",
  "partition": "validation",
  "test_split_evaluated": false,
  "run_id": "replace-with-actual-MLflow-run-id",
  "dataset_sha256": "<64 lowercase hexadecimal characters>",
  "split_sha256": "<64 lowercase hexadecimal characters>",
  "validation_average_precision": 0.05,
  "workload_5pct_fraud_count_recall": 0.08,
  "workload_5pct_fraud_value_recall": 0.07,
  "model_features": ["transaction_type", "merchant_category", "location", "device_used", "payment_channel", "amount", "time_since_last_transaction", "spending_deviation_score", "velocity_score", "geo_anomaly_score", "sender_prior_transaction_count", "sender_location_prior_transaction_count", "is_new_location_for_returning_sender"],
  "classes": [0, 1]
}
```

The values above illustrate the format only. Use actual independently recorded validation metrics, dataset and split hashes and run IDs for both models. The candidate must match the reference dataset and split, have finite metrics in [0, 1], and meet or exceed its average precision and fraud-count and fraud-value recall at the same 5% review workload. Its feature order and binary class order must match the serving contract. Missing, smoke, test, incomparable, invalid or regressed evidence fails. The consumed original test set must not be used for another model selection.

This gate checks supplied assertions; it does not retrieve MLflow evidence, verify hashes against files, inspect serialized model bytes, or prove provenance. A reviewer must verify the source artifacts, runtime and model/API parity using the checks in the [registration guide](../experiments/16_research_model_registration.md). Existing serving verification separately checks the frozen bundle's checksums, package versions, feature order and history state. The CI job tests the gate itself with synthetic values; it does not gate a real model release. No workflow currently calls the gate on a real candidate, registers a model or performs deployment. A pass reports `deployment_approved: false` and is only an input to a human decision.
