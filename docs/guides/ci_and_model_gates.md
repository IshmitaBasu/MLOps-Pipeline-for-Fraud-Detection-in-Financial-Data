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

## Recorded verification and operational constraints

On 15 December 2026, a user-reported local full-suite run completed with **159 tests and 20 subtests passed**, with two non-failing MLflow and Starlette warnings, in 35.69 seconds. The user also reported a successful local Docker build and a synthetic container check: readiness and prediction both returned HTTP 200. The container shut down normally. The user supplied screenshots of hosted CI runs: run #1 for `f9c4f63` passed with two Node.js action deprecation warnings; run #2 for `cb097cb` passed after the actions were updated.

The [manual delivery run #3](https://github.com/IshmitaBasu/MLOps-Pipeline-for-Fraud-Detection-in-Financial-Data/actions/runs/49466321023) for commit `cb097cb181f8a8aed93070e83531f3666e2ea7ec` succeeded on its second attempt on 15 December 2026. GitHub's job records show successful `tests`, `container`, `release-preflight`, and `publish-research-image` jobs on attempt 2. The user reported approving the requested review. Attempt 1 passed CI and preflight but the publish job ended with a registry `denied` response after uploading layers; its exact cause was not established. No deletion was needed before the successful retry. This distinguishes the completed second attempt from the unsuccessful first one.

The user confirmed that the tag appeared, and a read-only registry manifest request independently returned HTTP 200 for `ghcr.io/ishmitabasu/financial-fraud-research-api:sha-cb097cb181f8a8aed93070e83531f3666e2ea7ec`, with OCI index digest `sha256:279e263a6a7da8cecbb378f2a8827ffccddecea33058cd47f3ae64b697ba81d4`. The package was shown as public. The digest identifies the published index; no independent local pull or real-model serving test was performed as part of this verification.

An earlier local suite run failed while Matplotlib allocated memory for a plot; the user also reported a system crash. A later memory snapshot showed approximately 0.5 GB available of 15.2 GB physical RAM, but does not establish the cause of that crash. The subsequent full suite passed. On a memory-constrained machine, save work and avoid running a full test suite and Docker build simultaneously. Synthetic checks exercise software behaviour and do not measure real model quality.

## Thesis-ready implementation description

The prototype defines a GitHub Actions continuous-integration workflow triggered by code pushes, pull requests or manual dispatch. One job checks selected Python errors, exercises a small synthetic data-ingestion and model-validation path, tests the model review gate and runs the regression suite. A separate job builds the serving image and checks startup, readiness and a prediction with disposable synthetic model and Feast artifacts. The synthetic serving manifest is a test fixture, not the evaluated research model. The workflow definition is present in the repository; local results and a verified hosted run must be reported separately.

For future candidate assessment, a command-line gate compares declared validation results with a reference under matching dataset and split identifiers. It checks average precision, fraud-count and fraud-value recall at a 5% review workload, feature order and class order. The gate does not independently verify the evidence or approve a model. Existing serving checks perform separate frozen-bundle verification. A manually initiated, approval-controlled image delivery run succeeded for commit `cb097cb` and published the API image. The user acted as reviewer for this prototype, so the approval demonstrates a manual control rather than independent review. Real-candidate gating, model registration, deployment and promotion remain separate.

## Approval-controlled research image delivery

The revised workflow adds a manual-only delivery path for the `main` branch. The normal `tests` and `container` jobs must first pass in the same run. A preflight then checks the `research-release` environment through the GitHub API and fails if it does not have a nonempty required-reviewers rule. The publish job references that environment, so GitHub can require approval before the job starts. It rechecks the rule, rebuilds an image for that commit, tests that exact image with synthetic artifacts, and publishes it as `ghcr.io/<owner>/financial-fraud-research-api:sha-<full-commit-sha>`. It uses the job-scoped GitHub token and writes no `latest` tag. The image does not include the private model bundle, Feast state or credentials; registry delivery is not model deployment or production approval.

Before use, a repository administrator must create the `research-release` environment under **Settings → Environments**, configure at least one required reviewer, and disable administrator bypass if that option is available. Review GitHub's [environment setup and plan restrictions](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) and [deployment review instructions](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/review-deployments). Required reviewers may be unavailable for a private repository on some plans. If the current user is the sole reviewer, self-review settings must allow that user to approve, or another eligible reviewer must be designated. The rule check confirms that reviewers are configured; GitHub, repository settings and permissions enforce the actual approval. An administrator who can change those settings can affect that protection.

To repeat delivery, select **Research prototype CI → Run workflow** on `main`. Check that both CI jobs succeed, the preflight succeeds and the publish job waits for the configured review. Only an authorized reviewer should approve it. Inspect the job summary, image tag, digest and package visibility afterward. A failure to query the environment blocks delivery. Running the workflow on a push or pull request only runs CI; it does not publish the image. A successful run for one commit is not evidence that a later commit passed.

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
