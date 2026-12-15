# MLOps Pipeline for Financial Fraud Detection

> Master's thesis project | Ishmita Basu | Otto von Guericke University Magdeburg

This repository contains the implementation and evaluation evidence for a local fraud-detection MLOps prototype. It covers data preparation, independent batch ingestion, Feast feature contracts, tracked model development, research registration, a FastAPI prediction service, Docker packaging and batch-monitoring rules.

## Start here

| Need | Read |
| --- | --- |
| Understand the folders and how the pipelines connect | [Repository guide](docs/guides/repository_guide.md) |
| Copy PowerShell commands | [Run commands](docs/guides/run_commands.md) |
| Run CI checks and assess a model candidate | [CI and model gates](docs/guides/ci_and_model_gates.md) |
| See completed work, results and remaining thesis tasks | [Project status](docs/reports/project_status.md) |
| Find a stage plan, implementation guide or result | [Documentation index](docs/index.md) |
| Match the proposal to evaluation evidence | [Evaluation evidence matrix](docs/reports/evaluation_evidence_matrix.md) |
| Open the animated system walkthrough | [Video demo instructions](Video_demo/README.md) |

## Current result

The main workflow is complete through the original dataset's canonical final evaluation. The retained LightGBM is registered as `financial_fraud_lightgbm_research`, version 1, with `production_approved=false`.

Final test AP was **0.046860** and ROC-AUC **0.615593**. At the frozen validation maximum-F1 threshold, recall was **88.33%**, precision **4.53%** and alert share **69.97%**. This is weak practical discrimination. Full metrics and figures are in [Stage 14 results](docs/experiments/14_final_test_evaluation_results.md).

The local API, Docker serving path, registry loading and scored training monitoring reference are implemented. IBM AML and Handbook experiments provide separate supporting dataset/feature evidence in [cross-dataset analysis](studies/dataset_comparative_analysis.md).

## Workflow

1. Historical CSVs pass through profiling, safe cleaning and a versioned feature/label handoff.
2. Controlled experiments use frozen splits, train-fitted transformations and MLflow evidence.
3. The retained fitted model is evaluated, registered and deliberately loaded by the research API.
4. New transactions receive a score and fixed-threshold decision; predictions enter a local ledger.
5. Monitoring compares eligible later batches with the frozen reference and can recommend investigation.

Incremental CSV ingestion runs independently and stops after storing raw/clean records. A future training or model-replacement decision requires reviewed labelled data and explicit approval. [The ingestion documentation](docs/experiments/automated_data_pipeline.md#separation-from-the-ml-pipeline) explains this boundary.

## Repository layout

```text
Code snippets/
|-- stages/              Numbered main workflow runners
|-- fraud_detection/     Reusable features, modelling, serving and monitoring
|-- automation/          Independent inbox ingestion and task setup
|-- studies/             IBM AML and Handbook supporting studies
|-- notebooks/           Raw and post-cleaning EDA
|-- tests/               Automated behaviour, leakage and contract checks
|-- docs/
|   |-- guides/          Code explanations and run commands
|   |-- reports/         Current status and evaluation evidence
|   |-- experiments/     Stage plans, implementation notes and results
|   |-- images/          Evidence figures
|   `-- architecture/    Draw.io source
|-- data/examples/       Small tracked ingestion example
|-- feature_repo/        Feast feature data and metadata
|-- tools/               Documentation figure generation
`-- Video_demo/          Standalone animated walkthrough
```

The root also contains Docker, dependency and Feast configuration files. Local raw/cleaned CSVs, MLflow state, candidate data, serving bundles, monitoring outputs and the final-evaluation receipt retain their existing paths and Git exclusions. Their roles are listed in the [repository guide](docs/guides/repository_guide.md#local-data-and-state).

## Tests

From the thesis workspace:

```powershell
Push-Location ".\Code snippets"
try {
    & "..\masters_thesis\Scripts\python.exe" -m pytest tests -q
} finally {
    Pop-Location
}
```

If already inside `Code snippets/`, use `..\masters_thesis\Scripts\python.exe -m pytest tests -q`.

Latest user-reported local verification: **159 tests and 20 subtests passed**. See the [verification history](docs/reports/project_status.md#verification-history) for details and the [CI guide](docs/guides/ci_and_model_gates.md) for the hosted-run boundary.
