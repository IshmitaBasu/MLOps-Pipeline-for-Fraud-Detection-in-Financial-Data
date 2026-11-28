# Run commands

This is the command reference for the existing workflows. Completed model experiments do not need to be repeated to navigate the project. The Stage 14 canonical final evaluation has already been consumed; its recorded results remain the evidence.

Unless a section says otherwise, run commands in PowerShell from the thesis workspace, one level above the implementation repository:

```powershell
Set-Location "D:\Germany\Documents\Magdeburg\Semester Documents\Sem 5\Thesis"
```

The interpreter is `masters_thesis/Scripts/python.exe`; the implementation is in `Code snippets/`. Keep a running API, MLflow UI or demo server in its own terminal. Stop that server with `Ctrl+C` when finished.

Use the [repository guide](repository_guide.md) to understand the files and the [project status](../reports/project_status.md) to interpret results.

## Find a command

| Task | Section |
| --- | --- |
| Historical data, Feast and model experiments | [Data preparation and model experiments](#data-preparation-and-model-experiments) |
| Automated checks | [Tests from the thesis workspace](#tests-from-the-thesis-workspace), [inside the repository](#tests-from-either-working-directory) |
| Experiment tracking | [MLflow interface](#mlflow-interface) |
| Registered model verification | [Research model registry](#research-model-registry) |
| Build/run/inspect the container | [Dockerized research API](#dockerized-research-api) |
| Generate evidence figures | [Documentation figures](#documentation-figures) |
| New CSV batch | [Incremental ingestion](#incremental-ingestion) |
| API serving | [Local prediction API](#local-prediction-api) |
| Training diagnostics and batch monitoring | [Diagnostics and monitoring](#training-diagnostics-and-monitoring) |
| IBM AML and Handbook | [Supporting dataset studies](#supporting-dataset-studies) |
| Presentation page | [Animated presentation](#animated-presentation) |

## Data preparation and model experiments

From the thesis workspace, run the preprocessing script with:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\02_data_pipeline_preprocessing.py"
```

Stage 02 writes the canonical `v1` gold CSV and Parquet feature/label handoff used by the current ML pipeline. Register the definitions after the handoff files exist:

```powershell
Push-Location ".\Code snippets"
& "..\masters_thesis\Scripts\feast.exe" apply
Pop-Location
```

The notebook paths are listed below. Raw EDA (01) precedes cleaning; post-cleaning EDA (03) follows Stage 02:

```text
notebooks/01_initial_raw_data_eda.ipynb
notebooks/03_exploratory_data_analysis.ipynb
```

The EDA notebooks display tables and charts inline. They do not save separate PNG, SVG, or chart-output files.

Run a quick MLflow smoke baseline comparison with:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\04_baseline_model_comparison_with_mlflow.py" --sample-rows 50000 --skip-data-hash
```

Run the full original-feature baseline comparison with:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\04_baseline_model_comparison_with_mlflow.py"
```

Run an optional Decision Tree or sampled k-NN check only if you need a sensitivity analysis:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\04_baseline_model_comparison_with_mlflow.py" --models decision_tree_depth_10 knn_neighbors_31 --sample-rows 50000 --skip-data-hash
```

The baseline comparison uses Feast by default. The old direct-CSV path remains available only as an explicit fallback by adding `--data-source csv`.

Run a quick technical smoke check of the feature experiment with:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\05_feature_engineering_with_mlflow.py" --sample-rows 50000 --skip-data-hash
```

Reproduce the full five-million-row feature experiment only when a new full-data run is required:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\05_feature_engineering_with_mlflow.py"
```

Run a validation-only technical smoke check of the model-optimisation controls with:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\06_model_optimization_and_operational_evaluation_with_mlflow.py" --sample-rows 50000 --skip-data-hash
```

After installing the pinned LightGBM dependency, add `lightgbm` with `--models`. The runner records validation threshold and cost tables but does not evaluate the held-out test split.

Run the fixed nine-configuration Random Forest tuning smoke test with:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\06_model_optimization_and_operational_evaluation_with_mlflow.py" --mode tuning --sample-rows 50000 --skip-data-hash
```

This tuning run always uses 5:1 training-only undersampling. Smoke scores confirm implementation only and must not be used as thesis findings.

Run the first Stage 07 training-only feature-feasibility smoke check with:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\07_predictive_quality_improvement_with_mlflow.py" --mode diagnostics --sample-rows 50000 --skip-data-hash
```

This run checks whether the raw account, receiver, device, IP, and location keys contain enough repeated behaviour to justify historical feature engineering. It creates the revised random split but does not inspect validation or test features. Record the output in `docs/experiments/07_predictive_quality_improvement_results.md`; smoke values are technical checks only.

Run the controlled Stage 08 sender-location feature smoke comparison with:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\08_sender_location_history_feature_experiment_with_mlflow.py" --mode comparison --sample-rows 50000 --skip-data-hash
```

This fits the same Random Forest with `original_v1` and with the three added history features. It compares validation ranking, equal-workload fraud capture, and fraud-value capture without materialising or evaluating the test partition. Smoke scores are technical checks only.

Run the isolated Stage 09 Feast smoke test with:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\09_sender_location_feature_store.py" --mode smoke
```

This uses a temporary Feast registry and SQLite online store. It verifies
historical/online consistency without changing the canonical feature artifacts.

Run the Stage 12 limited LightGBM tuning smoke check with:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\12_lightgbm_tuning_with_mlflow.py" --mode smoke
```

This reuses the completed Stage 11 decision, retained features, class weighting, and frozen split. It compares only the predeclared LightGBM configurations on validation data; smoke results cannot select a configuration and the test partition remains closed.

Run the Stage 13 voting and threshold smoke check first:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\13_voting_classifier_comparison_with_mlflow.py" --mode smoke
```

After checking its output, use `--mode full` for the full validation comparison. It fits LightGBM alone, an equal-weight LightGBM–CatBoost soft vote, and an equal-weight LightGBM–CatBoost–Random Forest soft vote. Each candidate records complete metrics and threshold trade-offs. Smoke mode cannot select a model; neither mode evaluates the test split or freezes a final operating rule.

For the separate validation-only hard-voting follow-up, use the same runner:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\13_voting_classifier_comparison_with_mlflow.py" --voting hard --mode smoke
```

After checking the smoke output, change `--mode smoke` to `--mode full`. Results go to `financial-fraud-stage-13-hard-voting-followup`. This reports native class decisions and matched soft policies without changing the frozen model, API threshold, or completed test evaluation. See the Stage 13 plan and implementation guide for the tie rule and comparison limits.

The hard-voting full-data follow-up completed on 8 October 2026 (summary run `c7aadb13580746b4a58018aa8e506deb`). It did not resolve the low-precision/high-alert-volume limitation, and no model was promoted. Full metrics, matched soft policies, and confusion-matrix figures are recorded in the Stage 13 results document.

## Tests from the thesis workspace

Run the automated test suite with:

```powershell
Push-Location ".\Code snippets"
try {
    & "..\masters_thesis\Scripts\python.exe" -m pytest tests -q
} finally {
    Pop-Location
}
```

Run the suite from the implementation repository so relative feature-store paths resolve correctly. Historical test results and the latest verification are recorded in [project status](../reports/project_status.md#verification-history).

## MLflow interface

Open the local MLflow interface on Windows with one worker:

```powershell
.\masters_thesis\Scripts\mlflow.exe ui --workers 1 --backend-store-uri "sqlite:///D:/Germany/Documents/Magdeburg/Semester Documents/Sem 5/Thesis/Code snippets/mlflow_tracking.db"
```

## Research model registry

Model registration is complete and described in [16_research_model_registration.md](../experiments/16_research_model_registration.md). Version `1` is pinned by `models:/financial_fraud_lightgbm_research/1`. Its cell-based runner registers the unchanged evaluated artifact without retraining, test scoring, production promotion, or an automatic API switch. Open **Models** in the local MLflow UI to inspect it.

The [future-version procedure](../experiments/16_research_model_registration.md#registering-a-future-model-version) explains how a new candidate would be evaluated, packaged, registered, checked for feature/runtime compatibility, deliberately deployed, and rolled back. It explicitly identifies mechanisms that remain unimplemented; rerunning the current script only verifies the frozen version-1 package.

Read-only verification from the thesis root:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\16_register_research_model.py" --mode verify
```

## Dockerized research API

The Stage 15 FastAPI service is packaged as image `financial-fraud-research-api:research-v1`. The image contains the API code and pinned serving dependencies, but it does not contain raw data, MLflow state, the trained model bundle or prediction history. The existing ignored `serving_artifacts/research_v1` directory is mounted when the container starts so the exact evaluated pipeline and frozen Feast state are reused and prediction logs persist on the host.

Build the image from the thesis workspace:

```powershell
Push-Location ".\Code snippets"
try {
    docker build --check --progress plain --file Dockerfile .
    docker build --progress plain --tag financial-fraud-research-api:research-v1 --file Dockerfile .
} finally {
    Pop-Location
}
```

Start the localhost-only container:

```powershell
$servingBundle = (Resolve-Path ".\Code snippets\serving_artifacts\research_v1").Path

docker run --detach --rm `
    --name financial-fraud-research-api `
    --publish 127.0.0.1:8000:8000 `
    --mount "type=bind,source=$servingBundle,target=/app/serving_artifacts/research_v1" `
    financial-fraud-research-api:research-v1
```

Open `http://127.0.0.1:8000/docs`. Inspect or stop the service with:

```powershell
docker inspect --format "{{.State.Health.Status}}" financial-fraud-research-api
docker logs --tail 30 financial-fraud-research-api
docker stop financial-fraud-research-api
```

The 22 October 2026 container check returned HTTP 200 and persisted invented transaction `docker-demo-20261022-001`. Its uncalibrated score was `0.5310478538768171`, above threshold `0.5226022799524157`, so the research response was `review`. The request was a cold start with zero frozen sender and sender-location history. This proves the local containerized serving path and ledger persistence; it is not fraud-label evidence, a latency benchmark or production approval. Full commands, the response record and limitations are in the [Stage 15 implementation guide](../experiments/15_research_prediction_api_implementation_guide.md) and [Stage 15 results](../experiments/15_research_prediction_api_results.md).

The original container verification and its historical test result are preserved in the [project status](../reports/project_status.md#verification-history).

## Documentation figures

The result documents for stages 07–14 include training-only feature screening, validation comparisons, confusion matrices, threshold trade-offs, and final test review scenarios where saved evidence supports them. Stage 09 is explained through the architecture diagram, and Stage 15 includes the API verification screenshots. Historical reconstructed confusion counts are labelled explicitly; figures do not imply new experiments or statistical significance.

The images are committed under `docs/images/experiment_figures/`. Their source artifact paths and SHA-256 hashes are listed in [figure_sources.json](../images/experiment_figures/figure_sources.json). Saved local MLflow artifacts are required only to regenerate them, not to read the documentation.

To regenerate the figures from the thesis root:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\tools/generate_documentation_figures.py"

# Regenerate the validation-only behavioural-feature comparison (PNG, PDF and source manifest)
.\masters_thesis\Scripts\python.exe ".\Code snippets\tools/generate_feature_engineering_comparison_figure.py"
```

The second command reads the three completed validation result files only. It does not load a dataset, train or score a model, or evaluate any test split. Its outputs are stored under `docs/images/supporting_studies/`.

This script reads recorded JSON and CSV results only. It does not train models, score transactions, modify MLflow evidence, or repeat the final test evaluation. ROC and precision-recall curves are not fabricated from aggregate metrics.


## Tests from either working directory

The command above starts at the thesis workspace. If the terminal is already inside `Code snippets/`, use:

```powershell
..\masters_thesis\Scripts\python.exe -m pytest tests -q
```

The original unittest entry point is also available from inside `Code snippets/`:

```powershell
..\masters_thesis\Scripts\python.exe -m unittest discover -s tests -v
```

## Incremental ingestion

The small demonstration file now lives in `data/examples/`. Copy it into the inbox only when intentionally demonstrating ingestion. Repeated content is handled by the duplicate checks.

```powershell
Copy-Item ".\Code snippets\data\examples\sample_financial_fraud_detection_dataset.csv" `
    ".\Code snippets\data\inbox\sample_batch.csv"

.\masters_thesis\Scripts\python.exe ".\Code snippets\automation\run_data_pipeline.py" --stability-seconds 0

.\masters_thesis\Scripts\python.exe ".\Code snippets\automation\run_data_pipeline.py" --status
```

For normal scans after the file has been stable for at least 60 seconds:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\automation\run_data_pipeline.py"
```

The optional Windows task registration is an explicit setup action:

```powershell
& ".\Code snippets\automation\register_windows_task.ps1"
```

See [automated ingestion](../experiments/automated_data_pipeline.md) for duplicate handling, failed batches and the separation from model training.

## Remaining model-family smoke commands

Stages 10 and 11 are complete. Their isolated smoke entry points remain:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\10_oversampling_experiment_with_mlflow.py" --mode smoke

.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\11_model_family_comparison_with_mlflow.py" --mode smoke
```

## Local prediction API

Verify the exported serving bundle:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\15_research_prediction_api.py" --mode verify
```

Start the service using the exported bundle:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\15_research_prediction_api.py" --mode serve --port 8000
```

Open <http://127.0.0.1:8000/docs>. To demonstrate explicitly pinned registry loading on a separate port:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\15_research_prediction_api.py" `
    --mode serve `
    --model-source registry `
    --registry-model-version 1 `
    --port 8001
```

Open <http://127.0.0.1:8001/docs>. These alternatives share the frozen feature contract; choose the one relevant to the demonstration. Full request examples are in the [API implementation guide](../experiments/15_research_prediction_api_implementation_guide.md).

## Training diagnostics and monitoring

The completed training-only investigations have these full-run entry points:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\17_training_predictive_signal_diagnostics_with_mlflow.py" --mode full

.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\19_training_multivariate_signal_diagnostics_with_mlflow.py" --mode full
```

The Stage 18 synthetic monitoring check uses its own fixture:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\18_batch_monitoring_with_mlflow.py" --mode smoke
```

The full scored training reference is already frozen. Its preparation entry point is recorded here for reproducibility; the runner requires an empty destination and must not overwrite the existing reference:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\18_prepare_monitoring_reference.py" --mode full
```

Once enough later API records exist, monitor the ledger against that reference:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\18_batch_monitoring_with_mlflow.py" `
    --mode monitor-ledger `
    --reference-profile ".\Code snippets\monitoring_runs\research_v1_training_reference\monitoring_reference_profile.json"
```

A handful of demonstration requests is insufficient for a real drift conclusion. See the [monitoring implementation guide](../experiments/18_batch_monitoring_implementation_guide.md) for scoped CSV monitoring and output options.

## Supporting dataset studies

These are reference commands for completed studies. The IBM test partition stays locked.

```powershell
# IBM feasibility
.\masters_thesis\Scripts\python.exe ".\Code snippets\studies\ibm_aml\dataset_feasibility_audit.py" --mode full

# IBM validation baseline
.\masters_thesis\Scripts\python.exe ".\Code snippets\studies\ibm_aml\validation_baseline_with_mlflow.py" --mode full

# IBM account-behaviour comparison
.\masters_thesis\Scripts\python.exe ".\Code snippets\studies\ibm_aml\account_behaviour_comparison_with_mlflow.py" --mode full

# Handbook benchmark
.\masters_thesis\Scripts\python.exe ".\Code snippets\studies\handbook_simulated_fraud\benchmark_with_mlflow.py"

# Handbook validation-only contextual features
.\masters_thesis\Scripts\python.exe ".\Code snippets\studies\handbook_simulated_fraud\feature_engineering_validation_with_mlflow.py"
```

The Handbook contextual-feature follow-up excludes test rows. The benchmark and each dataset have distinct protocols; consult [cross-dataset analysis](../../studies/dataset_comparative_analysis.md) before interpreting comparisons.

## Animated presentation

```powershell
.\masters_thesis\Scripts\python.exe -m http.server 8090 --directory ".\Code snippets\Video_demo"
```

Open <http://127.0.0.1:8090>. The page explains the implementation and displays saved evidence. It does not run the pipelines. Presentation controls and screenshot details are in the [demo README](../../Video_demo/README.md).
