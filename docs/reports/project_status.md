# Project status and results

Updated: 15 December 2026.

[Run commands](../guides/run_commands.md) | [Repository guide](../guides/repository_guide.md) | [Evaluation evidence matrix](evaluation_evidence_matrix.md)

## Current position

The main fraud workflow is implemented through final evaluation, local serving, research registration and monitoring-reference preparation. The retained LightGBM is stored in MLflow run `37b41018f28646598344fbcfe4ea4db6` and registered as `financial_fraud_lightgbm_research`, version 1. Its `production_approved` flag is false.

| Area | Completed evidence | Present boundary |
| --- | --- | --- |
| Data preparation and ingestion | Raw/cleaned handoffs, Feast contracts, independent incremental SQLite ingestion and checksums. | Same-schema incoming batches stop at storage; they do not initiate training or update the frozen feature state. |
| Model development | Original-feature benchmark, feature comparisons, imbalance treatment, model families, limited tuning and soft/hard voting. | The retained model and threshold are frozen. |
| Final test | One canonical revised test evaluation with 750,000 rows. | The consumed final split cannot be reused for further selection. |
| API and Docker | FastAPI request validation, score/decision response, persistent prediction ledger, mounted private bundle and container readiness. | Local research serving; the container uses the exported bundle. |
| CI, research image delivery and model review | Hosted CI passed for `cb097cb`; manual delivery run #3 succeeded on attempt 2 after reviewer approval, and the commit-tagged GHCR manifest returned HTTP 200. | The reviewer was the project owner. The published image contains no private model bundle. No automated deployment or real-candidate release gate. |
| Registry | Registered version 1 and explicit pinned-version loading in the host-local API. | Shared-registry container deployment and automatic model switching are outside the implemented workflow. |
| Monitoring | Rules, safeguards and a scored reference from 3.5 million training rows. | No sufficiently large real later batch is available for a drift or delayed-label performance conclusion. |
| Signal analysis | Training-only marginal and multivariate diagnostics. | Genuine but weak available signal; tested interactions added no useful improvement. |
| Supporting studies | IBM AML baseline/account features and Handbook simulated-fraud/contextual features. | Separate datasets and protocols; IBM results are validation-only. |
| Presentation | Local animated walkthrough, clickable explanations and saved API/MLflow/Docker screenshots. | The walkthrough illustrates the implementation; it does not execute pipelines. |

## Retained model result

The validation maximum-F1 threshold is `0.5226022799524157`. Its final test AP was **0.046860**, ROC-AUC **0.615593**, precision **4.5333%**, recall **88.3303%** and F1 **0.086240**. It flagged **69.9707%** of transactions. At a fixed 5% review workload, fraud-count recall fell to **6.4828%**. These results demonstrate weak operational discrimination despite high recall at the primary threshold.

The full metric tables, confusion matrix and workload evidence are in [Stage 14 results](../experiments/14_final_test_evaluation_results.md). Threshold selection and voting are documented in [Stage 13 results](../experiments/13_voting_classifier_comparison_results.md).

## Governance and serving boundary

New same-schema batches can be validated, cleaned and stored independently of model development. Retraining requires a reviewed labelled snapshot, a justified trigger, a new validation comparison and an explicit deployment decision. Local compute cost does not establish that boundary. See [automated ingestion](../experiments/automated_data_pipeline.md#separation-from-the-ml-pipeline).

The API uses isolated frozen training history. The online adapter verifies latest-state counts and rejects historical timestamps; historical replay is a separate, unimplemented path. [Registration and future-version procedures](../experiments/16_research_model_registration.md) explain compatibility checks, deliberate deployment and rollback. A dashboard is not required by the prototype evaluation.

## Completed Work

- Created an initial raw-data EDA notebook using the untouched source CSV.
- Confirmed that the raw dataset contains 5,000,000 rows and 18 columns.
- Confirmed that all timestamps are valid when parsed with an ISO-8601-aware parser.
- Identified `fraud_type` as target-derived leakage and excluded it from model inputs.
- Identified strong class imbalance: 179,553 fraud cases, about 3.59% of the data.
- Found that `time_since_last_transaction` missingness occurs only among non-fraud rows.
- Updated the preprocessing pipeline to create a minimally cleaned gold table.
- Added versioned Parquet feature and label handoffs, explicit feature definitions, schema/lineage metadata, and a local Feast registry.
- Added an independently schedulable inbox trigger that appends stable CSV batches to local raw and clean SQLite tables without starting the ML pipeline.
- Added checksum-based duplicate prevention and a database ingestion log containing success, duplicate, and failure outcomes.
- Preserved missing values for later train-only imputation instead of filling them globally.
- Avoided pre-baseline engineered features such as log amount, temporal fields, and missingness flags.
- Created an advanced post-cleaning EDA notebook with inline charts only.
- Updated the Markdown reports so they match the current notebooks and preprocessing logic.
- Added one leakage-aware MLflow baseline comparison covering Dummy, Logistic SGD, Random Forest, and Histogram Gradient Boosting on the original cleaned feature set.
- Kept Decision Tree and sampled k-NN as optional sensitivity or feasibility checks.
- Added dataset hashing, complete scalar parameter logging, runtime metrics, evaluation figures, model explanations, environment metadata, source snapshots, and model signatures.
- Generated and registered the full five-million-row Feast feature handoff.
- Validated the feature/label handoff with a successful Feast round-trip integration test.
- Completed the full-data Feast-backed baseline comparison and selected Random Forest using validation PR-AUC.
- Froze the canonical original-feature protocol, lineage, run IDs, metrics, and limitations in `docs/experiments/original_feature_benchmark_v1.md`.
- Created the review-ready baseline results document with full-data metrics, interpretation, DSPM alignment, and MLflow image placeholders in `docs/experiments/baseline_model_development_results_v1.md`.
- Completed the full-data controlled feature comparison while keeping the Random Forest fixed.
- Found that `temporal_v2` improved validation Average Precision by 0.87% but performed 0.38% worse than the original benchmark on the test period, so it was not accepted as a canonical replacement for `original_v1`.
- Restored the feature experiment, added deterministic calculation tests, and separated its plan, implementation guide, and completed results into clearly named documents.
- Updated the three-page UML architecture file with component, activity, and local deployment views for the final target prototype.
- Implemented the first Stage 07 diagnostic with a frozen stratified random split, training-only behavioural checks, past-only history calculations, MLflow artifacts, and automated leakage safeguards.
- Completed the full Stage 07 diagnostic and selected sender-location history for one controlled validation experiment.
- Implemented the Stage 08 control-versus-candidate runner with three point-in-time history features, fixed-workload fraud-value evaluation, and test-isolation safeguards.
- Completed the full Stage 08 comparison. `sender_location_history_v1` improved validation Average Precision by 5.69% and improved fraud-count and fraud-value recall at equal alert volumes, so it is retained for later validation experiments.
- Completed the additive `v2` Feast behavioural contract on all five million rows, with sender and sender-location entities, point-in-time state snapshots, a derived new-location flag, local SQLite materialization, and matching offline/online values for 50 checked entity rows.
- Added a training-only multivariate-signal diagnostic with an internal development/audit split, three fixed feature groups, four predeclared interactions, a shuffled-label control, stability slices, MLflow evidence and automated leakage checks.
- Completed the full Stage 19 diagnostic on 3.5 million frozen training rows. Real-label models exceeded the shuffled control, but the four explicit interactions added only 0.000108 AP over the supplied main fields and did not improve on the simpler core feature set.
- Completed the aggregate-only IBM HI-Small feasibility audit on 5,078,345 rows. All technical conditions passed, 5,177 laundering labels were present, and the dataset was retained as a second-dataset candidate rather than a replacement for the current fraud evidence.
- Implemented the fixed IBM AML validation-only LightGBM baseline with primary-period filtering, deterministic stratified splitting, test isolation, fixed workload and stability evidence, currency-safe amount reporting and a non-progressing smoke run.
- Completed the IBM AML full validation run. Average Precision was 0.006142, or 6.90 times the 0.0890% prevalence, but top-1% recall was only 9.00%; the fixed outcome is `discuss_limited_signal`, and the IBM test partition remains untouched.
- Completed the IBM AML account-behaviour comparison on the frozen validation split. Average Precision increased from 0.006142 to 0.008467 (+37.85%) and top-1% recall increased from 9.00% to 12.68%; the candidate is retained for research interpretation, but absolute performance remains limited and the IBM test stays locked.
- Completed the Handbook contextual-feature comparison on its fixed chronological validation period. Past-only customer spending features increased Average Precision from 0.235813 to 0.275028 (+16.63%); the combined label-free context set reached 0.275517 (+16.84%). Calendar context was neutral and terminal activity alone added little. No Handbook test row was used in this follow-up.

## Current Data Artifacts

Raw input:

```text
financial_fraud_detection_dataset.csv
```

Cleaned output:

```text
gold_financial_fraud_detection_table.csv
```

Canonical feature-store handoff:

```text
feature_repo/data/fraud_features_v1.parquet
feature_repo/data/fraud_labels_v1.parquet
feature_repo/metadata/feature_schema_v1.json
feature_repo/metadata/feature_metadata_v1.json
```

The current gold table contains:

- 5,000,000 transactions
- 13 columns
- 179,553 fraudulent transactions
- fraud rate: approximately 3.59%
- no engineered model features
- missing `time_since_last_transaction` values preserved

The gold table keeps only the original usable predictors, `transaction_id` for lineage, `event_timestamp` for time-aware splitting and analysis, and `is_fraud` as the target.

The Feast handoff separates predictors from labels. Feast registers only the ten original predictors; `is_fraud` remains in the label table and is carried into historical retrieval as the supervised-learning target. Imputation, scaling, encoding, class-weight-based imbalance handling, and threshold tuning remain inside the ML pipeline.

## Why There Are Two EDA Stages

The first EDA notebook looks at the raw dataset before any cleaning. Its purpose is to understand the data, spot quality issues, identify leakage risks, and decide what the preparation pipeline should do.

The advanced EDA notebook runs after the minimally cleaned gold table is created. Its purpose is different: it checks whether the cleaned artifact makes sense and studies deeper relationships before modeling. The advanced EDA creates temporary analysis variables inside the notebook, but it does not save those variables as model features.

This keeps the workflow clean: EDA can suggest feature ideas, but the value of those ideas must be tested later through tracked modeling experiments.

## Development findings in stage order

These findings describe decisions at the time of each experiment. The retained model is the Stage 14 LightGBM; earlier Random Forest decisions belong to the original-feature benchmark.

- The dataset is highly imbalanced, so accuracy alone will not be a useful evaluation metric.
- `fraud_type` is not a valid model input because it describes the known fraud outcome.
- Adding `amount_log1p` reduced validation Average Precision by 0.20% relative to the original-feature control.
- Temporal features produced the best validation result, improving Average Precision by 0.87%, but their test Average Precision was 0.38% below the original benchmark.
- The missingness indicator changed validation Average Precision by only 0.05% and remains a dataset-bias sensitivity result.
- In Stage 05, no engineered group provided convincing test evidence for replacing `original_v1`. Later Stage 08 history features were evaluated under the revised protocol.
- Numeric variables have weak direct linear correlation with the target; the baseline comparison therefore includes fixed nonlinear configurations alongside the linear reference.
- LightGBM led the 50,000-row smoke comparison, but that advantage disappeared on the full validation period.
- In the original-feature benchmark, Random Forest was the full-data metric winner at 0.0439598 validation Average Precision. Histogram Gradient Boosting is only 0.27% lower and trained about 15.7 times faster.
- At a 10% validation alert capacity, Random Forest captured about 12.30% of fraud cases. Its maximum-F1 threshold still flagged about 82% of transactions.
- The full-data imbalance comparison selected 5:1 training-only undersampling at 0.0442268 validation Average Precision, a 0.61% improvement over class weighting. The improvement remains below the provisional 5% target.
- The nine-configuration tuning smoke test completed successfully. `rf_combined_flexible` had the highest smoke Average Precision, but no configuration was selected from smoke data.
- The full Stage 07 training-only diagnostic found that sender-location history was the only examined entity to pass the predefined feasibility gate: 20.844% history coverage and a 15.638% relative difference between new and returning fraud rates. This is feature-engineering evidence, not validation performance; the test split remained closed.
- The full controlled Stage 08 comparison increased validation Average Precision from 0.043949 to 0.046448, a 5.69% relative improvement. At a 5% alert volume, the history candidate captured 1,790 fraud cases instead of 1,669 and increased fraud-value recall from 2.90% to 6.80%. The candidate proceeds to later validation experiments; it is not a final or test-approved model.
- The full Stage 12 tuning comparison retained the Stage 11 LightGBM reference at 0.046721 validation Average Precision. Two alternatives produced increases below 0.2% but reduced both fraud-count and fraud-value recall at the fixed 5% workload, so they did not pass the progression rule. The test split remained closed.
- The full Stage 13 voting comparison also retained LightGBM. Equal-weight ensembles increased AP by less than 0.2% but found fewer fraud cases and less fraudulent value at the 5% workload. The maximum-F1 LightGBM threshold, 0.522602, flags about 70% of validation transactions; Stage 14 subsequently froze it as the primary research benchmark.
- Stage 14 applied the frozen score threshold once to the revised test set. Test AP is 0.046860 and F1 is 0.086240. Recall is 88.3303%, but precision is only 4.5333% and 69.9707% of transactions are flagged. At a 5% batch review workload, fraud-count recall is 6.4828%. The weak validation trade-off persists in final testing.

## Training-only predictive-signal investigation

The [dataset source and field audit](../experiments/17_dataset_source_and_field_audit.md) records the confirmed Aryan208 Kaggle origin, also linked by an official DuckDB example. Published negative elapsed-time values were found, but field formulas, generator details and fraud-label generation remain unverified. No values were automatically corrected and no model was changed.

The training-only data investigation is implemented in `stages/17_training_predictive_signal_diagnostics_with_mlflow.py`. See the [Stage 17 plan and commands](../experiments/17_predictive_signal_diagnostics_plan.md) and [results log](../experiments/17_predictive_signal_diagnostics_results.md). It extends earlier EDA with missingness, practical association sizes, bounded interactions and training-subset stability, without fitting models or changing the registry/API.

The smoke run (`e495312ff9444136ba84af9b4de43bfa`) and full training run (`8912b6cc67ca47fb8b5f44d66be6ddd8`) completed on 9 October 2026. The experiment is `financial-fraud-stage-17-training-predictive-signal`. Smoke outputs are technical checks, not thesis evidence. The full run found no fraud labels among 627,581 training rows with missing time-since-last values, weak marginal associations for most original features, and modest behavioural associations. Negative elapsed-time values and unverified dataset/label definitions need clarification. Full values, limitations and four evidence figures are recorded in the results log; the frozen model and API are unchanged.

## Batch monitoring

Stage 18 implements aggregate [batch monitoring rules](../experiments/18_batch_monitoring_plan.md) for data quality, input and prediction drift, delayed-label performance, fraud-value recall and assumption-based cost. The [implementation guide](../experiments/18_batch_monitoring_implementation_guide.md) explains reference preparation, CSV monitoring and read-only API-ledger monitoring. The [results log](../experiments/18_batch_monitoring_results.md) records the synthetic monitoring smoke run `fb6bf3f939f645ad89ea2bc161aacf74`, reproducible training-history smoke runs `4ef6554919034959a1aa69b8ae08a73f` and `e71177954aa04b9585d19a50b3df4f08`, scored-reference smoke run `0a631b9b832143cb89cc7a34a5bac478`, and full scored-reference run `1d4302053ef44757a194c6f64bbaea34`.

The smoke run proves that a known shift produces a human investigation recommendation while automatic retraining remains disabled. It is not real drift or model-performance evidence. The full training-only scored reference is frozen. The consumed test partition remains excluded and cannot be used for this purpose.

## Training-only multivariate-signal investigation

Stage 19 is implemented in `stages/19_training_multivariate_signal_diagnostics_with_mlflow.py` and explained in the [single Stage 19 document](../experiments/19_multivariate_signal_diagnostics.md). It uses only frozen training rows, makes a reproducible internal development/audit split, and compares prevalence, the strongest Stage 17 marginal pattern, fixed multivariate feature groups, explicit interactions and a shuffled-label control. Aggregate stability checks use four time slices and two ID-hash halves. The full run `8b3b5e25606c45d987cd6ef4dce8a657` found real but weak multivariate signal and no clear incremental interaction signal. It did not change the registered model, frozen threshold, API or completed test evidence.

## IBM AML second-dataset feasibility

The supporting study is described in the [IBM AML dataset feasibility audit](../../studies/ibm_aml/dataset_feasibility.md). The read-only, chunked audit verified the local IBM HI-Small file and inspected all 5,078,345 rows without exporting account identifiers or training a model. The corrected full run `5bdc8b842b5e4ac5a88925e5935ef6ea` found 5,177 laundering labels, clean structure and timestamps, and high past-only sender and receiver history coverage. All fixed technical conditions passed.

The outcome is `second_dataset_candidate`, not dataset replacement. The target is synthetic money laundering rather than general transaction fraud, the raw rows require chronological sorting, and the unusually enriched late tail is excluded using the boundary fixed before modelling. The [validation-baseline protocol and results](../../studies/ibm_aml/validation_baseline.md) record the primary-period population, stratified split, one untuned LightGBM, validation metrics and stopping rule. The successful full run `94ccbdf8542f41f88b8b9fbb6d694db2` achieved 6.90 times prevalence Average Precision and stable subgroup lifts, but top-1% recall was only 9.00%. Its outcome is `discuss_limited_signal`; the held-out IBM test remains locked. The existing model, registry, API, Feast contract and completed fraud-test evidence are unchanged.

The [IBM AML account-behaviour comparison](../../studies/ibm_aml/account_behaviour_comparison.md) kept the IBM split, LightGBM settings and class weighting fixed while adding strictly past-only sender, receiver and sender-receiver counts. Raw account identifiers were removed before fitting and were never logged. Full run `6a20d772dc9d472bbaa3512290272dfc` increased Average Precision from 0.006142 to 0.008467 and top-1% recall from 9.00% to 12.68%, so the candidate passed the fixed rule. This supporting study is the IBM counterpart to the completed original-dataset sender-history experiment; only within-dataset changes are interpreted.

## Container demonstration evidence

The 22 October 2026 container check returned HTTP 200 and persisted invented transaction `docker-demo-20261022-001`. Its uncalibrated score was `0.5310478538768171`, above threshold `0.5226022799524157`, so the research response was `review`. The request was a cold start with zero frozen sender and sender-location history. This proves the local containerized serving path and ledger persistence; it is not fraud-label evidence, a latency benchmark or production approval. Full commands, the response record and limitations are in the [Stage 15 implementation guide](../experiments/15_research_prediction_api_implementation_guide.md) and [Stage 15 results](../experiments/15_research_prediction_api_results.md).

## Remaining thesis work

1. Write the methods, implementation and evaluation chapters using the [evidence matrix](evaluation_evidence_matrix.md), with clear separation between the original final test and supporting validation studies.
2. Review the final figures, captions, source run IDs and limitations. Consolidate the cross-dataset comparison for the thesis and presentation.
3. Review the architecture diagram and rehearse the local demonstration with the API, MLflow registry and Docker evidence.
4. Use the completed dataset/feature comparisons when discussing scope and final modelling choices. Avoid further tuning against the consumed original test partition.
5. If enough future scored data and delayed labels become available, apply the existing monitoring workflow. Until then, report its implementation/reference evidence and data limitation.

The scored monitoring reference, serving/registration checks and current regression suite are complete. Shared-registry container serving, historical replay and automated training/promotion are possible extensions, not prerequisites for the current evaluation.

## Verification history

| Verification | Recorded result | Interpretation |
| --- | --- | --- |
| 22 October 2026 Docker/API regression suite | 141 tests; 32.767 seconds; OK. | Historical result after the original container work. |
| Shared point-in-time history refactor | 149 tests; 23.539 seconds; passed. | Historical result recorded before later contextual-feature additions. |
| 27 November 2026, before this reorganisation | 155 passed, 20 subtests passed, 2 warnings; 36.45 seconds. | User-reported full pytest run from the implementation repository. |
| 27 November 2026, after this reorganisation | 155 passed, 20 subtests passed, 2 warnings; 41.93 seconds. | Full pytest suite rerun from `Code snippets/`; all checks passed. |
| 15 December 2026, user-reported local suite | 159 passed, 20 subtests passed, 2 warnings; 35.69 seconds. | Full local regression suite passed after one earlier memory-allocation failure. |
| 15 December 2026, user-reported Docker check | Image build succeeded; synthetic readiness and prediction returned HTTP 200. | Tests the container path with disposable artifacts, not the evaluated model bundle. |
| Hosted GitHub Actions run #1, commit `f9c4f63` | `tests` and `container` passed; total 2 minutes 12 seconds; two action-runtime deprecation warnings. | Observed in user-provided screenshot; later workflow revisions require a new run. |
| Hosted GitHub Actions run #2, commit `cb097cb` | `tests` and `container` passed; 1 minute 44 seconds. | User-provided screenshot; delivery jobs correctly skipped on a push. |
| [Manual delivery run #3](https://github.com/IshmitaBasu/MLOps-Pipeline-for-Fraud-Detection-in-Financial-Data/actions/runs/49466321023), commit `cb097cb` | Attempt 2: all four jobs passed; published tag resolved in GHCR with OCI index digest `sha256:279e263a6a7da8cecbb378f2a8827ffccddecea33058cd47f3ae64b697ba81d4`. | User reported review approval and confirmed the tag. Attempt 1 publish was denied; exact cause remains unknown. Synthetic image verification is not real-model deployment. |

The two warnings in the latest reported suite concerned MLflow PythonModel type hints and Starlette/TestClient's future HTTP client dependency. They were non-failing. The earlier memory-allocation failure and current CI boundaries are recorded in the [CI and model gates guide](../guides/ci_and_model_gates.md). Commands for both workspace and repository working directories are in the [command guide](../guides/run_commands.md#tests-from-either-working-directory).
