# Evaluation Evidence Matrix

## Purpose

This matrix links the artefact objectives stated in the thesis proposal to the evidence already produced by the prototype. It is a writing and presentation aid: it does not add a new experiment, change a model, or consume any held-out data.

The proposal evaluates a prototype-level MLOps artefact through technical coherence, reproducibility, traceability, deployment preparation, monitoring design and transparent discussion of limitations. It does not require a production deployment or a monitoring dashboard.

## Evidence matrix

| Proposal objective | Evaluation question | Evidence available | Result / interpretation | Suitable thesis evidence |
| --- | --- | --- | --- | --- |
| Machine-learning development and comparison | Can the workflow compare candidate fraud models under class imbalance? | Stages 04 and 07–13; MLflow runs; fixed validation comparisons. | Several model families, imbalance treatments, limited LightGBM configurations and voting approaches were compared. Behavioural history improved validation AP, but later tuning and voting did not add material benefit. | Model-family comparison figure; stages 10–13 result tables; MLflow experiment view. |
| Final predictive evaluation | Does the retained model generalise to the protected final split under frozen rules? | Stage 14 canonical run `37b41018f28646598344fbcfe4ea4db6`; one-time receipt; fixed threshold and workload scenarios. | Test AP = 0.046860 and ROC-AUC = 0.615593. The fixed maximum-F1 threshold detected 88.33% of fraud but flagged 69.97% of transactions; precision was 4.53%. Restricted review workloads greatly reduced recall. | [Final test confusion matrix](../images/experiment_figures/14_test_confusion_matrix.png); [test workload trade-off](../images/experiment_figures/14_test_review_tradeoff.png); Stage 14 results. |
| Appropriate imbalanced-data evaluation | Are metrics reported beyond accuracy and in relation to review workload? | Stage 14 metrics: AP, ROC-AUC, precision, recall, F1, accuracy, balanced accuracy, specificity, confusion matrix, alert share and fraud-value recall. | Accuracy alone is misleading because the test split is highly imbalanced. The precision/recall and workload trade-off documents the practical limitation of the retained model. | Stage 14 metric table, confusion matrix and workload chart. |
| Data quality and leakage-aware preparation | Does the artefact prepare data reproducibly and prevent obvious target/future leakage? | Data-profile, cleaning and feature-handoff documentation; point-in-time behavioural features; tests. | Preparation produces a documented cleaned handoff. Labels, fraud type, future events and learned transforms are kept out of inappropriate stages. | Architecture diagram; Stage 02 and Stage 08 documentation; feature-contract documentation. |
| Predictive-signal investigation | Is weak final performance explained by a lack of model variety or by limited available signal? | Stages 17 and 19 training-only diagnostics; shuffled-label control. | Real-label candidates exceeded the shuffled-label control, showing genuine but weak multivariate signal. Four explicit interactions showed no clear incremental improvement. | Training-only distribution figures; Stage 19 comparison table; limitations discussion. |
| Reproducibility | Can execution be repeated with documented code and safeguards? | Versioned scripts, fixed hashes/splits, MLflow lineage, documentation and automated tests. | The user-reported local full suite completed with 159 passed tests and 20 passed subtests on 15 December 2026. The test set and primary rules remain frozen. | Test command/output; source snapshots; MLflow run metadata; frozen split and receipt records. |
| Continuous integration and model checks | Are code, pipeline and serving changes checked automatically, and are future candidates assessed under explicit rules? | GitHub Actions workflow; synthetic ingestion/model and Docker checks; validation-evidence gate. | Local suite and synthetic container check passed. A user-provided screenshot shows both hosted jobs passed for commit `f9c4f63`; later changes need their own run. A manual image-delivery path is prepared locally; its approval and GHCR publishing are unverified. The model gate is not connected to automatic release or deployment. | [CI and model gates guide](../guides/ci_and_model_gates.md); workflow; local output; hosted Actions run #1. |
| Traceability and versioning | Can a result be linked to data, parameters, artifacts and a model version? | MLflow experiment runs, Stage 14 metadata, model registry. | The evaluated artefact is registered as `financial_fraud_lightgbm_research` Version 1. It is tied to its evaluated run and feature set, with `production_approved = false`. | MLflow registry screenshot; Stage 16 registration document; Stage 14 run ID. |
| Deployment preparation | Can the selected artefact be used through a technically coherent prediction interface? | Stage 15 FastAPI service, Swagger response, Docker image and localhost container verification. | The API validates one transaction request, constructs permitted serving features, returns a score and fixed research threshold, and records local predictions. Docker reproduces the local service using a mounted private bundle. | Swagger prediction screenshot; Docker readiness screenshot; API implementation/results documents. |
| Monitoring and maintenance | Does the artefact define how later quality, drift and delayed labels would be assessed? | Stage 18 full training reference run `1d4302053ef44757a194c6f64bbaea34`; monitoring rules and tests. | A 3.5-million-row aggregate reference profile was frozen from training data. Later-batch monitoring can assess quality and drift, but no real post-deployment batch is available; therefore no real drift or performance-degradation conclusion is claimed. | Stage 18 results; monitoring architecture path; monitoring-reference receipt. |
| Retraining governance | Can new data or drift automatically replace a model? | Automated ingestion, monitoring recommendation logic, registry/API design. | No. Ingestion validates and stores data, but does not retrain, alter frozen features, promote a registry version or switch the API. A new labelled snapshot and explicit review are required. | Architecture diagram; walkthrough; ingestion and monitoring tests. |
| Dataset and feature limitations | Is the weak original result assessed critically rather than hidden? | Original, IBM AML and Handbook comparative study. | The original data achieved 1.31x AP lift on its final test. Within controlled validation comparisons, past-only behavioural features improved AP on all three datasets, although the size of the gain and the absolute usefulness differed. These are supporting comparisons, not a direct dataset ranking. | [`dataset_comparative_analysis.md`](../../studies/dataset_comparative_analysis.md); [behavioural-feature comparison figure](../images/supporting_studies/behavioural_feature_validation_comparison.png). |

## Scope boundary

- The prototype is **research-only**. It does not block payments, declare fraud confirmed, auto-retrain, auto-promote a model or claim production approval.
- The original final test was evaluated once under frozen rules. It must not be used for threshold, feature, model or ensemble selection.
- The IBM AML test partition remains locked. IBM results are validation-only supporting evidence.
- The Handbook study uses a separate synthetic dataset and chronological protocol. Its stronger results do not transfer automatically to the original dataset.
- The monitoring reference is real training-population evidence; actual operational drift/performance evidence requires a sufficiently large later scored and, for performance, labelled batch.
- A dashboard is not a proposal deliverable. The local API, MLflow, Docker evidence, monitoring reference and architecture/walkthrough demonstrate the required prototype-level operational workflow without fabricating dashboard values.

## Recommended figure set for the thesis and final presentation

1. Architecture diagram: data preparation, controlled ML experiments, serving, monitoring and human-gated future change.
2. Data/predictive-signal figure: selected distributions or missingness evidence from Stage 17.
3. Model comparison: behavioural-feature and/or model-family comparison figure.
4. Final precision-recall or ROC evidence, with the final-test confusion matrix.
5. Final threshold and review-workload trade-off figure.
6. [Original-versus-IBM-versus-Handbook behavioural-feature comparison](../images/supporting_studies/behavioural_feature_validation_comparison.png), explicitly labelled as separate within-dataset validation protocols.
7. One compact operational-evidence panel: MLflow registry Version 1, Swagger response and Docker readiness.

Avoid adding a chart merely because it is conventional. In particular, include a correlation heatmap only if it answers a clear data-understanding question and is interpretable for the feature types used.

## Writing order

1. Describe the DSR/MLOps artefact and its intended boundaries.
2. Present data preparation and leakage controls.
3. Present model-development and final-test evidence together with the weak-signal finding.
4. Evaluate reproducibility, traceability, serving and monitoring against the matrix above.
5. Close with public/synthetic-data, operational-data and production-scope limitations.
