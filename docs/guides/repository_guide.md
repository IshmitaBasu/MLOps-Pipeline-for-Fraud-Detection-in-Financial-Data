# Repository guide

[Project overview](../../README.md) | [Run commands](run_commands.md) | [Current results](../reports/project_status.md)

The implementation lives in `Thesis/Code snippets/`. The parent thesis workspace contains the Python environment, proposal, literature and planning material. Those workspace folders are separate from this implementation repository.

## Where to start

1. Read the short root README for the current model and system status.
2. Read this guide for the responsibilities and connections.
3. Use `run_commands.md` when operating the project.
4. Use the [documentation index](../index.md) to find a particular experiment's question, implementation or result.

## Source layout

```text
Code snippets/
|-- README.md                  Project overview and starting links
|-- stages/                    Main numbered workflow runners
|-- studies/                   IBM AML and Handbook supporting studies
|-- notebooks/                 Raw and post-cleaning EDA
|-- fraud_detection/           Reusable implementation
|-- automation/                Inbox ingestion and Windows task setup
|-- tests/                     Behaviour, leakage and contract checks
|-- tools/                     Documentation-figure generation
|-- Video_demo/                Standalone animated presentation
|-- docs/
|   |-- index.md               Evidence catalogue
|   |-- guides/                Repository explanation and commands
|   |-- reports/               Current status, evaluation and generated reports
|   |-- experiments/           Stage plans, implementation guides and results
|   |-- images/                Figures and recorded sources
|   `-- architecture/          Draw.io source
|-- data/
|   |-- examples/              Small tracked ingestion example
|   `-- inbox/                 Incoming same-schema CSVs
|-- feature_repo/              Versioned feature data and metadata
|-- Dockerfile                 API image recipe
|-- requirements.txt           Full research environment
|-- requirements-serving.txt   API image environment
|-- pyproject.toml             Black and Ruff formatting configuration
|-- feature_store.yaml         Feast configuration
`-- fraud_feature_definitions.py Feast discovery definitions
```

## What each type of Python file does

| Location | Responsibility | Start with |
| --- | --- | --- |
| `stages/` | Runnable main-workflow scripts. They define experiment settings, command-line options and MLflow evidence. Some early scripts also own implementation routines. | [Stage 02](../../stages/02_data_pipeline_preprocessing.py), then the stage relevant to the question. |
| `fraud_detection/common/` | Shared I/O, training-data loading, modelling/evaluation helpers and tracking conventions. | [training_data.py](../../fraud_detection/common/training_data.py), [modeling.py](../../fraud_detection/common/modeling.py). |
| `fraud_detection/features/` | Feast retrieval/contracts and point-in-time account/location history. | [point_in_time_history.py](../../fraud_detection/features/point_in_time_history.py), [sender_location_history.py](../../fraud_detection/features/sender_location_history.py). |
| `fraud_detection/modeling/` | Model-family, imbalance, tuning and voting logic. | The module named for the experiment, such as [voting.py](../../fraud_detection/modeling/voting.py). |
| `fraud_detection/evaluation/` | Validation rules and the guarded final-test protocol. | [validation.py](../../fraud_detection/evaluation/validation.py), [final_test.py](../../fraud_detection/evaluation/final_test.py). |
| `fraud_detection/diagnostics/` | Training-only predictive-quality, predictive-signal and multivariate analysis. | [predictive_signal.py](../../fraud_detection/diagnostics/predictive_signal.py). |
| `fraud_detection/serving/` | API schema/routes, serving contract, prediction service and registry loading. | [api.py](../../fraud_detection/serving/api.py), [service.py](../../fraud_detection/serving/service.py). |
| `fraud_detection/monitoring/` | Scored reference construction, aggregate checks and investigation recommendations. | [reference.py](../../fraud_detection/monitoring/reference.py), [batch.py](../../fraud_detection/monitoring/batch.py). |
| `fraud_detection/datasets/` | Dataset-specific IBM AML and Handbook preparation/behaviour logic. | The module corresponding to the supporting study. |
| `fraud_detection/paths.py` | Shared repository, documentation and stage-directory paths. | [paths.py](../../fraud_detection/paths.py). |
| `automation/` | Independent CSV-inbox processing and explicit Windows task registration. | [run_data_pipeline.py](../../automation/run_data_pipeline.py). |
| `studies/` | Separate dataset runners and their evidence. | [cross-dataset analysis](../../studies/dataset_comparative_analysis.md). |
| `tools/` | Maintenance utilities, including figures rendered from saved results. | [generate_documentation_figures.py](../../tools/generate_documentation_figures.py). |

The modules have descriptive names rather than multiple unrelated `utils.py` files. Stage scripts connect these components; the reusable package contains the behaviour that more than one workflow needs. This arrangement keeps the scientific stage numbering while grouping implementation responsibilities.

## Where the data and ML workflows join

| Workflow | Input | Main action | Output and next consumer |
| --- | --- | --- | --- |
| Historical data preparation | Original CSV | Stage 02 profiles and safely cleans records. | Gold CSV, separate feature/label Parquets, metadata and Feast definitions. |
| Incremental data ingestion | Stable same-schema file in `data/inbox/` | Independent automation validates, checks duplicates and appends records. | Raw/clean SQLite tables and ingestion log. It stops here. |
| Controlled ML experiment | Deliberately chosen frozen feature/label handoff | Train/validation/test partitioning, train-fitted transformations, candidate fitting and validation. | MLflow evidence; the retained model proceeds through the guarded final evaluation and registration. |
| Serving | One request plus the selected exported or pinned registered model | FastAPI validation, frozen-history features, scoring and the frozen threshold. | Research score/decision and prediction ledger. |
| Monitoring | Frozen training-reference profile and later scored batches | Aggregate quality, drift and eligible delayed-label checks. | Evidence and a human investigation recommendation. |

The historical handoff is the implemented connection between data preparation and model development. Incoming database batches become future modelling inputs only through a separate reviewed snapshot decision. Registry registration records a version; the serving configuration explicitly chooses the compatible version to load.

## Main stages and supporting studies

| Files | Role |
| --- | --- |
| Notebooks 01 and 03; Stage 02 | Raw EDA, cleaning and post-cleaning EDA. |
| Stages 04-06 | Original-feature benchmark, feature experiments and initial model optimisation. |
| Stages 07-09 | Behavioural feasibility, history-feature comparison and Feast contract. |
| Stages 10-13 | Imbalance treatments, model families, limited tuning and voting. |
| Stage 14 | Completed canonical final evaluation and retained fitted pipeline. |
| Stages 15-16 | Research serving and registration. |
| Stages 17 and 19 | Training-only data/signal investigations. |
| Stage 18 runners | Scored training reference and later batch monitoring. |
| `studies/ibm_aml/` | Alternative AML feasibility, validation baseline and account behaviour. |
| `studies/handbook_simulated_fraud/` | Simulated-fraud benchmark and validation-only contextual features. |

IBM and Handbook are supporting studies, not new numbers in the main workflow. Read the plan, implementation guide and results for a stage; some later stages combine those sections in one document.

## Local data and state

These paths remain where the implementation expects them. They can look large in Explorer even though most are ignored by Git.

| Location | Contents |
| --- | --- |
| Root raw/gold CSVs | Historical source and cleaned full-data handoff. |
| Root generated EDA/data-quality reports | Local reports used by existing producers and provenance checks. |
| `mlflow_tracking.db` and `mlartifacts/` | Local experiment/registry metadata and saved model/result artifacts. |
| `feature_repo/data/` | Versioned Parquets and local Feast state. |
| `data/fraud_pipeline.db` | Raw/clean incremental rows and ingestion log. |
| `data_candidates/` | Local supporting-study datasets. |
| `serving_artifacts/research_v1/` | Private exported model/history bundle and prediction ledger. |
| `monitoring_runs/` | Aggregate reference and monitoring outputs. |
| `final_test_evaluation/` | Receipt protecting the completed canonical evaluation. |
| `__pycache__/`, `.pytest_cache/` | Generated caches that may reappear during Python/test execution; excluded from Git. |

## Keeping the layout consistent

Put new main-workflow entry points in `stages/`, reusable behaviour in the relevant `fraud_detection/` package, and a separate dataset investigation in `studies/`. Keep plans/results in the existing evidence structure and commands in the command guide. Use the existing paths for local state so source navigation changes do not invalidate stored lineage or deployment mounts.
