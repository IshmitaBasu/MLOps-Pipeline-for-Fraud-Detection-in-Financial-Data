# Batch monitoring implementation guide

## Files

| File | Role |
| --- | --- |
| `fraud_detection/monitoring/batch.py` | Profile construction, validation, PSI, delayed-label metrics, fraud-value measures and recommendation rules |
| `stages/18_batch_monitoring_with_mlflow.py` | Cell-runnable command-line workflow and MLflow logging |
| `fraud_detection/common/training_data.py` | Shared frozen-split reconstruction that retains training features only |
| `fraud_detection/monitoring/reference.py` | Strictly earlier history preparation, frozen-model contract validation and aggregate scoring checks |
| `stages/18_prepare_monitoring_reference.py` | Cell-runnable workflow that creates the aggregate scored training reference without fitting a model |
| `tests/test_batch_monitoring.py` | Synthetic arithmetic, drift, label, decision and read-only-ledger checks |

## Smoke check

From the thesis root:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\18_batch_monitoring_with_mlflow.py" --mode smoke
```

The smoke workflow creates an invented reference and an intentionally shifted invented batch. It should issue an investigation recommendation while proving that automatic retraining remains off. Its metrics are not thesis model-performance evidence.

The separate reference-preparation smoke check reconstructs a training-only sample and adds the three history features:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\18_prepare_monitoring_reference.py" --mode smoke
```

This command reconstructs a training-only sample, builds strictly earlier history, loads the byte-checked Stage 14 evaluated LightGBM and creates an aggregate score and feature profile. It does not fit a model, retain validation/test rows or export transaction rows. The temporary smoke output is discarded after it is logged to MLflow.

## Freezing the scored training reference

After the smoke check succeeds, run the full command once from the thesis root:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\18_prepare_monitoring_reference.py" --mode full
```

It verifies the source checksum and frozen split, reconstructs only the 3.5 million training rows, creates label-independent strictly earlier history, byte-checks the exact model exported by Stage 14, and scores those rows. It writes only three aggregate JSON files to the Git-ignored `Code snippets/monitoring_runs/research_v1_training_reference/` directory: the monitoring profile, its receipt and lineage. MLflow receives copies of the aggregate evidence and source snapshot. It neither retrains nor changes the registered model, API bundle, threshold or test evidence.

The profile is a research monitoring baseline, not an independent performance estimate: the model saw these rows during fitting. If a future model, feature contract, threshold or dataset is adopted, build a separate reference rather than overwriting this one.

## Creating an explicit reference

The input CSV must already contain the 13 frozen model features and a `score` column produced by the frozen model. It may also contain `transaction_id`, `is_fraud` and `amount`. Use a new empty output directory:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\18_batch_monitoring_with_mlflow.py" `
  --mode create-reference `
  --input-csv ".\path\to\scored_reference.csv" `
  --input-scope training_reference `
  --output ".\monitoring_runs\reference_v1"
```

`operational_reference` is also accepted for a suitable pre-deployment reference. Validation and test scopes are deliberately not available. The runner refuses to replace files in a non-empty output directory.

The project does not export a scored-reference CSV. The integrated Stage 18 workflow builds the profile directly in memory and writes aggregate JSON only. Do not use the completed final-test predictions or manually assembled values to create a reference.

## Monitoring a scored CSV

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\18_batch_monitoring_with_mlflow.py" `
  --mode monitor-csv `
  --reference-profile ".\monitoring_runs\reference_v1\monitoring_reference_profile.json" `
  --input-csv ".\path\to\new_scored_batch.csv" `
  --input-scope operational_batch `
  --output ".\monitoring_runs\batch_001"
```

## Monitoring the private API ledger

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\18_batch_monitoring_with_mlflow.py" `
  --mode monitor-ledger `
  --reference-profile ".\monitoring_runs\reference_v1\monitoring_reference_profile.json" `
  --ledger-path ".\Code snippets\serving_artifacts\research_v1\predictions.sqlite" `
  --output ".\monitoring_runs\api_batch_001"
```

The ledger is opened read-only. It normally has no fraud labels, so the report will say `unavailable_no_labels` for performance. Full request rows can contain sensitive identifiers and amounts; generated monitoring directories remain local and should not be committed without checking their contents.

## Outputs

Each comparison logs `monitoring_report.json`, `feature_drift.csv`, the exact reference-profile snapshot and library versions to `financial-fraud-stage-18-batch-monitoring` in MLflow. The report separates quality, drift, label availability, performance, cost assumptions and the recommendation.

This endpoint does not let anyone run training scripts. It reads a scored batch or the private prediction ledger and produces aggregate monitoring evidence.
