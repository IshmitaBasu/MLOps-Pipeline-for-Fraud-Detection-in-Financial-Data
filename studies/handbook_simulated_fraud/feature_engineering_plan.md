# Handbook contextual feature experiment

## Purpose

This is a small, controlled follow-up to the completed Handbook benchmark. It asks whether adding useful transaction context improves validation performance beyond the existing baseline features. It does not search for another model family or tune hyperparameters.

The ideas come from the Fraud Detection Handbook's baseline feature transformation: calendar context, customer spending behaviour, and terminal activity. The source is [Baseline feature transformation](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/BaselineFeatureTransformation.html).

## Fixed conditions

- Dataset: the existing standard Handbook simulated dataset.
- Model: the fixed Histogram Gradient Boosting configuration selected in the completed benchmark.
- Split: the original chronological 70% training and 15% validation periods.
- Test period: excluded from feature construction, fitting, scoring, and selection.
- Evaluation: validation Average Precision is the primary measure; ROC-AUC and threshold-based classification metrics are supporting evidence.
- Feature history: every aggregate uses only transactions strictly earlier than the transaction timestamp. Transactions at the same timestamp are excluded together.

## Candidates

| Candidate | Added inputs | Why it may help |
| --- | --- | --- |
| `baseline` | None | Reference using the existing benchmark inputs. |
| `calendar_context` | Weekend and night flags | Fraud behaviour can differ by time period. |
| `customer_spending_context` | Customer transaction counts and mean amounts over 1, 7, and 30 days | Compares the current transaction with recent customer activity and normal spending level. |
| `terminal_activity_context` | Terminal transaction counts over 1, 7, and 30 days | Adds recent merchant/terminal activity without using fraud labels. |
| `combined_label_free_context` | All three groups above | Tests whether the label-free groups complement one another. |

Terminal fraud-risk features from the Handbook are deliberately not included. They depend on previous fraud labels. A realistic implementation would need a defined fraud-label delay, point-in-time retrieval, and a matching serving policy; those conditions are not part of this short follow-up.

## Decision rule

The baseline and all four predefined candidates are run once on the same validation period. A candidate is considered worth discussing only when it improves validation Average Precision and does not make the reported precision-recall trade-off clearly worse. No candidate is selected using the historical Handbook test period, and no new Handbook test score is created in this experiment.

## Command

From the thesis directory:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\studies\handbook_simulated_fraud\feature_engineering_validation_with_mlflow.py"
```

To rerun one named candidate only:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\studies\handbook_simulated_fraud\feature_engineering_validation_with_mlflow.py" --candidates customer_spending_context
```

The output is tracked in MLflow experiment `financial-fraud-handbook-contextual-feature-comparison` and written to `feature_engineering_validation_results.md` after a run.
