# IBM AML account-behaviour comparison

## Current status

The validation-only comparison runner, reusable point-in-time counting utility and automated safeguards are implemented. The smoke and full workflows completed successfully on 27 October 2026. The account-behaviour candidate passed the predeclared validation rule. The IBM test partition remains untouched, and no model or API has changed.

## Question

Does adding strictly past-only account behaviour improve the fixed IBM AML transaction-level baseline?

This is the IBM counterpart to the completed sender-history experiment on the original fraud dataset. The datasets require different processing and feature names, but the abstract comparison is the same: keep the split, model and imbalance treatment fixed, then change only the behavioural feature group.

Raw Average Precision values must not be used to rank the two datasets because their targets and prevalence differ. The meaningful evidence is the within-dataset change from each dataset's own control model.

## Fixed comparison

| Item | Control | Candidate |
| --- | --- | --- |
| Population | IBM HI-Small fixed primary period | Same |
| Split | Frozen stratified random 70/15/15 split, seed 42 | Same |
| Model | Fixed class-weighted LightGBM | Same |
| Transaction fields | Fixed IBM validation baseline fields | Same |
| Added history | None | Four account-behaviour features |
| Selection data | Validation only | Validation only |
| Test access | None | None |

The full run must reproduce split receipt `d968641c3003779c01ba197b9635a09aae7e99e7e101dea9c4cc58aadeafd5cf`, which was recorded by the completed IBM baseline run `94ccbdf8542f41f88b8b9fbb6d694db2`.

## Added features

The candidate adds:

- sender prior transaction count;
- receiver prior transaction count;
- sender-receiver pair prior transaction count;
- an indicator that the sender has appeared before but the receiver is new for that sender.

An account identity is qualified by its bank. For example, account `A` at bank `B1` is not treated as the same account as account `A` at bank `B9`.

Only strictly earlier training events update the counts. Transactions with the same timestamp do not count one another. Validation rows can read the state created by earlier training events but cannot update it. Labels are never used to construct the features, and the history interface has no test-frame argument.

The raw account identifiers are removed before either model is fitted. They are not logged to MLflow, stored in result artifacts or passed to LightGBM.

## Decision rule

A smoke run checks only that the workflow operates and cannot select the feature group.

For the full comparison, the account candidate is retained only if:

1. validation Average Precision is higher than the transaction-only control;
2. recall within the fixed top 1% review workload is also higher; and
3. all six predeclared IBM stability groups pass the existing stability floor.

Otherwise the result is recorded as `no_clear_account_behaviour_gain`. This decision does not unlock the IBM test partition, registration or deployment.

## Cross-dataset evidence structure

| Dataset | Within-dataset control | Behavioural candidate | Current evidence |
| --- | --- | --- | --- |
| Original fraud dataset | Fixed Random Forest with original fields | Sender and sender-location history | AP increased from `0.043949` to `0.046448` (`+5.69%`); retained on validation |
| IBM AML | Fixed LightGBM transaction baseline | Sender, receiver and sender-receiver history | AP increased from `0.006142` to `0.008467` (`+37.85%`); retained on validation |

The original result is historical evidence and was not rerun. Both experiments indicate that behavioural history helps within their own datasets. The larger relative IBM increase must not be treated as a direct model or dataset ranking because the targets, prevalence, base predictors, models and precise behavioural definitions differ.

## Implementation files

- `studies/ibm_aml/account_behaviour_comparison_with_mlflow.py`: cell-runnable smoke/full orchestration and MLflow logging;
- `fraud_detection/datasets/ibm_aml_account_behaviour.py`: IBM feature definitions, privacy boundary, coverage and decision logic;
- `fraud_detection/features/point_in_time_history.py`: shared strictly-earlier training-event counter;
- `tests/test_ibm_aml_account_behaviour.py`: leakage, equal-time, bank-qualified identity, privacy and decision safeguards.

## Commands

From the thesis directory, run the smoke workflow first:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\studies\ibm_aml\account_behaviour_comparison_with_mlflow.py" --mode smoke
```

Expected result: two smoke validation scores, one MLflow study-run identifier and the statement that no feature set was selected. Smoke values are not thesis evidence.

After checking the smoke run, the full validation comparison is:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\studies\ibm_aml\account_behaviour_comparison_with_mlflow.py" --mode full
```

The full run may take considerable time and memory because it reconstructs all 5,077,228 primary-period rows and fits two LightGBM models. Do not run both commands simultaneously.

MLflow stores the aggregate evidence under:

```text
financial-fraud-study-ibm-aml-account-behaviour
```

## Smoke result

The smoke workflow used 350,000 training rows and 75,000 validation rows while representing the 75,000-row test partition only through the frozen split manifest. It completed in MLflow run `6819270362e14a98b716d61c12b26316`.

| Smoke metric | Transaction-only control | Account-behaviour candidate |
| --- | ---: | ---: |
| Average Precision | 0.010888 | 0.028662 |
| ROC-AUC | 0.800315 | 0.891873 |
| Top-1% recall | 44.83% | 48.28% |

The candidate's Average Precision was `0.017774` higher, a `163.24%` relative increase within the smoke sample, and top-1% recall was 3.45 percentage points higher. Validation sender-history, receiver-history and sender-receiver-pair coverage were 33.23%, 33.04% and 20.32%, respectively.

These values show that the code and feature calculation work and justify running the already fixed full comparison. They are not thesis performance evidence and cannot retain the feature group. The smoke stability decision was ineligible because its small number of laundering rows cannot support every fixed subgroup check.

## Full validation result

The fixed full comparison completed in MLflow run `6a20d772dc9d472bbaa3512290272dfc`. It reproduced the earlier transaction-only baseline and used the same 3,554,059 training rows and 761,584 validation rows. The 761,585-row test partition was not materialised or evaluated.

| Validation metric | Transaction-only control | Account-behaviour candidate | Change |
| --- | ---: | ---: | ---: |
| Average Precision | 0.006142 | 0.008467 | +0.002325 (+37.85%) |
| AP lift over 0.089025% prevalence | 6.90x | 9.51x | +2.61x |
| ROC-AUC | 0.853245 | 0.840525 | -0.012720 |
| Precision at maximum F1 | 0.7335% | 0.9959% | +0.2624 percentage points |
| Recall at maximum F1 | 71.24% | 81.86% | +10.62 percentage points |
| F1 | 0.014521 | 0.019679 | +0.005157 |
| Top-1% precision | 0.8011% | 1.1293% | +0.3283 percentage points |
| Top-1% recall | 9.00% | 12.68% | +3.69 percentage points |
| Laundering cases captured in top 1% | 61 of 678 | 86 of 678 | +25 cases |

All six candidate stability groups passed the existing floor. Validation history coverage was 87.67% for senders, 89.19% for receivers and 75.78% for sender-receiver pairs; 11.89% of validation transactions involved a new receiver for a returning sender.

The decision is `retain_account_behaviour_candidate` because Average Precision and top-1% recall both improved and the subgroup evidence did not fail. The improvement is meaningful within this controlled validation comparison, but it does not make the model operationally strong. At the top-1% workload, 592 of 678 laundering cases are still missed and only about 1.13% of reviewed transactions are laundering cases. ROC-AUC also decreased, indicating that the history features improved the most relevant rare-event ranking and fixed workload while slightly weakening ranking across all possible thresholds.

At the maximum-F1 rule, the candidate found 555 laundering rows but produced 55,173 false positives. The threshold value of `1.0` comes from the class-weighted, uncalibrated score scale and should not be interpreted as a calibrated laundering probability.

The result retains the feature group for research interpretation only. It does not authorise IBM test evaluation, model registration, replacement of the original model, Feast migration or API deployment.

## Automated verification

Twenty-six focused tests passed before execution. These included the new IBM leakage and privacy safeguards, the existing IBM baseline safeguards, and the original-dataset sender-location tests after moving their common counting logic into the shared point-in-time utility. After restoring a compatibility wrapper required by later original-dataset modules, the complete repository suite passed: 149 tests in 23.539 seconds with `OK`.

## Evidence boundary

The workflow logs aggregate metrics, feature coverage, workload tables, stability tables and validation figures. It does not log raw account identifiers or row-level predictions. It does not evaluate the IBM test split, register a model, replace the original fraud model, change Feast or update the API.

## Immediate next action

Share the within-dataset comparison with the completed IBM baseline evidence. Keep the IBM test locked unless a separate, explicit decision is made after reviewing the remaining absolute limitations.
