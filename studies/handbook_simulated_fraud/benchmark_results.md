# Fraud Detection Handbook simulated-data benchmark

## Scope

This supporting experiment uses the public standard simulator: 5,000 customers, 10,000 terminals and 183 days. The three label-generation scenarios are amount above 220, temporarily compromised terminals, and temporarily compromised customers with inflated amounts. It is an intentionally interpretable synthetic benchmark, not real-world ground truth.

The simulator source is [Fraud Detection Handbook: Simulated Dataset](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html).

The model inputs are transaction amount, hour, day of week, 128-bucket deterministic representations of customer and terminal IDs, and strictly earlier label-free customer/terminal transaction counts. `TX_FRAUD_SCENARIO` is excluded because it is target-derived. The 70/15/15 chronological split is fixed before fitting; each model picks its threshold on validation and applies it unchanged to test.

All fitting used one worker because this controlled Windows environment prohibits model worker-pool creation; model hyperparameters otherwise match the declared study configurations.

## Dataset and split

- Rows: 1,754,155; fraud rows: 14,681 (0.8369%).
- Cache SHA-256: `cc6c3615ac6971ff53717a5ac120c6112b897024c5dad2f3c4faa9fd16df3007`.
- Train / validation / test: 1,227,908 / 263,123 / 263,124 chronological rows.

## Results

| Model | Validation AP | Validation AP lift | Validation top-1% recall | Test AP | Test AP lift | Test top-1% recall | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_sgd | 0.164861 | 18.42x | 18.90% | 0.153647 | 17.35x | 17.47% | 12.5 |
| random_forest_depth_12 | 0.160794 | 17.97x | 24.76% | 0.151341 | 17.09x | 24.12% | 145.4 |
| hist_gradient_boosting | 0.235813 | 26.35x | 22.46% | 0.224158 | 25.31x | 21.46% | 37.4 |
| lightgbm | 0.134307 | 15.01x | 23.82% | 0.125763 | 14.20x | 23.43% | 44.8 |
| xgboost | 0.129976 | 14.52x | 23.69% | 0.126151 | 14.25x | 23.30% | 66.0 |
| catboost | 0.128001 | 14.30x | 25.05% | 0.126933 | 14.33x | 24.12% | 143.1 |

## Interpretation boundary

Raw Average Precision must not be compared directly with the original fraud or IBM AML studies: their targets, prevalence, fields, split protocols and test-access status differ. Use the within-dataset lift over prevalence and the robustness of rankings across datasets instead. In particular, strong performance here confirms that a model family can learn the simulator's transparent patterns; it does not validate deployment performance on real fraud.
