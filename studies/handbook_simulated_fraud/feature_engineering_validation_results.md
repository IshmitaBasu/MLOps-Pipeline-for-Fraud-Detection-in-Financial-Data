# Handbook contextual feature experiment: validation results

## Status

This document is written by the validation-only runner. The chronological Handbook test partition is excluded from feature construction, model fitting, scoring, and selection.

## Frozen comparison

The fixed Histogram Gradient Boosting configuration from the completed Handbook benchmark is used for every candidate. Each candidate uses the same chronological 70% training / 15% validation periods. Only the declared feature columns differ.

| Candidate | Validation AP | ROC-AUC | Precision | Recall | F1 | Alert rate | MLflow run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline` | 0.235813 | 0.685270 | 100.0000% | 21.1040% | 0.348527 | 0.1889% | `5ac3902ed9c9487284c97fe7f05e03c6` |
| `calendar_context` | 0.235796 | 0.687129 | 100.0000% | 21.1040% | 0.348527 | 0.1889% | `e7b2996d6fb244a5b25dc41b4cf7b37d` |
| `customer_spending_context` | 0.275028 | 0.715320 | 92.1536% | 23.4395% | 0.373731 | 0.2277% | `1f8cf97f2060452c820616a92d778838` |
| `terminal_activity_context` | 0.237800 | 0.696017 | 98.4221% | 21.1890% | 0.348707 | 0.1927% | `1ddaf50400124b3daa5d73f14e5dbcbf` |
| `combined_label_free_context` | 0.275517 | 0.718990 | 93.4564% | 23.6518% | 0.377499 | 0.2265% | `8795ac45e1354f9a83bc829723ed7f3b` |

## Interpretation boundary

Feature comparison uses validation evidence only. It must not be used to select a new test result after seeing the benchmark's historical test results. Terminal fraud-risk features are intentionally excluded because they require historical labels and an explicit label-delay policy for correct training and serving.

## Observations and progression

The highest validation Average Precision is `combined_label_free_context` at 0.275517. Compared with the fixed baseline (0.235813), this is an absolute increase of 0.039704 and a relative increase of 16.84%.

The customer-spending features account for nearly all of the observed improvement: they reach 0.275028 AP, a 16.63% relative increase over the baseline. Calendar context is effectively neutral (0.235796), while terminal activity alone gives a small increase (0.237800, 0.84% relative). Adding all label-free groups produces only a further 0.000489 AP over customer spending alone, but has the highest recorded AP and F1.

`combined_label_free_context` is retained as the strongest observed contextual feature set for the Handbook study. This is validation evidence only: it does not change the completed benchmark's historical test evidence, and no new test run is justified by this result.
