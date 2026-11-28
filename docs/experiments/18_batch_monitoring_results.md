# Batch monitoring results

## Status

The monitoring engine and rule-based recommendation workflow were implemented and smoke-checked on 10 October 2026. The aggregate research monitoring reference was frozen from the original dataset's training partition on 23 November 2026. A real post-deployment monitoring run is still pending because no sufficiently large real future batch exists.

## Automated checks

Ten focused tests cover identical-population PSI, shifted-population detection, bin mismatch rejection, missing-schema rejection, invalid-reference rejection, delayed-label and fraud-value metrics, missing-label reporting, human-gated critical decisions, read-only SQLite ledger loading, and training-only history integration.

The monitor does not train, register or deploy a model. It does not read or rescore the consumed test split. Critical drift never triggers automatic retraining.

## Synthetic smoke run

| Item | Result |
| --- | --- |
| MLflow experiment | `financial-fraud-stage-18-batch-monitoring` |
| Run | `fb6bf3f939f645ad89ea2bc161aacf74` |
| Reference / current rows | 10,000 / 5,000 invented rows |
| Maximum PSI | 2.348048 |
| Recommendation | `investigate_before_retraining_decision` |
| Delayed-label calculation | Available for the invented batch |
| Automatic retraining | False |

The shift was deliberately inserted. Geo-anomaly score, time since last transaction, velocity, sender history and spending deviation crossed the critical PSI threshold; amount and model score crossed the warning threshold. The invented fraud-value recall was 51.99%, below the configured 80% research floor. These values show that the rules respond to a known change; they say nothing about the real fraud model or a real operating population.

## Training-history preparation smoke run

| Item | Result |
| --- | --- |
| Initial / reproduced MLflow runs | `4ef6554919034959a1aa69b8ae08a73f` / `e71177954aa04b9585d19a50b3df4f08` |
| Retained training rows | 35,000 |
| Training fraud rows | 1,257 |
| Maximum sender / sender-location prior counts | 2 / 1 |
| New-location rows | 606 |
| Model loaded, fitted or scored | No |
| Reference profile frozen | No |
| Validation/test features retained | No |

The low history counts reflect sparse history in the 50,000-row smoke population and must not be interpreted as the full-data distribution. The runs verify that the canonical-reference path reuses the frozen training-only extraction and strictly earlier, label-independent history logic. Both produced the same aggregate history checksum, `516bd9731caf880e1c467a328db7757c38346fd0db9bd635ba81feacbbf5dc76`, confirming deterministic reproduction of this smoke preparation.

## Scored-reference smoke run

| Item | Result |
| --- | --- |
| MLflow run | `0a631b9b832143cb89cc7a34a5bac478` |
| Reference rows | 35,000 frozen training rows |
| Model | Stage 14 evaluated LightGBM, run `37b41018f28646598344fbcfe4ea4db6` |
| Model fitted | No |
| Reference profile created | Yes, temporary smoke profile only |
| Validation/test rows retained or scored | No |
| Model checksum verified against serving manifest | Yes |

The smoke workflow successfully reconstructed the frozen training sample, added strictly earlier history features, checked the evaluated-model bytes, produced valid scores and created an aggregate profile. Its profile was written to a temporary directory and logged to MLflow, then removed. This proves the full workflow path; it is not the canonical full-data reference and is not model-performance evidence.

## Full scored training-reference run

| Item | Result |
| --- | --- |
| MLflow run | `1d4302053ef44757a194c6f64bbaea34` |
| MLflow experiment | `financial-fraud-stage-18-batch-monitoring` |
| Reference rows | 3,500,000 frozen training rows |
| Model | Stage 14 evaluated LightGBM, run `37b41018f28646598344fbcfe4ea4db6` |
| Model fitted or retrained | No |
| Validation/test features retained or scored | No |
| Stored output | Aggregate profile, lineage and receipt JSON only |
| Local profile | `monitoring_runs/research_v1_training_reference/monitoring_reference_profile.json` |

The full workflow completed successfully. It reproduced the frozen training membership, rebuilt label-independent strictly earlier history features, verified the evaluated-model bytes against the serving manifest, and scored all 3.5 million training rows. The resulting profile records normal feature distributions, score distribution and alert rate for the frozen research model and threshold. It is a monitoring reference, not new model-performance evidence: the model was trained on this population.

## Current decision

The monitoring component is ready for a properly scoped reference and later operational batch. The current manual API records are too few to support a meaningful distribution comparison. Therefore, no actual drift conclusion, performance-degradation claim or retraining decision has been made.

The research monitoring reference is frozen. The current manual API records are still too few to support a meaningful real distribution comparison. The next operational use is to monitor a sufficiently large future scored batch or a larger API-ledger batch against this reference. The documented aggregate monitoring report is sufficient for this research prototype; a dashboard is not required and should not fabricate operational values.
