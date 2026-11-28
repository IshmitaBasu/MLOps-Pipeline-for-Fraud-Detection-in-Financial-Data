# Dataset comparison: original data, IBM AML, and Handbook simulated fraud

## Why I did this comparison

The results on the original fraud dataset were weak, especially when the review workload was limited. I wanted to understand whether this was mainly because of my modelling approach or because the available dataset features do not contain enough useful fraud signal.

To check this, I looked at three datasets:

- the original fraud dataset used in the main project;
- IBM HI-Small, as a separate synthetic money-laundering dataset; and
- the Fraud Detection Handbook simulated fraud dataset.

The datasets are not identical, so I do not treat this as a direct competition between them. The comparison is used to see whether the same general modelling approach can learn stronger patterns when the dataset has a different structure.

## What I did

### Original fraud dataset

I used the completed final evaluation already available in the project. I did not rerun or retune this model. The final model was LightGBM with the retained behavioural features, evaluated once on the locked test set.

### IBM AML dataset

I used the completed IBM validation study. The IBM target is money laundering, not payment-card fraud, so it is supporting evidence only. The model used LightGBM with past-only account behaviour features. The IBM test set has not been used and remains locked.

### Handbook simulated fraud dataset

I added a separate study under `studies/handbook_simulated_fraud/`.

The dataset was generated with the handbook's standard settings: 5,000 customers, 10,000 terminals, and 183 simulated days. This produced 1,754,155 transactions, of which 14,681 are fraud cases (0.84%). The simulator creates fraud using three patterns: unusually large amounts, compromised terminals, and temporarily compromised customers with higher spending.

I excluded `TX_FRAUD_SCENARIO` from the model because it explains directly why a record was labelled as fraud. Using it would be leakage. The model inputs were transaction amount, hour, weekday, compact customer and terminal identifiers, and past transaction counts for the customer and terminal. The past-count features use only earlier transactions and do not use fraud labels.

I sorted the Handbook data by time and used a chronological split:

| Split | Rows | Fraud rows | Period |
| --- | ---: | ---: | --- |
| Training | 1,227,908 | 9,996 | 1 April to 7 August 2018 |
| Validation | 263,123 | 2,355 | 7 August to 3 September 2018 |
| Test | 263,124 | 2,330 | 3 September to 30 September 2018 |

I trained six fixed model configurations: Logistic SGD, Random Forest, Histogram Gradient Boosting, LightGBM, XGBoost, and CatBoost. I selected each model's decision threshold on validation data and applied it unchanged to the test data. I did not tune the models on the Handbook test set.

A later validation-only follow-up used the retained Histogram Gradient Boosting configuration to compare label-free contextual features from the Handbook's feature-engineering approach. Customer transaction counts and past average amounts over 1, 7, and 30 days increased validation AP from 0.235813 to 0.275028 (16.63% relatively). The combined calendar, customer, and terminal-activity set reached 0.275517 (16.84% relatively). Calendar context was neutral and terminal activity alone added little. This follow-up excluded the Handbook test period entirely, so the earlier benchmark test result remains unchanged.

## Controlled behavioural-feature comparison

![Validation Average Precision before and after past-only behavioural features](../docs/images/supporting_studies/behavioural_feature_validation_comparison.png)

**Figure interpretation.** Each panel is a separate controlled validation comparison in which the model configuration stayed fixed and only the feature group changed. Sender-location history improved validation AP by 5.69% relatively on the original dataset, account behaviour improved it by 37.85% on IBM HI-Small, and customer spending history improved it by 16.63% on the Handbook data. These percentages describe within-dataset changes only. The targets, prevalence levels, model families and split protocols differ, so the bar heights must not be used to rank the three datasets directly. The IBM and original panels use stratified validation splits; the Handbook panel uses a chronological validation period. No test split was evaluated to create this figure. A vector [PDF version](../docs/images/supporting_studies/behavioural_feature_validation_comparison.pdf) and the [source manifest](../docs/images/supporting_studies/figure_sources.json) are stored with the image.

## How I ran the Handbook study

From the thesis directory, I ran:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\studies\handbook_simulated_fraud\benchmark_with_mlflow.py"
```

The script generates the standard Handbook dataset if the local cache does not exist, prepares the features, runs all six models, logs the runs to MLflow, and writes the results to:

```text
Code snippets/studies/handbook_simulated_fraud/benchmark_results.md
Code snippets/studies/handbook_simulated_fraud/benchmark_results.json
```

The simulator source is available in the [Fraud Detection Handbook](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html).

## Main comparison

Average Precision (AP) is the main metric because all datasets are imbalanced. AP lift shows how much better the model is than the fraud rate in that evaluation split. The top-1% recall shows how many known positive cases are found if only 1% of transactions can be reviewed.

| Dataset | Evaluation status | Model used for this comparison | Fraud / laundering rate | AP | AP lift | Top-1% precision | Top-1% recall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original fraud | Final locked test set | LightGBM with behavioural features | 3.59% | 0.046860 | 1.31x | 4.84% | 1.35% |
| IBM HI-Small AML | Validation only; test locked | LightGBM with account behaviour | 0.089% | 0.008467 | 9.51x | 1.13% | 12.68% |
| Handbook simulated fraud | Chronological test set | Histogram Gradient Boosting | 0.89% | 0.224158 | 25.31x | 19.00% | 21.46% |

For the Handbook data, the full results were:

| Model | Test AP | AP lift | Top-1% recall |
| --- | ---: | ---: | ---: |
| Logistic SGD | 0.153647 | 17.35x | 17.47% |
| Random Forest | 0.151341 | 17.09x | 24.12% |
| Histogram Gradient Boosting | **0.224158** | **25.31x** | 21.46% |
| LightGBM | 0.125763 | 14.20x | 23.43% |
| XGBoost | 0.126151 | 14.25x | 23.30% |
| CatBoost | 0.126933 | 14.33x | **24.12%** |

## My interpretation

The comparison suggests that the weak result on the original dataset is not only caused by a problem in the modelling approach.

The strongest reason is the Handbook result. All six models learned useful fraud patterns in that dataset. Their AP lift was between 14.20x and 25.31x, while the original final model achieved about 1.31x its fraud rate. This shows that the modelling pipeline can detect rare-event patterns when the data contains clearer signals.

The original dataset also showed similar results across several different nonlinear models. Random Forest, Histogram Gradient Boosting, LightGBM, XGBoost, and CatBoost all had validation AP close to 0.046. Changing the model family therefore did not make a meaningful difference. Also, on the final original test set, the model found only 1.35% of fraud cases when only 1% of transactions were reviewed. This is not enough for a useful practical fraud-detection system.

The IBM result gives additional support, but it is weaker evidence because it is a different problem and only validation was evaluated. Adding account behaviour improved AP from 0.006142 to 0.008467 and increased top-1% recall from 9.00% to 12.68%. So, behavioural information helps, but it does not automatically create a strong detector.

My conclusion is that the original dataset probably has limited predictive information in the fields currently available. This does not mean the original dataset is wrong or unusable. It means that the current features and labels make fraud difficult to distinguish from legitimate transactions. A different standard classifier alone is unlikely to solve this. More useful improvements would likely come from richer behavioural, merchant, device, location, or label-quality information.

There are important limits to this conclusion. The Handbook data is synthetic and its fraud rules are deliberately clear, so its performance should not be treated as real-world performance. The IBM target is money laundering rather than payment fraud, and its test set was not evaluated. For these reasons, the raw scores should not be used to rank the datasets. They only support the conclusion that dataset signal and feature availability are important reasons for the weak original result.

The Handbook contextual-feature follow-up also shows that past-only behavioural context can improve a model when the data contains a learnable customer-spending pattern. It does not establish that the same improvement will transfer to the original dataset, whose available fields and observed predictive signal are different.

## Related files

- `studies/handbook_simulated_fraud/benchmark_with_mlflow.py`
- `studies/handbook_simulated_fraud/benchmark_results.md`
- `studies/handbook_simulated_fraud/feature_engineering_plan.md`
- `studies/handbook_simulated_fraud/feature_engineering_validation_results.md`
- `studies/ibm_aml/validation_baseline.md`
- `studies/ibm_aml/account_behaviour_comparison.md`
- `docs/experiments/14_final_test_evaluation_results.md`
