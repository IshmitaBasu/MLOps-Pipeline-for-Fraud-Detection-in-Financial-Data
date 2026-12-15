# Documentation guide

Start with the [project overview](../README.md), then choose the explanation, command reference or evidence relevant to the task. The numbered experiment documents retain their original paths.

## Main navigation

| Need | Location |
| --- | --- |
| Understand folders, code responsibilities and pipeline connections | [Repository guide](guides/repository_guide.md) |
| Copy commands with the correct working directory | [Run commands](guides/run_commands.md) |
| CI workflow, verification evidence and model review gates | [CI and model gates](guides/ci_and_model_gates.md) |
| Current status, detailed findings and remaining thesis work | [Project status](reports/project_status.md) |
| Proposal objectives and completed evaluation evidence | [Evaluation evidence matrix](reports/evaluation_evidence_matrix.md) |
| Architecture diagrams | [Architecture source](architecture/Architecture_Diagram.drawio) |
| Evidence figures | [Images](images/) |
| Notebook and evaluation reports | [Reports](reports/) |
| Animated walkthrough and screenshot evidence | [Video demo](../Video_demo/README.md) |
| Main workflow runners | [Stages](../stages/) |
| Supporting study runners and results | [Studies](../studies/) |
| Reusable code | [fraud_detection](../fraud_detection/) |
| Automated checks | [Tests](../tests/) |

## Reading routes

| Topic | Stages or documents |
| --- | --- |
| Data understanding and preparation | Notebooks 01/03, Stage 02, [feature-store handoff](experiments/feature_store_handoff.md), [incremental ingestion](experiments/automated_data_pipeline.md). |
| Original modelling reference | Stage 04 and [original-feature benchmark](experiments/original_feature_benchmark_v1.md). |
| Feature and model development | Stages 05-13: features, history, Feast, imbalance treatments, model families, tuning and voting. |
| Final evaluation | [Stage 14 results](experiments/14_final_test_evaluation_results.md) and its frozen plan/implementation guide. |
| Serving and registration | [Stage 15 API guide](experiments/15_research_prediction_api_implementation_guide.md), [serving contract](experiments/15_model_serving_feature_contract.md), [Stage 16 registration](experiments/16_research_model_registration.md). |
| Predictive signal | [Stage 17 results](experiments/17_predictive_signal_diagnostics_results.md), [dataset field audit](experiments/17_dataset_source_and_field_audit.md), [Stage 19 multivariate evidence](experiments/19_multivariate_signal_diagnostics.md). |
| Monitoring and controlled future change | [Stage 18 implementation](experiments/18_batch_monitoring_implementation_guide.md) and [results](experiments/18_batch_monitoring_results.md). |
| Supporting datasets | [IBM AML](../studies/ibm_aml/), [Handbook simulated fraud](../studies/handbook_simulated_fraud/), [cross-dataset analysis](../studies/dataset_comparative_analysis.md). |

## Reading one experiment

For an experiment, start with its plan, then its implementation guide, then its results. Some later stages combine those sections in a single document.

- `*_plan.md` records the question, permitted data and decision rule.
- `*_implementation_guide.md` explains the code, checks and commands.
- `*_results.md` records completed runs, values and interpretation.

MLflow provides run-level parameters, artifacts and lineage; the Markdown documents explain the evidence. IBM AML and Handbook use separate datasets and protocols outside the numbered main workflow.

## Detailed document lookup

| Question | Document to read |
| --- | --- |
| What was planned for the feature experiment, and why? | [05_feature_engineering_experiment_plan.md](experiments/05_feature_engineering_experiment_plan.md) |
| How does the feature script work, and how is it run? | [05_feature_engineering_implementation_guide.md](experiments/05_feature_engineering_implementation_guide.md) |
| What values were obtained, and which features should be kept? | [05_feature_engineering_results.md](experiments/05_feature_engineering_results.md) |
| What is the current plan for model optimisation, imbalance handling, thresholds, and acceptance? | [06_model_optimization_and_operational_evaluation_plan.md](experiments/06_model_optimization_and_operational_evaluation_plan.md) |
| How do the stage-06 screening and tuning modes work, and what command should be run? | [06_model_optimization_and_operational_evaluation_implementation_guide.md](experiments/06_model_optimization_and_operational_evaluation_implementation_guide.md) |
| What has been run in stage 06, what values were obtained, and what do they mean? | [06_model_optimization_and_operational_evaluation_results.md](experiments/06_model_optimization_and_operational_evaluation_results.md) |
| What is planned after the review of the weak predictive results? | [07_predictive_quality_improvement_plan.md](experiments/07_predictive_quality_improvement_plan.md) |
| How does the first Stage 07 diagnostic work, and how should it be run? | [07_predictive_quality_improvement_implementation_guide.md](experiments/07_predictive_quality_improvement_implementation_guide.md) |
| Which Stage 07 runs have been completed, what values were obtained, and what follows? | [07_predictive_quality_improvement_results.md](experiments/07_predictive_quality_improvement_results.md) |
| What is the controlled sender-location feature question and decision rule? | [08_sender_location_history_feature_experiment_plan.md](experiments/08_sender_location_history_feature_experiment_plan.md) |
| How is the Stage 08 feature comparison implemented and run? | [08_sender_location_history_feature_experiment_implementation_guide.md](experiments/08_sender_location_history_feature_experiment_implementation_guide.md) |
| What Stage 08 values were obtained and did the feature group progress? | [08_sender_location_history_feature_experiment_results.md](experiments/08_sender_location_history_feature_experiment_results.md) |
| How is the retained history represented and served consistently through Feast? | [09_sender_location_feature_store_implementation_guide.md](experiments/09_sender_location_feature_store_implementation_guide.md) |
| What Stage 09 materialization and consistency results were obtained? | [09_sender_location_feature_store_results.md](experiments/09_sender_location_feature_store_results.md) |
| What imbalance strategies will Stage 10 compare, and how will one be selected? | [10_oversampling_experiment_plan.md](experiments/10_oversampling_experiment_plan.md) |
| How is the Stage 10 smoke workflow implemented and run? | [10_oversampling_experiment_implementation_guide.md](experiments/10_oversampling_experiment_implementation_guide.md) |
| What Stage 10 runs have completed and what were their results? | [10_oversampling_experiment_results.md](experiments/10_oversampling_experiment_results.md) |
| Why does Stage 11 repeat earlier models, which additional families will it compare, and how can one progress? | [11_model_family_comparison_plan.md](experiments/11_model_family_comparison_plan.md) |
| How is the Stage 11 comparison controlled and executed? | [11_model_family_comparison_implementation_guide.md](experiments/11_model_family_comparison_implementation_guide.md) |
| What Stage 11 checks and model runs have completed? | [11_model_family_comparison_results.md](experiments/11_model_family_comparison_results.md) |
| What LightGBM settings will Stage 12 test, and how can one be retained? | [12_lightgbm_tuning_plan.md](experiments/12_lightgbm_tuning_plan.md) |
| How is the limited LightGBM tuning workflow run safely? | [12_lightgbm_tuning_implementation_guide.md](experiments/12_lightgbm_tuning_implementation_guide.md) |
| What Stage 12 checks and tuning runs have completed? | [12_lightgbm_tuning_results.md](experiments/12_lightgbm_tuning_results.md) |
| Why compare voting classifiers and which candidates are fixed? | [13_voting_classifier_comparison_plan.md](experiments/13_voting_classifier_comparison_plan.md) |
| How are voting and threshold diagnostics run, and where are their artifacts? | [13_voting_classifier_comparison_implementation_guide.md](experiments/13_voting_classifier_comparison_implementation_guide.md) |
| What Stage 13 checks and model comparisons have completed? | [13_voting_classifier_comparison_results.md](experiments/13_voting_classifier_comparison_results.md) |
| Which model and rules are fixed for final test evaluation? | [14_final_test_evaluation_plan.md](experiments/14_final_test_evaluation_plan.md) |
| How does final evaluation prevent test tuning and repeated scoring? | [14_final_test_evaluation_implementation_guide.md](experiments/14_final_test_evaluation_implementation_guide.md) |
| What are the final test metrics and their limitations? | [14_final_test_evaluation_results.md](experiments/14_final_test_evaluation_results.md) |
| What must the API receive, what does Feast supply, and how will serving parity be verified? | [15_model_serving_feature_contract.md](experiments/15_model_serving_feature_contract.md) |
| How is the local research prediction API started and its private state managed? | [15_research_prediction_api_implementation_guide.md](experiments/15_research_prediction_api_implementation_guide.md) |
| Which serving checks have passed, and what is still unimplemented? | [15_research_prediction_api_results.md](experiments/15_research_prediction_api_results.md) |
| How is the evaluated model registered, and what happens when a future model changes? | [Stage 16 registration and future-version procedure](experiments/16_research_model_registration.md) |
| How does the training-only predictive-signal investigation work? | [Stage 17 plan and run commands](experiments/17_predictive_signal_diagnostics_plan.md) |
| Which Stage 17 checks and diagnostic runs have completed? | [Stage 17 results](experiments/17_predictive_signal_diagnostics_results.md) |
| Where did the dataset come from, and which field definitions remain uncertain? | [Dataset source and field audit](experiments/17_dataset_source_and_field_audit.md) |
| What does Stage 18 monitor, and which rules lead to investigation? | [Stage 18 monitoring plan](experiments/18_batch_monitoring_plan.md) |
| How are reference profiles, CSV batches and the API ledger monitored? | [Stage 18 implementation guide](experiments/18_batch_monitoring_implementation_guide.md) |
| Which Stage 18 checks have completed? | [Stage 18 results](experiments/18_batch_monitoring_results.md) |
| How does the training-only multivariate-pattern check work, and how is it run? | [Stage 19 multivariate-signal diagnostic](experiments/19_multivariate_signal_diagnostics.md) |
| Why was IBM HI-Small examined, and what did the feasibility audit conclude? | [IBM AML dataset feasibility study](../studies/ibm_aml/dataset_feasibility.md) |
| What was fixed for the IBM AML baseline, and what did validation conclude? | [IBM AML validation baseline](../studies/ibm_aml/validation_baseline.md) |
| How will past-only account behaviour be compared across the two datasets? | [IBM AML account-behaviour comparison](../studies/ibm_aml/account_behaviour_comparison.md) |
| What happened in the Fraud Detection Handbook simulated-fraud benchmark? | [Handbook benchmark results](../studies/handbook_simulated_fraud/benchmark_results.md) |
| Which Handbook contextual features will be compared safely on validation only? | [Handbook contextual feature experiment](../studies/handbook_simulated_fraud/feature_engineering_plan.md) |
| What is the conclusion of the original, IBM, and Handbook comparison? | [Cross-dataset comparative analysis](../studies/dataset_comparative_analysis.md) |
| Where are precision, recall, F1, accuracy, balanced accuracy, and confusion counts for the revised models? | [Stage 11 classification comparison](experiments/11_model_family_comparison_results.md#classification-metrics-at-each-models-maximum-f1-rule) |
| What do the retained LightGBM's complete metrics and different review workloads mean? | [Stage 12 consolidated validation report](experiments/12_lightgbm_tuning_results.md#complete-validation-metrics-for-the-retained-lightgbm) |
| What is the frozen original-feature benchmark? | [original_feature_benchmark_v1.md](experiments/original_feature_benchmark_v1.md) |
| What are the detailed baseline model results? | [baseline_model_development_results_v1.md](experiments/baseline_model_development_results_v1.md) |
| How do preprocessing, Feast, and automated ingestion work? | [02_data_pipeline_preprocessing.md](experiments/02_data_pipeline_preprocessing.md), [feature_store_handoff.md](experiments/feature_store_handoff.md), and [automated_data_pipeline.md](experiments/automated_data_pipeline.md) |
