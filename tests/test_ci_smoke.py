"""Small synthetic ingestion, fitting and validation integration check."""
import sqlite3

import numpy as np
import pandas as pd

from automation.run_data_pipeline import run_once
from fraud_detection.evaluation.validation import fit_and_evaluate_validation
from fraud_detection.modeling.model_families import ModelFamilyConfig, build_model_pipeline
from fraud_detection.serving.contract import MODEL_FEATURES
from test_automated_data_pipeline import valid_batch


def test_synthetic_ingestion_model_and_validation(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    rows = pd.concat([valid_batch(str(i)) for i in range(40)], ignore_index=True)
    rows.to_csv(inbox / "synthetic.csv", index=False)
    receipt = run_once(tmp_path, stability_seconds=0)[0]
    assert receipt["status"] == "success"
    assert receipt["ml_pipeline_triggered"] is False
    with sqlite3.connect(tmp_path / "fraud_pipeline.db") as connection:
        cleaned = pd.read_sql_query("SELECT * FROM clean_transactions", connection)
    for feature in MODEL_FEATURES[-3:]:
        cleaned[feature] = 0
    cleaned["is_fraud"] = cleaned["is_fraud"].astype(int)
    config = ModelFamilyConfig("ci_lightgbm", "lightgbm", "one_hot", {"n_estimators": 5, "min_child_samples": 2})
    model = build_model_pipeline(config, positive_class_weight=2)
    metrics, workloads, _ = fit_and_evaluate_validation(
        model, cleaned.iloc[:90], cleaned.iloc[90:], feature_columns=MODEL_FEATURES, target_column="is_fraud"
    )
    assert list(model.feature_names_in_) == MODEL_FEATURES
    assert list(model.classes_) == [0, 1]
    assert np.isfinite(metrics["validation_average_precision"])
    assert len(workloads) > 0
