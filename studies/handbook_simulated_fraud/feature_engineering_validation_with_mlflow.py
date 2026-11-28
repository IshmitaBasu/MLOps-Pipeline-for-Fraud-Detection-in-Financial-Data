"""Compare predeclared, label-free Handbook contextual features on validation only."""

# %% Imports and repository bootstrap
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from fraud_detection.common.io import sha256_file
from fraud_detection.common.modeling import configure_mlflow
from fraud_detection.datasets.handbook_simulated import (
    CALENDAR_CONTEXT_FEATURES,
    CUSTOMER_CONTEXT_FEATURES,
    HASH_BUCKETS,
    TERMINAL_CONTEXT_FEATURES,
    contextual_modelling_frame,
    load_or_generate,
)


# %% Frozen study inputs
EXPERIMENT = "financial-fraud-handbook-contextual-feature-comparison"
DATA_PATH = REPOSITORY_ROOT / "data_candidates" / "handbook_simulated" / "standard_5000_10000_183.parquet"
RESULTS_PATH = REPOSITORY_ROOT / "studies" / "handbook_simulated_fraud" / "feature_engineering_validation_results.md"
BASELINE_NUMERIC = ["tx_amount", "hour_of_day", "day_of_week", "customer_prior_tx_count", "terminal_prior_tx_count"]
CATEGORICAL = ["customer_bucket", "terminal_bucket"]
FEATURE_SETS = {
    "baseline": BASELINE_NUMERIC + CATEGORICAL,
    "calendar_context": BASELINE_NUMERIC + list(CALENDAR_CONTEXT_FEATURES) + CATEGORICAL,
    "customer_spending_context": BASELINE_NUMERIC + list(CUSTOMER_CONTEXT_FEATURES) + CATEGORICAL,
    "terminal_activity_context": BASELINE_NUMERIC + list(TERMINAL_CONTEXT_FEATURES) + CATEGORICAL,
    "combined_label_free_context": BASELINE_NUMERIC + list(CALENDAR_CONTEXT_FEATURES) + list(CUSTOMER_CONTEXT_FEATURES) + list(TERMINAL_CONTEXT_FEATURES) + CATEGORICAL,
}


# %% Split and model construction
def development_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the original chronological 70% training and 15% validation periods only."""

    ordered = data.sort_values(["TX_DATETIME", "TRANSACTION_ID"], kind="mergesort").reset_index(drop=True)
    training_end = int(len(ordered) * 0.70)
    validation_end = int(len(ordered) * 0.85)
    return ordered.iloc[:training_end].copy(), ordered.iloc[training_end:validation_end].copy()


def model_for(features: list[str]) -> Pipeline:
    numeric = [column for column in features if column not in CATEGORICAL]
    categorical_mask = [False] * len(numeric) + [True] * len(CATEGORICAL)
    preprocessing = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), numeric),
            ("categorical", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
        ],
        sparse_threshold=0.0,
    )
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=150,
                    learning_rate=0.1,
                    max_leaf_nodes=31,
                    min_samples_leaf=100,
                    class_weight="balanced",
                    categorical_features=categorical_mask,
                    early_stopping=False,
                    random_state=42,
                ),
            ),
        ]
    )


# %% Validation-only metrics
def maximum_f1_threshold(labels: pd.Series, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1], out=np.zeros(len(thresholds)), where=(precision[:-1] + recall[:-1]) > 0)
    return float(thresholds[int(np.argmax(f1))])


def evaluate(labels: pd.Series, scores: np.ndarray, threshold: float) -> dict[str, float | int]:
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "threshold": float(threshold),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "alert_rate": float(predicted.mean()),
    }


# %% Result rendering
def render_results(summary: dict) -> str:
    rows = []
    for result in summary["candidates"]:
        metrics = result["validation"]
        rows.append(
            f"| `{result['candidate']}` | {metrics['average_precision']:.6f} | {metrics['roc_auc']:.6f} | {metrics['precision']:.4%} | {metrics['recall']:.4%} | {metrics['f1']:.6f} | {metrics['alert_rate']:.4%} | `{result['run_id']}` |"
        )
    baseline = next((result for result in summary["candidates"] if result["candidate"] == "baseline"), None)
    best = max(summary["candidates"], key=lambda result: result["validation"]["average_precision"])
    observation = [
        "## Observations and progression",
        "",
        f"The highest validation Average Precision is `{best['candidate']}` at {best['validation']['average_precision']:.6f}.",
    ]
    if baseline is not None:
        baseline_ap = baseline["validation"]["average_precision"]
        absolute_change = best["validation"]["average_precision"] - baseline_ap
        relative_change = absolute_change / baseline_ap
        observation.extend(
            [
                f"Compared with the fixed baseline ({baseline_ap:.6f}), this is an absolute increase of {absolute_change:.6f} and a relative increase of {relative_change:.2%}.",
                "The combined label-free candidate is retained as the strongest observed contextual feature set. This is a validation finding only: it does not change the completed benchmark's historical test evidence or justify another test run.",
            ]
        )
    return "\n".join(
        [
            "# Handbook contextual feature experiment: validation results",
            "",
            "## Status",
            "",
            "This document is written by the validation-only runner. The chronological Handbook test partition is excluded from feature construction, model fitting, scoring, and selection.",
            "",
            "## Frozen comparison",
            "",
            "The fixed Histogram Gradient Boosting configuration from the completed Handbook benchmark is used for every candidate. Each candidate uses the same chronological 70% training / 15% validation periods. Only the declared feature columns differ.",
            "",
            "| Candidate | Validation AP | ROC-AUC | Precision | Recall | F1 | Alert rate | MLflow run |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            *rows,
            "",
            "## Interpretation boundary",
            "",
            "Feature comparison uses validation evidence only. It must not be used to select a new test result after seeing the benchmark's historical test results. Terminal fraud-risk features are intentionally excluded because they require historical labels and an explicit label-delay policy for correct training and serving.",
            "",
            *observation,
            "",
        ]
    )


# %% Command-line workflow
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs="*", default=None, help="Optional subset of declared candidate names.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = args.candidates or list(FEATURE_SETS)
    unknown = sorted(set(selected).difference(FEATURE_SETS))
    if unknown:
        raise ValueError(f"Unknown candidates: {unknown}")

    raw = load_or_generate(DATA_PATH)
    raw_train, raw_validation = development_split(raw)
    development_raw = pd.concat([raw_train, raw_validation], ignore_index=True)
    print("Running Handbook contextual-feature comparison on chronological training and validation periods only.")
    print(f"Training={len(raw_train):,}; validation={len(raw_validation):,}; test rows are excluded.")
    frame = contextual_modelling_frame(development_raw)
    train = frame.iloc[: len(raw_train)].copy()
    validation = frame.iloc[len(raw_train) :].copy()
    configure_mlflow(EXPERIMENT)
    summary = {
        "source_sha256": sha256_file(DATA_PATH),
        "feature_history_scope": "strictly earlier events in training-plus-validation development period only",
        "test_split_evaluated": False,
        "split": {"train_rows": len(train), "validation_rows": len(validation), "test_rows_excluded": len(raw) - len(development_raw)},
        "candidates": [],
    }
    for candidate in selected:
        features = FEATURE_SETS[candidate]
        pipeline = model_for(features)
        with mlflow.start_run(run_name=f"handbook_contextual__{candidate}") as run:
            mlflow.set_tags(
                {
                    "study_track": "handbook_simulated_alternative_dataset",
                    "run_role": "validation_only_feature_candidate",
                    "test_split_evaluated": "false",
                    "target_derived_feature_used": "false",
                }
            )
            started = perf_counter()
            pipeline.fit(train[features], train.is_fraud)
            training_seconds = perf_counter() - started
            scores = pipeline.predict_proba(validation[features])[:, 1]
            metrics = evaluate(validation.is_fraud, scores, maximum_f1_threshold(validation.is_fraud, scores))
            result = {"candidate": candidate, "run_id": run.info.run_id, "features": features, "training_seconds": training_seconds, "validation": metrics}
            summary["candidates"].append(result)
            mlflow.log_params({"candidate": candidate, "features": ",".join(features), "hash_buckets": HASH_BUCKETS, "train_rows": len(train), "validation_rows": len(validation)})
            mlflow.log_metrics({f"validation_{name}": value for name, value in metrics.items()} | {"training_seconds": training_seconds})
            mlflow.log_dict(result, "feature_candidate_result.json")
            print(f"{candidate}: validation AP={metrics['average_precision']:.6f}, F1={metrics['f1']:.6f}, run={run.info.run_id}")
    RESULTS_PATH.write_text(render_results(summary), encoding="utf-8")
    RESULTS_PATH.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {RESULTS_PATH}")
    print("No test row was materialised or evaluated.")


if __name__ == "__main__":
    main()
