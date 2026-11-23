"""Benchmark established model families on the public handbook simulator."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

# The controlled Windows runner forbids child-worker creation.  These settings
# retain the declared estimator hyperparameters while making thread use explicit.
for _thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_variable, "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from fraud_detection.common.modeling import configure_mlflow
from fraud_detection.common.io import sha256_file
from fraud_detection.datasets.handbook_simulated import HASH_BUCKETS, load_or_generate, modelling_frame

EXPERIMENT = "financial-fraud-handbook-simulated-benchmark"
DATA_PATH = REPOSITORY_ROOT / "data_candidates" / "handbook_simulated" / "standard_5000_10000_183.parquet"
SUMMARY_PATH = REPOSITORY_ROOT / "studies" / "handbook_simulated_fraud" / "benchmark_results.md"
CATEGORICAL = ["customer_bucket", "terminal_bucket"]
NUMERIC = ["tx_amount", "hour_of_day", "day_of_week", "customer_prior_tx_count", "terminal_prior_tx_count"]
FEATURES = NUMERIC + CATEGORICAL


def time_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = frame.sort_values(["event_timestamp", "TRANSACTION_ID"], kind="mergesort").reset_index(drop=True)
    first, second = int(len(frame) * 0.70), int(len(frame) * 0.85)
    train, validation, test = frame.iloc[:first].copy(), frame.iloc[first:second].copy(), frame.iloc[second:].copy()
    if any(part.is_fraud.nunique() != 2 for part in (train, validation, test)):
        raise ValueError("Chronological split must contain both classes in every partition.")
    return train, validation, test


def sparse_preprocessor(*, scale: bool = False) -> ColumnTransformer:
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [("numeric", Pipeline(numeric_steps), NUMERIC), ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)]
    )


def ordinal_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), NUMERIC),
            (
                "categorical",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL,
            ),
        ],
        sparse_threshold=0.0,
    )


def models(positive_weight: float) -> dict[str, Pipeline]:
    categorical_mask = [False] * len(NUMERIC) + [True] * len(CATEGORICAL)
    import lightgbm
    import xgboost
    from catboost import CatBoostClassifier

    return {
        "logistic_sgd": Pipeline(
            [("preprocessing", sparse_preprocessor(scale=True)), ("model", SGDClassifier(loss="log_loss", class_weight="balanced", random_state=42))]
        ),
        "random_forest_depth_12": Pipeline(
            [
                ("preprocessing", sparse_preprocessor()),
                ("model", RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=100, max_features="sqrt", class_weight="balanced_subsample", random_state=42, n_jobs=1)),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("preprocessing", ordinal_preprocessor()),
                ("model", HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=100, class_weight="balanced", categorical_features=categorical_mask, early_stopping=False, random_state=42)),
            ]
        ),
        "lightgbm": Pipeline(
            [
                ("preprocessing", sparse_preprocessor()),
                ("model", lightgbm.LGBMClassifier(objective="binary", n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, scale_pos_weight=positive_weight, random_state=42, n_jobs=1, verbosity=-1)),
            ]
        ),
        "xgboost": Pipeline(
            [
                ("preprocessing", sparse_preprocessor()),
                ("model", xgboost.XGBClassifier(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=1.0, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, scale_pos_weight=positive_weight, random_state=42, n_jobs=1)),
            ]
        ),
        "catboost": Pipeline(
            [
                ("preprocessing", ordinal_preprocessor()),
                ("model", CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6, auto_class_weights="Balanced", random_seed=42, thread_count=1, allow_writing_files=False, verbose=False)),
            ]
        ),
    }


def selected_threshold(labels: pd.Series, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1], out=np.zeros(len(thresholds)), where=(precision[:-1] + recall[:-1]) > 0)
    return float(thresholds[int(np.argmax(f1))])


def metrics(labels: pd.Series, scores: np.ndarray, threshold: float) -> dict[str, float | int]:
    predicted = scores >= threshold
    positives = int(labels.sum())
    order = np.argsort(-scores, kind="stable")
    top_one = order[: max(1, int(len(labels) * 0.01))]
    true_positive = int((predicted & labels.astype(bool).to_numpy()).sum())
    false_positive = int((predicted & ~labels.astype(bool).to_numpy()).sum())
    return {
        "prevalence": float(labels.mean()),
        "average_precision": float(average_precision_score(labels, scores)),
        "average_precision_lift": float(average_precision_score(labels, scores) / labels.mean()),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "threshold": threshold,
        "precision_at_threshold": true_positive / max(true_positive + false_positive, 1),
        "recall_at_threshold": true_positive / positives,
        "f1_at_threshold": float(f1_score(labels, predicted, zero_division=0)),
        "top_1pct_precision": float(labels.iloc[top_one].mean()),
        "top_1pct_recall": float(labels.iloc[top_one].sum() / positives),
    }


def render_report(summary: dict) -> str:
    rows = []
    for result in summary["models"]:
        validation, test = result["validation"], result["test"]
        rows.append(
            f"| {result['model']} | {validation['average_precision']:.6f} | {validation['average_precision_lift']:.2f}x | {validation['top_1pct_recall']:.2%} | {test['average_precision']:.6f} | {test['average_precision_lift']:.2f}x | {test['top_1pct_recall']:.2%} | {result['training_seconds']:.1f} |")
    return "\n".join(
        [
            "# Fraud Detection Handbook simulated-data benchmark",
            "",
            "## Scope",
            "",
            "This supporting experiment uses the public standard simulator: 5,000 customers, 10,000 terminals and 183 days. The three label-generation scenarios are amount above 220, temporarily compromised terminals, and temporarily compromised customers with inflated amounts. It is an intentionally interpretable synthetic benchmark, not real-world ground truth.",
            "The simulator source is [Fraud Detection Handbook: Simulated Dataset](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html).",
            "",
            "The model inputs are transaction amount, hour, day of week, 128-bucket deterministic representations of customer and terminal IDs, and strictly earlier label-free customer/terminal transaction counts. `TX_FRAUD_SCENARIO` is excluded because it is target-derived. The 70/15/15 chronological split is fixed before fitting; each model picks its threshold on validation and applies it unchanged to test.",
            "All fitting used one worker because this controlled Windows environment prohibits model worker-pool creation; model hyperparameters otherwise match the declared study configurations.",
            "",
            "## Dataset and split",
            "",
            f"- Rows: {summary['population']['rows']:,}; fraud rows: {summary['population']['fraud_rows']:,} ({summary['population']['prevalence']:.4%}).",
            f"- Cache SHA-256: `{summary['source_sha256']}`.",
            f"- Train / validation / test: {summary['split']['train_rows']:,} / {summary['split']['validation_rows']:,} / {summary['split']['test_rows']:,} chronological rows.",
            "",
            "## Results",
            "",
            "| Model | Validation AP | Validation AP lift | Validation top-1% recall | Test AP | Test AP lift | Test top-1% recall | Training seconds |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            *rows,
            "",
            "## Interpretation boundary",
            "",
            "Raw Average Precision must not be compared directly with the original fraud or IBM AML studies: their targets, prevalence, fields, split protocols and test-access status differ. Use the within-dataset lift over prevalence and the robustness of rankings across datasets instead. In particular, strong performance here confirms that a model family can learn the simulator's transparent patterns; it does not validate deployment performance on real fraud.",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of declared model names.")
    args = parser.parse_args()
    data = load_or_generate(DATA_PATH)
    frame = modelling_frame(data)
    train, validation, test = time_split(frame)
    available = models((len(train) - train.is_fraud.sum()) / train.is_fraud.sum())
    selected = args.models or list(available)
    unknown = sorted(set(selected).difference(available))
    if unknown:
        raise ValueError(f"Unknown models: {unknown}")
    configure_mlflow(EXPERIMENT)
    summary = {
        "source_sha256": sha256_file(DATA_PATH),
        "simulator": "Fraud Detection Handbook SimulatedDataset standard parameters",
        "feature_contract": {"features": FEATURES, "hash_buckets": HASH_BUCKETS, "excluded": ["TX_FRAUD_SCENARIO", "TX_FRAUD", "TRANSACTION_ID", "TX_DATETIME"]},
        "population": {"rows": int(len(frame)), "fraud_rows": int(frame.is_fraud.sum()), "prevalence": float(frame.is_fraud.mean())},
        "split": {"train_rows": int(len(train)), "validation_rows": int(len(validation)), "test_rows": int(len(test)), "strategy": "chronological_70_15_15"},
        "models": [],
    }
    for name in selected:
        model = available[name]
        with mlflow.start_run(run_name=f"handbook_simulated_{name}") as run:
            mlflow.set_tags({"study_track": "handbook_simulated_alternative_dataset", "target_semantics": "synthetic_transaction_fraud", "split_strategy": "chronological", "target_derived_scenario_excluded": "true"})
            started = perf_counter()
            model.fit(train[FEATURES], train.is_fraud)
            training_seconds = perf_counter() - started
            validation_scores = model.predict_proba(validation[FEATURES])[:, 1]
            threshold = selected_threshold(validation.is_fraud, validation_scores)
            test_scores = model.predict_proba(test[FEATURES])[:, 1]
            result = {"model": name, "run_id": run.info.run_id, "training_seconds": training_seconds, "validation": metrics(validation.is_fraud, validation_scores, threshold), "test": metrics(test.is_fraud, test_scores, threshold)}
            summary["models"].append(result)
            mlflow.log_params({"model": name, "features": ",".join(FEATURES), "hash_buckets": HASH_BUCKETS, "train_rows": len(train), "validation_rows": len(validation), "test_rows": len(test)})
            mlflow.log_metrics({f"validation_{key}": value for key, value in result["validation"].items()} | {f"test_{key}": value for key, value in result["test"].items()} | {"training_seconds": training_seconds})
            mlflow.log_dict(summary | {"models": [result]}, "handbook_simulated_model_summary.json")
            print(f"{name}: validation AP={result['validation']['average_precision']:.6f}; test AP={result['test']['average_precision']:.6f}", flush=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(render_report(summary), encoding="utf-8")
    (SUMMARY_PATH.with_suffix(".json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
