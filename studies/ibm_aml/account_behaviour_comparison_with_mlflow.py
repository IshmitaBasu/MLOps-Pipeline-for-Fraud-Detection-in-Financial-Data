"""Compare the fixed IBM AML baseline with past-only account behaviour."""

# %% Imports and repository bootstrap
from __future__ import annotations

import argparse
import gc
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import mlflow
import numpy as np
import pandas as pd

import sys

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from fraud_detection.common.io import sha256_file
from fraud_detection.common.modeling import PROJECT_DIR, configure_mlflow
from fraud_detection.datasets.ibm_aml_account_behaviour import (
    HISTORY_FEATURES,
    attach_and_remove_private_keys,
    calculate_account_behaviour_features,
    comparison_decision,
    coverage_summary,
    feature_contract as account_feature_contract,
)
from fraud_detection.datasets.ibm_aml_baseline import (
    CATEGORICAL_FEATURES,
    DEFAULT_CHUNK_ROWS,
    EXPECTED_SHA256,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    REVIEW_RATES,
    SMOKE_ROWS,
    TARGET_COLUMN,
    build_baseline_pipeline,
    build_lightgbm_pipeline,
    fit_and_evaluate_validation,
    make_development_split,
    model_parameters,
    prepare_modeling_population,
    save_validation_figures,
)
from fraud_detection.evaluation.validation import positive_class_weight


# %% Frozen experiment contract
EXPERIMENT = "financial-fraud-study-ibm-aml-account-behaviour"
DEFAULT_DATA_PATH = PROJECT_DIR / "data_candidates" / "ibm_aml" / "HI-Small_Trans.csv"
FROZEN_FULL_SPLIT_RECEIPT = "d968641c3003779c01ba197b9635a09aae7e99e7e101dea9c4cc58aadeafd5cf"
HISTORICAL_BASELINE_RUN = "94ccbdf8542f41f88b8b9fbb6d694db2"
CONTROL = "transaction_fields_reference"
CANDIDATE = "account_behaviour_candidate"


# %% Command-line interface
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    return parser.parse_args()


# %% Aggregate result helpers
def json_records(table: pd.DataFrame) -> list[dict[str, Any]]:
    return table.astype(object).where(table.notna(), None).to_dict(orient="records")


def top_one_recall(workloads: pd.DataFrame) -> float:
    selected = workloads.loc[np.isclose(workloads["requested_review_rate"], 0.01)]
    if len(selected) != 1:
        raise ValueError("Exactly one top-1% workload row is required.")
    return float(selected.iloc[0]["recall"])


def group_payload(result: Any, feature_columns: list[str]) -> dict[str, Any]:
    return {
        "feature_columns": feature_columns,
        "feature_count": len(feature_columns),
        "validation_metrics": result.metrics,
        "validation_review_workloads": json_records(result.workloads),
        "validation_currency_amount_capture": json_records(result.currency_capture),
        "validation_stability": json_records(result.stability),
    }


# %% Validation-only controlled comparison
def main() -> None:
    args = parse_args()
    smoke = args.mode == "smoke"
    evidence_scope = "smoke_test" if smoke else "full_validation"
    row_limit = SMOKE_ROWS if smoke else None

    print(f"Running the IBM AML account-behaviour {args.mode} comparison.", flush=True)
    print("Verifying the candidate file and reconstructing the frozen development split.", flush=True)
    source_sha256 = sha256_file(args.data_path).upper()
    if source_sha256 != EXPECTED_SHA256:
        raise ValueError(
            "The IBM AML file does not match the feasibility-study source receipt. "
            f"Expected {EXPECTED_SHA256}, observed {source_sha256}."
        )

    population, population_receipt = prepare_modeling_population(
        args.data_path,
        source_sha256=source_sha256,
        chunk_rows=args.chunk_rows,
        row_limit=row_limit,
        retain_account_identifiers=True,
    )
    split = make_development_split(population, source_sha256=source_sha256)
    split_manifest = dict(split.manifest)
    del population
    gc.collect()
    if not smoke and split_manifest["split_assignment_sha256"] != FROZEN_FULL_SPLIT_RECEIPT:
        raise ValueError(
            "The full-data split does not match the completed IBM validation baseline. "
            f"Expected {FROZEN_FULL_SPLIT_RECEIPT}, observed {split_manifest['split_assignment_sha256']}."
        )

    print(
        "Frozen stratified random split: "
        f"train={split_manifest['train_rows']:,}, validation={split_manifest['validation_rows']:,}, "
        f"test={split_manifest['held_out_test_rows']:,}.",
        flush=True,
    )
    print("The held-out test split will not be materialised or evaluated.", flush=True)
    print("Building account history from strictly earlier training events only.", flush=True)

    train_features, validation_features = calculate_account_behaviour_features(split.train, split.validation)
    history_coverage = coverage_summary(train_features, validation_features)
    train, validation = attach_and_remove_private_keys(
        split.train, split.validation, train_features, validation_features
    )
    del train_features, validation_features, split
    gc.collect()

    class_weight = positive_class_weight(train[TARGET_COLUMN])
    feature_groups = {
        CONTROL: list(FEATURE_COLUMNS),
        CANDIDATE: [*FEATURE_COLUMNS, *HISTORY_FEATURES],
    }
    pipelines = {
        CONTROL: build_baseline_pipeline(class_weight),
        CANDIDATE: build_lightgbm_pipeline(
            class_weight,
            numeric_features=[*NUMERIC_FEATURES, *HISTORY_FEATURES],
            categorical_features=CATEGORICAL_FEATURES,
        ),
    }
    results = {}
    for group in (CONTROL, CANDIDATE):
        results[group] = fit_and_evaluate_validation(
            pipelines[group], train, validation, feature_columns=feature_groups[group]
        )
        print(
            f"{group}: validation Average Precision="
            f"{results[group].metrics['validation_average_precision']:.6f}, "
            f"top-1% recall={top_one_recall(results[group].workloads):.2%}.",
            flush=True,
        )
        del pipelines[group]
        gc.collect()

    candidate_stability_passes = bool(
        len(results[CANDIDATE].stability) == 6
        and results[CANDIDATE].stability["passes_stability_floor"].all()
    )
    decision = comparison_decision(
        control_average_precision=results[CONTROL].metrics["validation_average_precision"],
        candidate_average_precision=results[CANDIDATE].metrics["validation_average_precision"],
        control_top_one_recall=top_one_recall(results[CONTROL].workloads),
        candidate_top_one_recall=top_one_recall(results[CANDIDATE].workloads),
        candidate_stability_passes=candidate_stability_passes,
        smoke=smoke,
    )
    summary = {
        "purpose": "Measure the effect of past-only account behaviour on the fixed IBM AML validation baseline.",
        "evidence_scope": evidence_scope,
        "source": {"filename": args.data_path.name, "sha256": source_sha256},
        "historical_baseline_run": HISTORICAL_BASELINE_RUN,
        "population_receipt": population_receipt,
        "split_manifest": split_manifest,
        "account_feature_contract": account_feature_contract(),
        "account_history_coverage": history_coverage,
        "raw_account_identifiers_removed_before_modelling": True,
        "model_parameters": model_parameters(class_weight),
        "model_configuration_changed_between_groups": False,
        "groups": {
            group: group_payload(results[group], feature_groups[group]) for group in (CONTROL, CANDIDATE)
        },
        "decision": decision,
        "test_split_evaluated": False,
        "model_registered": False,
        "existing_pipeline_changed": False,
    }

    tracking_uri = configure_mlflow(EXPERIMENT)
    with mlflow.start_run(run_name=f"ibm_aml_account_behaviour_{evidence_scope}") as active:
        summary["run_id"] = active.info.run_id
        mlflow.set_tags(
            {
                "study_track": "ibm_aml_alternative_dataset",
                "run_role": "controlled_account_feature_comparison",
                "evidence_scope": evidence_scope,
                "validation_only": "true",
                "test_split_evaluated": "false",
                "raw_account_identifiers_logged": "false",
                "target_used_to_construct_history": "false",
                "model_registered": "false",
                "existing_pipeline_changed": "false",
            }
        )
        mlflow.log_params(
            {
                "mode": args.mode,
                "row_limit": row_limit if row_limit is not None else "none",
                "chunk_rows": args.chunk_rows,
                "control_group": CONTROL,
                "candidate_group": CANDIDATE,
                "model": "fixed_lightgbm_reference",
                "class_weight_source": "training_partition_only",
                "scale_pos_weight": class_weight,
                "review_rates": ",".join(str(value) for value in REVIEW_RATES),
                "split_assignment_sha256": split_manifest["split_assignment_sha256"],
                "test_split_evaluated": False,
            }
        )
        metrics = {
            "absolute_average_precision_change": decision["absolute_average_precision_change"],
            "relative_average_precision_change": decision["relative_average_precision_change"],
            "top_1pct_recall_change": decision["top_1pct_recall_change"],
        }
        for group in (CONTROL, CANDIDATE):
            for key, value in results[group].metrics.items():
                if isinstance(value, (int, float)) and np.isfinite(value):
                    metrics[f"{group}__{key}"] = float(value)
            metrics[f"{group}__top_1pct_recall"] = top_one_recall(results[group].workloads)
        mlflow.log_metrics(metrics)
        mlflow.log_dict(summary, "ibm_aml_account_behaviour_comparison.json")
        mlflow.log_dict(account_feature_contract(), "account_feature_contract.json")
        mlflow.log_dict(history_coverage, "account_history_coverage.json")
        for table_name, attribute in (
            ("validation_review_workloads", "workloads"),
            ("validation_currency_amount_capture", "currency_capture"),
            ("validation_stability", "stability"),
        ):
            combined = pd.concat(
                [getattr(results[group], attribute).assign(feature_group=group) for group in (CONTROL, CANDIDATE)],
                ignore_index=True,
            )
            mlflow.log_text(combined.to_csv(index=False, lineterminator="\n"), f"{table_name}.csv")
        with TemporaryDirectory(prefix="ibm_aml_account_behaviour_") as temporary:
            evidence_dir = Path(temporary)
            for group in (CONTROL, CANDIDATE):
                save_validation_figures(
                    validation[TARGET_COLUMN],
                    results[group].scores,
                    results[group].metrics["validation_max_f1_threshold"],
                    results[group].workloads,
                    evidence_dir / group,
                )
            mlflow.log_artifacts(str(evidence_dir), artifact_path="validation_evidence")
        mlflow.log_dict(
            {
                package: version(package)
                for package in ("pandas", "numpy", "scikit-learn", "lightgbm", "mlflow")
            },
            "library_versions.json",
        )
        for name in (
            "studies/ibm_aml/account_behaviour_comparison_with_mlflow.py",
            "fraud_detection/datasets/ibm_aml_account_behaviour.py",
            "fraud_detection/datasets/ibm_aml_baseline.py",
            "fraud_detection/features/point_in_time_history.py",
            "studies/ibm_aml/account_behaviour_comparison.md",
            "requirements.txt",
        ):
            mlflow.log_artifact(str(PROJECT_DIR / name), artifact_path="source_snapshot")

        print("IBM AML account-behaviour comparison complete; the test split was not evaluated.", flush=True)
        print(f"Study run: {active.info.run_id}", flush=True)
        print(f"Tracking URI: {tracking_uri}\nExperiment: {EXPERIMENT}", flush=True)
        if smoke:
            print("This was a smoke run and cannot select the account feature set.", flush=True)
        else:
            print(f"Decision: {decision['outcome']}.", flush=True)
        print("No model was registered and the existing fraud pipeline was not changed.", flush=True)


# %% Executable entry point
if __name__ == "__main__":
    main()
