"""Freeze an aggregate, scored training-only monitoring reference; never fit or evaluate a test set."""

# %% Imports and fixed evidence references
from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow

# %% Repository bootstrap for direct script and VS Code cell execution
import sys

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from fraud_detection.common.modeling import PROJECT_DIR, configure_mlflow
from fraud_detection.common.io import save_json_atomically, sha256_file
from fraud_detection.monitoring.batch import MonitoringThresholds, build_reference_profile
from fraud_detection.monitoring.reference import (
    history_preparation_receipt,
    load_frozen_monitoring_model,
    prepare_reference_history,
    score_reference_rows,
)
from fraud_detection.serving.contract import FINAL_RUN_ID

EXPERIMENT = "financial-fraud-stage-18-batch-monitoring"
RAW_PATH = PROJECT_DIR / "financial_fraud_detection_dataset.csv"
REFERENCE_PATH = PROJECT_DIR / "mlartifacts/5920c17849574c11b4854c3c5290bc41/artifacts/voting_full_data_summary.json"
FINAL_ARTIFACTS = PROJECT_DIR / "mlartifacts" / FINAL_RUN_ID / "artifacts"
MODEL_PATH = FINAL_ARTIFACTS / "evaluated_model/evaluated_lightgbm_pipeline.joblib"
PROTOCOL_PATH = FINAL_ARTIFACTS / "frozen_evaluation_protocol.json"
DEFAULT_OUTPUT = PROJECT_DIR / "monitoring_runs/research_v1_training_reference"
SERVING_MANIFEST = PROJECT_DIR / "serving_artifacts/research_v1/manifest.json"


# %% CLI and immutable source checks
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--raw-data-path", type=Path, default=RAW_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        help="Empty destination for the aggregate profile. Full mode defaults to monitoring_runs/research_v1_training_reference.",
    )
    return parser.parse_args()


def source_hash_for_mode(path: Path, mode: str) -> str:
    if mode == "smoke":
        return "not_calculated_smoke_only"
    reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    expected = reference["raw_dataset_info"]["dataset_sha256"]
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError("Raw source checksum differs from the frozen development source.")
    return actual


def frozen_model_hash() -> str:
    result = json.loads((FINAL_ARTIFACTS / "final_test_evaluation.json").read_text(encoding="utf-8"))
    if result.get("run_id") != FINAL_RUN_ID or result.get("canonical_test_evaluated") is not True:
        raise ValueError("The Stage 14 artifact is not the completed frozen research evaluation.")
    if not SERVING_MANIFEST.is_file():
        raise FileNotFoundError(
            "The verified research serving manifest is required to byte-check the evaluated monitoring model."
        )
    serving_manifest = json.loads(SERVING_MANIFEST.read_text(encoding="utf-8"))
    expected_hash = serving_manifest.get("files", {}).get("model.joblib")
    if (
        serving_manifest.get("model_run_id") != FINAL_RUN_ID
        or serving_manifest.get("threshold") != result["protocol"]["threshold"]
        or serving_manifest.get("model_features") != model_contract_features()
        or not isinstance(expected_hash, str)
    ):
        raise ValueError("The verified serving manifest does not match the frozen research evaluation.")
    return expected_hash


def model_contract_features() -> list[str]:
    """Avoid duplicating the feature order in this command-line workflow."""

    from fraud_detection.modeling.oversampling import MODEL_FEATURES

    return MODEL_FEATURES


def destination_for_mode(args: argparse.Namespace, temporary: Path) -> Path:
    destination = args.output or (temporary if args.mode == "smoke" else DEFAULT_OUTPUT)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Refusing to replace a monitoring reference in a non-empty output directory.")
    destination.mkdir(parents=True, exist_ok=True)
    return destination


# %% Training-history preparation and MLflow receipt
def main() -> None:
    args = parse_args()
    scope = "smoke_test" if args.mode == "smoke" else "full_data"
    tracking_uri = configure_mlflow(EXPERIMENT)
    print(f"Building Stage 18 {args.mode} scored training reference from frozen training rows only.", flush=True)
    source_hash = source_hash_for_mode(args.raw_data_path, args.mode)
    with TemporaryDirectory(prefix="monitoring_reference_") as temporary_directory:
        output = destination_for_mode(args, Path(temporary_directory))
        with mlflow.start_run(run_name=f"monitoring_reference_scored_{scope}") as active:
            mlflow.set_tags(
                {
                    "stage": "18_batch_monitoring",
                    "run_role": "scored_monitoring_reference",
                    "evidence_scope": scope,
                    "training_only": "true",
                    "model_scored": "true",
                    "model_fitted": "false",
                    "reference_profile_created": "true",
                    "test_analysed": "false",
                    "production_approved": "false",
                }
            )
            prepared, lineage = prepare_reference_history(args.raw_data_path, args.mode)
            lineage["source_sha256"] = source_hash
            if args.mode == "full" and sha256_file(args.raw_data_path) != source_hash:
                raise ValueError("Raw source bytes changed during reference-history preparation.")
            model, model_contract = load_frozen_monitoring_model(MODEL_PATH, PROTOCOL_PATH, frozen_model_hash())
            scored = score_reference_rows(model, prepared)
            receipt = history_preparation_receipt(prepared, lineage)
            receipt.update(
                {
                    "status": "scored_reference_profile_created",
                    "model_scored": True,
                    "reference_profile_created": True,
                    "model_run_id": FINAL_RUN_ID,
                    "model_sha256": model_contract["model_sha256"],
                }
            )
            profile = build_reference_profile(
                scored,
                threshold=model_contract["threshold"],
                model_run_id=FINAL_RUN_ID,
                state_version=receipt["history_sha256"],
                thresholds=MonitoringThresholds(),
            )
            profile.update(
                {
                    "source_scope": "frozen_training_reference",
                    "source_sha256": source_hash,
                    "history_sha256": receipt["history_sha256"],
                    "model_sha256": model_contract["model_sha256"],
                    "test_partition_used": False,
                    "model_fitted": False,
                    "automatic_retraining": False,
                }
            )
            profile_path = save_json_atomically(profile, output / "monitoring_reference_profile.json")
            receipt["profile_sha256"] = sha256_file(profile_path)
            save_json_atomically(receipt, output / "monitoring_reference_receipt.json")
            save_json_atomically(lineage, output / "monitoring_reference_lineage.json")
            mlflow.log_dict(lineage, "monitoring_reference_lineage.json")
            mlflow.log_dict(receipt, "monitoring_reference_receipt.json")
            mlflow.log_dict(profile, "monitoring_reference_profile.json")
            mlflow.log_dict(
                {name: version(name) for name in ("pandas", "numpy", "scikit-learn", "lightgbm", "mlflow", "joblib")},
                "library_versions.json",
            )
            mlflow.log_metrics(
                {
                    "reference_rows": profile["rows"],
                    "reference_alert_rate": profile["alert_rate"],
                    "sender_prior_count_max": receipt["sender_prior_count_max"],
                    "sender_location_prior_count_max": receipt["sender_location_prior_count_max"],
                    "new_location_rows": receipt["new_location_rows"],
                }
            )
            for name in (
                "stages/18_prepare_monitoring_reference.py",
                "fraud_detection/monitoring/reference.py",
                "fraud_detection/monitoring/batch.py",
                "fraud_detection/common/training_data.py",
                "fraud_detection/diagnostics/predictive_signal.py",
                "fraud_detection/features/sender_location_history.py",
                "requirements.txt",
            ):
                mlflow.log_artifact(str(PROJECT_DIR / name), artifact_path="source_snapshot")
            print(f"Scored {receipt['training_rows']:,} frozen training rows without fitting a model.", flush=True)
            print(f"Aggregate monitoring profile written to: {profile_path}", flush=True)
            print("Validation and test features were not retained or scored.", flush=True)
            print(f"Stage 18 scored-reference run: {active.info.run_id}", flush=True)
            print(f"Tracking URI: {tracking_uri}\nExperiment: {EXPERIMENT}", flush=True)
            if args.mode == "smoke":
                print("This was a smoke run and is not the canonical monitoring reference.", flush=True)


# %% Executable entry point
if __name__ == "__main__":
    main()
