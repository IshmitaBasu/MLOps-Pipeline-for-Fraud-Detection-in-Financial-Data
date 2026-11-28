"""Training-only preparation, scoring checks and lineage for a monitoring reference."""

# %% Imports and fixed feature contract
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fraud_detection.common.training_data import FULL_ROWS, SMOKE_ROWS, load_training_data
from fraud_detection.modeling.model_families import FROZEN_FULL_SPLIT_HASH
from fraud_detection.modeling.oversampling import MODEL_FEATURES
from fraud_detection.diagnostics.predictive_signal import add_training_history
from fraud_detection.features.sender_location_history import HISTORY_FEATURES
from fraud_detection.common.io import sha256_file
from fraud_detection.evaluation.final_test import FROZEN_THRESHOLD


# %% Frozen training reconstruction followed by label-independent history
def prepare_reference_history(
    raw_path: Path,
    mode: str,
    *,
    expected_hash: str = FROZEN_FULL_SPLIT_HASH,
    expected_rows: int = FULL_ROWS,
    smoke_rows: int = SMOKE_ROWS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    training, lineage = load_training_data(
        raw_path, mode, expected_hash=expected_hash, expected_rows=expected_rows, smoke_rows=smoke_rows
    )
    labels_before = training["is_fraud"].copy()
    prepared = add_training_history(training)
    if not prepared["is_fraud"].equals(labels_before):
        raise ValueError("History preparation changed target labels.")
    if not set(MODEL_FEATURES).issubset(prepared.columns):
        raise ValueError("Prepared training data does not satisfy the frozen model feature contract.")
    if (prepared[HISTORY_FEATURES[1]] > prepared[HISTORY_FEATURES[0]]).any():
        raise ValueError("Sender-location history cannot exceed sender history.")
    lineage.update(
        {
            "feature_set": "original_v1_plus_fraud_behaviour_features_v2",
            "model_features": MODEL_FEATURES,
            "history_features": HISTORY_FEATURES,
            "history_definition": "strictly_earlier_training_events_only",
            "target_used_to_construct_history": False,
            "validation_events_used_to_construct_history": False,
            "test_events_used_to_construct_history": False,
        }
    )
    return prepared, lineage


# %% Aggregate receipt; no transaction rows or identifiers are exported
def history_preparation_receipt(prepared: pd.DataFrame, lineage: dict[str, Any]) -> dict[str, Any]:
    history = prepared[HISTORY_FEATURES].astype("int64")
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(history, index=True).to_numpy(dtype="uint64").tobytes()
    ).hexdigest()
    return {
        "status": "history_prepared",
        "scope": lineage["scope"],
        "evidence_scope": lineage["evidence_scope"],
        "training_rows": int(len(prepared)),
        "training_fraud_rows": int(prepared["is_fraud"].sum()),
        "history_sha256": digest,
        "sender_prior_count_max": int(history[HISTORY_FEATURES[0]].max()),
        "sender_location_prior_count_max": int(history[HISTORY_FEATURES[1]].max()),
        "new_location_rows": int(history[HISTORY_FEATURES[2]].sum()),
        "model_scored": False,
        "model_fitted": False,
        "reference_profile_created": False,
        "validation_features_retained": False,
        "test_features_retained": False,
        "transaction_rows_exported": False,
        "automatic_retraining": False,
    }


# %% Frozen evaluated-model loading and score validity checks
def load_frozen_monitoring_model(
    model_path: Path,
    protocol_path: Path,
    expected_model_sha256: str,
) -> tuple[Any, dict[str, Any]]:
    """Load the evaluated research pipeline only after byte and contract checks."""

    if not model_path.is_file() or not protocol_path.is_file():
        raise FileNotFoundError("The evaluated model artifact or its frozen protocol is missing.")
    actual_hash = sha256_file(model_path)
    if actual_hash != expected_model_sha256:
        raise ValueError("The monitoring model bytes differ from the frozen evaluated research model.")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("threshold") != FROZEN_THRESHOLD or protocol.get("configuration") != "lgbm_reference":
        raise ValueError("The frozen evaluation protocol does not match the retained research model.")
    if protocol.get("feature_set") != "original_v1_plus_fraud_behaviour_features_v2":
        raise ValueError("The frozen evaluation protocol has an unexpected feature set.")
    model = joblib.load(model_path)
    model_features = list(getattr(model, "feature_names_in_", []))
    if model_features != MODEL_FEATURES:
        raise ValueError("The evaluated model feature order differs from the frozen monitoring contract.")
    return model, {
        "model_sha256": actual_hash,
        "threshold": FROZEN_THRESHOLD,
        "model_features": MODEL_FEATURES,
        "protocol": protocol,
    }


def score_reference_rows(model: Any, prepared: pd.DataFrame) -> pd.DataFrame:
    """Attach valid research scores without fitting or retaining extra partitions."""

    if not set(MODEL_FEATURES).issubset(prepared.columns):
        raise ValueError("Prepared training rows do not contain the frozen monitoring feature contract.")
    if not hasattr(model, "predict_proba"):
        raise TypeError("The frozen research model does not expose probability scores.")
    scores = np.asarray(model.predict_proba(prepared[MODEL_FEATURES])[:, 1], dtype="float64")
    if len(scores) != len(prepared) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("The frozen model produced invalid monitoring-reference scores.")
    scored = prepared.copy()
    scored["score"] = scores
    return scored
