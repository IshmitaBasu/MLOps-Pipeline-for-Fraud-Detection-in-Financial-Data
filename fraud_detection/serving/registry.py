"""Explicit, research-only MLflow registry loading for the local serving API."""

# %% Imports and pinned registry policy
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from fraud_detection.modeling.oversampling import MODEL_FEATURES
from fraud_detection.common.modeling import CATEGORICAL_FEATURES
from fraud_detection.serving.contract import FINAL_RUN_ID, FROZEN_THRESHOLD

RESEARCH_MODEL_NAME = "financial_fraud_lightgbm_research"


# %% Registry selection and adapter for the existing predictor interface
@dataclass(frozen=True)
class RegistrySelection:
    """An explicit version pin; aliases and implicit latest-version loading are forbidden."""

    uri: str
    model_name: str
    version: str


class RegistryModelAdapter:
    """Expose a registered MLflow Python-function model as a probability scorer."""

    classes_ = np.asarray([0, 1])
    feature_names_in_ = np.asarray(MODEL_FEATURES, dtype=object)

    def __init__(self, model: Any):
        self.model = model

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        model_input = frame[MODEL_FEATURES].copy()
        for name in set(MODEL_FEATURES).difference(CATEGORICAL_FEATURES):
            model_input[name] = pd.to_numeric(model_input[name], errors="raise").astype("float64")
        result = self.model.predict(model_input)
        if not isinstance(result, pd.DataFrame) or "score" not in result:
            raise ValueError("Registered research model returned an invalid score payload.")
        score = pd.to_numeric(result["score"], errors="coerce").to_numpy(dtype="float64")
        if len(score) != len(frame) or not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
            raise ValueError("Registered research model returned invalid probability scores.")
        return np.column_stack((1.0 - score, score))


# %% Contract verification followed by explicit model loading
def load_registered_research_model(selection: RegistrySelection, serving_manifest: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Load one verified version; this function never selects, registers or promotes a model."""

    if selection.model_name != RESEARCH_MODEL_NAME or not selection.version.isdecimal() or int(selection.version) < 1:
        raise ValueError("Registry serving requires the named research model and one explicit positive numeric version.")
    mlflow.set_tracking_uri(selection.uri)
    mlflow.set_registry_uri(selection.uri)
    client = mlflow.tracking.MlflowClient(registry_uri=selection.uri)
    entry = client.get_model_version(selection.model_name, selection.version)
    tags = dict(entry.tags)
    if str(entry.status) != "READY" or tags.get("usage") != "research_only" or tags.get("production_approved") != "false":
        raise ValueError("The selected registry version is not a ready research-only model.")
    model_uri = f"models:/{selection.model_name}/{selection.version}"
    loaded = mlflow.pyfunc.load_model(model_uri)
    wrapper = loaded.unwrap_python_model()
    contract = getattr(wrapper, "contract", None)
    source_sha256 = getattr(wrapper, "source_sha256", None)
    expected_hash = serving_manifest["files"]["model.joblib"]
    if not isinstance(contract, dict) or source_sha256 != expected_hash:
        raise ValueError("The registered model bytes do not match the verified serving bundle.")
    if (
        contract.get("evaluated_run_id") != FINAL_RUN_ID
        or contract.get("source_model_sha256") != expected_hash
        or contract.get("threshold") != FROZEN_THRESHOLD
        or contract.get("model_features") != MODEL_FEATURES
        or contract.get("production_approved") is not False
        or tags.get("evaluated_run_id") != FINAL_RUN_ID
        or tags.get("source_model_sha256") != expected_hash
    ):
        raise ValueError("The registered model contract is incompatible with the frozen serving bundle.")
    return RegistryModelAdapter(loaded), {
        "model_registered": True,
        "registry_model_name": selection.model_name,
        "registry_model_version": selection.version,
        "registry_model_uri": model_uri,
        "registry_registration_run_id": entry.run_id,
        "model_run_id": FINAL_RUN_ID,
        "source_model_sha256": expected_hash,
        "production_approved": False,
    }
