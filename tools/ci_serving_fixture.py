"""Generate disposable, entirely synthetic serving artifacts for a container smoke test.

This mimics the frozen manifest solely to exercise its checks; it is not the
evaluated model or its feature state and must never be used as research evidence.
"""
from importlib.metadata import version
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from feast import FeatureStore
from feast.repo_config import RepoConfig

from fraud_detection.common.io import sha256_file
from fraud_detection.features.sender_location_store import (
    FEATURE_SERVICE_NAME, build_behaviour_feature_artifacts, build_behaviour_feast_objects, close_local_online_store,
)
from fraud_detection.modeling.model_families import ModelFamilyConfig, build_model_pipeline
from fraud_detection.serving.contract import (
    CONTRACT_VERSION, FEATURE_SET_NAME, FINAL_RUN_ID, FROZEN_FULL_SPLIT_HASH, FROZEN_THRESHOLD, MODEL_FEATURES,
)
from fraud_detection.serving.service import PROJECT, build_state_index


def main():
    bundle = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/ci-bundle")
    bundle.mkdir(exist_ok=False)
    events = pd.DataFrame({"transaction_id": ["synthetic-1", "synthetic-2", "synthetic-3"],
                           "event_timestamp": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"], utc=True),
                           "sender_account": ["A", "A", "B"], "location": ["X", "X", "Y"],
                           "is_fraud": [0, 1, 0]})
    artifacts = build_behaviour_feature_artifacts(events, np.array([0, 1, 2]))
    paths = {"sender": bundle / "sender.parquet", "pair": bundle / "pair.parquet"}
    artifacts.sender_table.to_parquet(paths["sender"], index=False)
    artifacts.sender_location_table.to_parquet(paths["pair"], index=False)
    state = build_state_index(paths, bundle / "state_index.sqlite")
    store = FeatureStore(config=RepoConfig(project=PROJECT, provider="local", registry=str(bundle / "registry.db"),
                                         online_store={"type": "sqlite", "path": str(bundle / "online_store.sqlite")}))
    try:
        store.apply(list(build_behaviour_feast_objects(paths["sender"], paths["pair"])))
        start = artifacts.sender_table["event_timestamp"].min() - pd.Timedelta(microseconds=1)
        end = pd.Timestamp(state["state_cutoff"]) + pd.Timedelta(microseconds=1)
        store.materialize(start.to_pydatetime(), end.to_pydatetime())
    finally:
        close_local_online_store(store)
    frame = pd.DataFrame([{name: ("sample" if name in MODEL_FEATURES[:5] else float(i))
                           for name in MODEL_FEATURES} for i in range(12)])
    config = ModelFamilyConfig("synthetic", "lightgbm", "one_hot", {"n_estimators": 3, "min_child_samples": 2})
    model = build_model_pipeline(config, positive_class_weight=1)
    model.fit(frame, [0, 1] * 6)
    joblib.dump(model, bundle / "model.joblib")
    (bundle / "feature_metadata.json").write_text('{"synthetic": true}', encoding="utf-8")
    names = ("model.joblib", "registry.db", "online_store.sqlite", "state_index.sqlite", "feature_metadata.json")
    files = {name: sha256_file(bundle / name) for name in names}
    manifest = {"contract_version": CONTRACT_VERSION, "model_run_id": FINAL_RUN_ID, "model_registered": False,
                "production_approved": False, "threshold": FROZEN_THRESHOLD, "feature_set": FEATURE_SET_NAME,
                "feature_service": FEATURE_SERVICE_NAME, "split_sha256": FROZEN_FULL_SPLIT_HASH,
                "history_population": "frozen_training_only", "model_features": MODEL_FEATURES,
                "library_versions": {p: version(p) for p in ("scikit-learn", "lightgbm", "pandas", "numpy", "joblib")},
                "files": files, "state_version": files["state_index.sqlite"], **state}
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


if __name__ == "__main__":
    main()
