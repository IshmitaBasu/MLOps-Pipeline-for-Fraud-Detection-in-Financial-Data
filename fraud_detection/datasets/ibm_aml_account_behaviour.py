"""Point-in-time account features for the IBM AML supporting study."""

# %% Imports and fixed feature definitions
from __future__ import annotations

from typing import Any, Final

import numpy as np
import pandas as pd

from fraud_detection.datasets.ibm_aml_baseline import ACCOUNT_COLUMNS, ID_COLUMN, TIME_COLUMN
from fraud_detection.features.point_in_time_history import strictly_earlier_training_count

HISTORY_FEATURES: Final = [
    "sender_prior_transaction_count",
    "receiver_prior_transaction_count",
    "sender_receiver_prior_transaction_count",
    "is_new_receiver_for_returning_sender",
]
SENDER_ENTITY: Final = ["from_bank", "from_account"]
RECEIVER_ENTITY: Final = ["to_bank", "to_account"]
PAIR_ENTITY: Final = [*SENDER_ENTITY, *RECEIVER_ENTITY]


# %% Training-only point-in-time construction
def calculate_account_behaviour_features(
    train: pd.DataFrame, validation: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate history from strictly earlier training events only.

    Validation rows may read the retained training state but never update it.
    A test frame cannot be supplied to this interface.
    """

    required = {ID_COLUMN, TIME_COLUMN, *PAIR_ENTITY}
    for name, frame in (("training", train), ("validation", validation)):
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"The {name} frame is missing account-history fields: {missing}")
        if frame.empty:
            raise ValueError(f"The {name} frame cannot be empty.")
        if frame[ID_COLUMN].duplicated().any():
            raise ValueError(f"The {name} frame contains duplicate transaction identifiers.")

    columns = [ID_COLUMN, TIME_COLUMN, *PAIR_ENTITY]
    train_events = train[columns].copy()
    validation_events = validation[columns].copy()
    train_events["_is_training_event"] = np.int8(1)
    validation_events["_is_training_event"] = np.int8(0)
    events = pd.concat([train_events, validation_events], ignore_index=True)

    sender_prior = strictly_earlier_training_count(
        events,
        SENDER_ENTITY,
        time_column=TIME_COLUMN,
        training_indicator="_is_training_event",
        tie_breaker_columns=[ID_COLUMN],
    )
    receiver_prior = strictly_earlier_training_count(
        events,
        RECEIVER_ENTITY,
        time_column=TIME_COLUMN,
        training_indicator="_is_training_event",
        tie_breaker_columns=[ID_COLUMN],
    )
    pair_prior = strictly_earlier_training_count(
        events,
        PAIR_ENTITY,
        time_column=TIME_COLUMN,
        training_indicator="_is_training_event",
        tie_breaker_columns=[ID_COLUMN],
    )

    features = pd.DataFrame(index=events.index)
    features[HISTORY_FEATURES[0]] = sender_prior.astype("int32")
    features[HISTORY_FEATURES[1]] = receiver_prior.astype("int32")
    features[HISTORY_FEATURES[2]] = pair_prior.astype("int32")
    features[HISTORY_FEATURES[3]] = ((sender_prior > 0) & (pair_prior == 0)).astype("int8")
    validate_account_behaviour_features(features)

    boundary = len(train)
    train_features = features.iloc[:boundary].reset_index(drop=True)
    validation_features = features.iloc[boundary:].reset_index(drop=True)
    return train_features, validation_features


def attach_and_remove_private_keys(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    train_features: pd.DataFrame,
    validation_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach aggregate counts and remove raw account identifiers before modelling."""

    if len(train) != len(train_features) or len(validation) != len(validation_features):
        raise ValueError("Account-history rows do not align with the development split.")
    for feature in HISTORY_FEATURES:
        train[feature] = train_features[feature].to_numpy()
        validation[feature] = validation_features[feature].to_numpy()
    train = train.drop(columns=ACCOUNT_COLUMNS)
    validation = validation.drop(columns=ACCOUNT_COLUMNS)
    if set(ACCOUNT_COLUMNS).intersection(train.columns) or set(ACCOUNT_COLUMNS).intersection(validation.columns):
        raise RuntimeError("Raw account identifiers remained after feature construction.")
    return train, validation


def validate_account_behaviour_features(features: pd.DataFrame) -> None:
    missing = sorted(set(HISTORY_FEATURES).difference(features.columns))
    if missing:
        raise ValueError(f"Missing account-behaviour features: {missing}")
    if features[HISTORY_FEATURES].isna().any().any():
        raise ValueError("Account-behaviour features contain missing values.")
    if (features[HISTORY_FEATURES[:3]] < 0).any().any():
        raise ValueError("Account-history counts cannot be negative.")
    if not features[HISTORY_FEATURES[3]].isin([0, 1]).all():
        raise ValueError("The new-receiver indicator must be binary.")
    expected = ((features[HISTORY_FEATURES[0]] > 0) & (features[HISTORY_FEATURES[2]] == 0)).astype("int8")
    if not expected.equals(features[HISTORY_FEATURES[3]].astype("int8")):
        raise ValueError("The new-receiver indicator does not match its definition.")


# %% Aggregate-only lineage and decision evidence
def feature_contract() -> dict[str, Any]:
    return {
        "added_features": list(HISTORY_FEATURES),
        "sender_identity": "from_bank_plus_from_account",
        "receiver_identity": "to_bank_plus_to_account",
        "history_definition": "strictly_earlier_training_events_only",
        "raw_account_identifiers_used_for_counts": True,
        "raw_account_identifiers_used_as_model_inputs": False,
        "target_used_to_construct_history": False,
        "validation_events_update_history": False,
        "test_events_used": False,
    }


def coverage_summary(train_features: pd.DataFrame, validation_features: pd.DataFrame) -> dict[str, Any]:
    def describe(frame: pd.DataFrame) -> dict[str, float | int]:
        return {
            "rows": int(len(frame)),
            "sender_history_coverage": float((frame[HISTORY_FEATURES[0]] > 0).mean()),
            "receiver_history_coverage": float((frame[HISTORY_FEATURES[1]] > 0).mean()),
            "pair_history_coverage": float((frame[HISTORY_FEATURES[2]] > 0).mean()),
            "new_receiver_for_returning_sender_share": float(frame[HISTORY_FEATURES[3]].mean()),
            "maximum_sender_prior_count": int(frame[HISTORY_FEATURES[0]].max()),
            "maximum_receiver_prior_count": int(frame[HISTORY_FEATURES[1]].max()),
            "maximum_pair_prior_count": int(frame[HISTORY_FEATURES[2]].max()),
        }

    return {"training": describe(train_features), "validation": describe(validation_features)}


def comparison_decision(
    *,
    control_average_precision: float,
    candidate_average_precision: float,
    control_top_one_recall: float,
    candidate_top_one_recall: float,
    candidate_stability_passes: bool,
    smoke: bool,
) -> dict[str, Any]:
    ap_change = float(candidate_average_precision - control_average_precision)
    relative_ap_change = float(ap_change / control_average_precision) if control_average_precision else 0.0
    recall_change = float(candidate_top_one_recall - control_top_one_recall)
    if smoke:
        outcome = "not_evaluated_smoke_test"
        reason = "Smoke evidence checks software only and cannot select an account feature set."
        progresses = False
    else:
        progresses = bool(ap_change > 0 and recall_change > 0 and candidate_stability_passes)
        outcome = "retain_account_behaviour_candidate" if progresses else "no_clear_account_behaviour_gain"
        reason = (
            "Average Precision and top-1% recall both improved without a fixed subgroup stability failure."
            if progresses
            else "The candidate did not improve both Average Precision and top-1% recall with stable subgroup evidence."
        )
    return {
        "eligible": not smoke,
        "outcome": outcome,
        "reason": reason,
        "candidate_progresses": progresses,
        "absolute_average_precision_change": ap_change,
        "relative_average_precision_change": relative_ap_change,
        "top_1pct_recall_change": recall_change,
        "candidate_stability_passes": bool(candidate_stability_passes),
        "test_split_evaluated": False,
    }
