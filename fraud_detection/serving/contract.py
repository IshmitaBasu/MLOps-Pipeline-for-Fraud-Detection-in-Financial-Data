"""Dependency-free identity and input contract for the evaluated research service."""

# %% Frozen research-serving contract
from typing import Final

FINAL_RUN_ID: Final = "37b41018f28646598344fbcfe4ea4db6"
CONTRACT_VERSION: Final = "research_serving_v1"
FROZEN_THRESHOLD: Final = 0.5226022799524157
FROZEN_FULL_SPLIT_HASH: Final = "e8f58ca7f8c713df27f977c2661f296ea57a118678daebabd79bc4a39c3e9242"
FEATURE_SET_NAME: Final = "original_v1_plus_fraud_behaviour_features_v2"

MODEL_FEATURES: Final = [
    "transaction_type",
    "merchant_category",
    "location",
    "device_used",
    "payment_channel",
    "amount",
    "time_since_last_transaction",
    "spending_deviation_score",
    "velocity_score",
    "geo_anomaly_score",
    "sender_prior_transaction_count",
    "sender_location_prior_transaction_count",
    "is_new_location_for_returning_sender",
]
