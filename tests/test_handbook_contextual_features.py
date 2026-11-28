from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from fraud_detection.datasets.handbook_simulated import contextual_modelling_frame


def test_contextual_features_use_only_strictly_earlier_transactions() -> None:
    data = pd.DataFrame(
        {
            "TRANSACTION_ID": [1, 2, 3, 4],
            "TX_DATETIME": pd.to_datetime(["2018-04-01 00:00", "2018-04-01 00:00", "2018-04-01 12:00", "2018-04-02 00:00"]),
            "CUSTOMER_ID": [10, 10, 10, 20],
            "TERMINAL_ID": [50, 50, 50, 50],
            "TX_AMOUNT": [10.0, 30.0, 50.0, 100.0],
            "TX_TIME_DAYS": [0, 0, 0, 1],
            "TX_FRAUD": [0, 0, 1, 0],
            "TX_FRAUD_SCENARIO": [0, 0, 1, 0],
        }
    )

    result = contextual_modelling_frame(data).set_index("TRANSACTION_ID")

    # Equal-timestamp transactions cannot use one another or themselves.
    assert result.loc[1, "customer_prior_tx_1d"] == 0
    assert result.loc[2, "customer_prior_tx_1d"] == 0
    assert result.loc[1, "customer_prior_avg_amount_1d"] == 0
    # The noon transaction sees both earlier customer/terminal events.
    assert result.loc[3, "customer_prior_tx_1d"] == 2
    assert result.loc[3, "customer_prior_avg_amount_1d"] == 20
    assert result.loc[3, "terminal_prior_tx_1d"] == 2
    # A future event is not used for any earlier row.
    assert result.loc[3, "terminal_prior_tx_30d"] == 2
