"""Generate and prepare the Fraud Detection Handbook simulated dataset.

The simulator parameters and three fraud scenarios reproduce the public
``SimulatedDataset`` notebook (Le Borgne et al., 2022).  The implementation is
kept here so the study has a fixed, executable input contract rather than a
manually downloaded, undocumented CSV.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

DEFAULT_CUSTOMERS: Final = 5_000
DEFAULT_TERMINALS: Final = 10_000
DEFAULT_DAYS: Final = 183
DEFAULT_RADIUS: Final = 5.0
HASH_BUCKETS: Final = 128


def _customer_profiles(n_customers: int) -> pd.DataFrame:
    np.random.seed(0)
    rows = []
    # Draw order intentionally matches the handbook notebook exactly.
    for customer_id in range(n_customers):
        x_customer_id = np.random.uniform(0, 100)
        y_customer_id = np.random.uniform(0, 100)
        mean_amount = np.random.uniform(5, 100)
        rows.append(
            (
                customer_id,
                x_customer_id,
                y_customer_id,
                mean_amount,
                mean_amount / 2,
                np.random.uniform(0, 4),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "CUSTOMER_ID",
            "x_customer_id",
            "y_customer_id",
            "mean_amount",
            "std_amount",
            "mean_nb_tx_per_day",
        ],
    )


def _terminal_profiles(n_terminals: int) -> pd.DataFrame:
    np.random.seed(1)
    rows = [(terminal_id, np.random.uniform(0, 100), np.random.uniform(0, 100)) for terminal_id in range(n_terminals)]
    return pd.DataFrame(rows, columns=["TERMINAL_ID", "x_terminal_id", "y_terminal_id"])


def _available_terminals(customers: pd.DataFrame, terminals: pd.DataFrame, radius: float) -> list[np.ndarray]:
    terminal_xy = terminals[["x_terminal_id", "y_terminal_id"]].to_numpy()
    choices: list[np.ndarray] = []
    for row in customers.itertuples(index=False):
        point = np.array([row.x_customer_id, row.y_customer_id])
        choices.append(np.flatnonzero(np.sqrt(np.square(point - terminal_xy).sum(axis=1)) < radius))
    if any(len(values) == 0 for values in choices):
        raise ValueError("At least one generated customer has no terminal within the configured radius.")
    return choices


def _transactions_for_customer(
    customer_id: int,
    mean_amount: float,
    std_amount: float,
    mean_nb_tx_per_day: float,
    terminals: np.ndarray,
    days: int,
) -> list[tuple[int, int, int, int, float]]:
    random.seed(customer_id)
    np.random.seed(customer_id)
    result: list[tuple[int, int, int, int, float]] = []
    for day in range(days):
        for _ in range(np.random.poisson(mean_nb_tx_per_day)):
            time_of_day = int(np.random.normal(86_400 / 2, 20_000))
            if not 0 < time_of_day < 86_400:
                continue
            amount = float(np.random.normal(mean_amount, std_amount))
            if amount < 0:
                amount = float(np.random.uniform(0, mean_amount * 2))
            result.append(
                (
                    time_of_day + day * 86_400,
                    day,
                    customer_id,
                    int(terminals[random.randrange(len(terminals))]),
                    round(amount, 2),
                )
            )
    return result


def generate_standard_dataset() -> pd.DataFrame:
    """Return the handbook's standard 5k-customer, 10k-terminal, 183-day data."""

    customers = _customer_profiles(DEFAULT_CUSTOMERS)
    terminals = _terminal_profiles(DEFAULT_TERMINALS)
    available = _available_terminals(customers, terminals, DEFAULT_RADIUS)
    records: list[tuple[int, int, int, int, float]] = []
    for position, row in enumerate(customers.itertuples(index=False)):
        records.extend(
            _transactions_for_customer(
                int(row.CUSTOMER_ID),
                float(row.mean_amount),
                float(row.std_amount),
                float(row.mean_nb_tx_per_day),
                available[position],
                DEFAULT_DAYS,
            )
        )
    data = pd.DataFrame(
        records,
        columns=["TX_TIME_SECONDS", "TX_TIME_DAYS", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT"],
    ).sort_values("TX_TIME_SECONDS", kind="mergesort")
    data.insert(0, "TRANSACTION_ID", np.arange(len(data), dtype=np.int64))
    data.insert(1, "TX_DATETIME", pd.to_datetime(data["TX_TIME_SECONDS"], unit="s", origin="2018-04-01"))
    return _add_frauds(data.reset_index(drop=True), customers, terminals)


def _add_frauds(data: pd.DataFrame, customers: pd.DataFrame, terminals: pd.DataFrame) -> pd.DataFrame:
    """Apply the three public, deliberately simple fraud scenarios."""

    data = data.copy()
    data["TX_FRAUD"] = (data.TX_AMOUNT > 220).astype("int8")
    data["TX_FRAUD_SCENARIO"] = np.where(data.TX_FRAUD.eq(1), 1, 0).astype("int8")
    for day in range(int(data.TX_TIME_DAYS.max())):
        compromised = terminals.TERMINAL_ID.sample(n=2, random_state=day).to_numpy()
        mask = data.TX_TIME_DAYS.between(day, day + 27) & data.TERMINAL_ID.isin(compromised)
        data.loc[mask, ["TX_FRAUD", "TX_FRAUD_SCENARIO"]] = (1, 2)
    for day in range(int(data.TX_TIME_DAYS.max())):
        compromised = customers.CUSTOMER_ID.sample(n=3, random_state=day).to_numpy()
        candidates = data.index[data.TX_TIME_DAYS.between(day, day + 13) & data.CUSTOMER_ID.isin(compromised)]
        random.seed(day)
        fraud_indices = random.sample(list(candidates), k=len(candidates) // 3)
        data.loc[fraud_indices, "TX_AMOUNT"] *= 5
        data.loc[fraud_indices, ["TX_FRAUD", "TX_FRAUD_SCENARIO"]] = (1, 3)
    return data


def load_or_generate(path: Path) -> pd.DataFrame:
    """Load a checked local Parquet cache or generate the standard dataset once."""

    if path.exists():
        frame = pd.read_parquet(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = generate_standard_dataset()
        frame.to_parquet(path, index=False)
    required = {
        "TRANSACTION_ID", "TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT", "TX_TIME_DAYS", "TX_FRAUD",
        "TX_FRAUD_SCENARIO",
    }
    if set(frame.columns) < required or len(frame) == 0 or not frame.TX_FRAUD.isin([0, 1]).all():
        raise ValueError("The cached handbook dataset does not satisfy the expected simulator schema.")
    return frame.sort_values(["TX_DATETIME", "TRANSACTION_ID"], kind="mergesort").reset_index(drop=True)


def _strict_prior_count(frame: pd.DataFrame, entity: str) -> pd.Series:
    grouped = frame.groupby([entity, "TX_DATETIME"], sort=False, observed=True).size().rename("at_time")
    prior = grouped.groupby(level=0, sort=False).cumsum() - grouped
    lookup = prior.rename("prior").reset_index()
    return frame.merge(lookup, on=[entity, "TX_DATETIME"], how="left", sort=False)["prior"].astype("int32")


def modelling_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Create only transaction-time and strictly-past, label-free features.

    ``TX_FRAUD_SCENARIO`` is intentionally absent: it exposes the simulator's
    answer and would be target-derived leakage.
    """

    frame = data.sort_values(["TX_DATETIME", "TRANSACTION_ID"], kind="mergesort").reset_index(drop=True).copy()
    frame["event_timestamp"] = pd.to_datetime(frame.TX_DATETIME, utc=True)
    frame["tx_amount"] = frame.TX_AMOUNT.astype("float64")
    frame["hour_of_day"] = frame.TX_DATETIME.dt.hour.astype("int8")
    frame["day_of_week"] = frame.TX_DATETIME.dt.dayofweek.astype("int8")
    for source, target in (("CUSTOMER_ID", "customer_bucket"), ("TERMINAL_ID", "terminal_bucket")):
        hashed = pd.util.hash_pandas_object(frame[source], index=False).to_numpy(dtype="uint64")
        frame[target] = pd.Series(hashed % HASH_BUCKETS, index=frame.index).astype("string")
    frame["customer_prior_tx_count"] = _strict_prior_count(frame, "CUSTOMER_ID")
    frame["terminal_prior_tx_count"] = _strict_prior_count(frame, "TERMINAL_ID")
    frame["is_fraud"] = frame.TX_FRAUD.astype("int8")
    return frame[
        [
            "TRANSACTION_ID", "event_timestamp", "tx_amount", "hour_of_day", "day_of_week", "customer_bucket",
            "terminal_bucket", "customer_prior_tx_count", "terminal_prior_tx_count", "is_fraud",
        ]
    ]
