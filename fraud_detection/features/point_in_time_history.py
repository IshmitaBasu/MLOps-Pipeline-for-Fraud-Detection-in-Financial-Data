"""Reusable point-in-time event-count calculations for behavioural features."""

# %% Imports
from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


# %% Strictly earlier training-event count
def strictly_earlier_training_count(
    events: pd.DataFrame,
    entity_columns: Sequence[str],
    *,
    time_column: str,
    training_indicator: str,
    tie_breaker_columns: Sequence[str] = (),
) -> pd.Series:
    """Count earlier training events for each entity without counting equal-time rows.

    Non-training rows may read the retained training history, but they never update
    it. The returned series follows the input index so callers can attach it safely.
    """

    entity_columns = list(entity_columns)
    required = set(entity_columns) | {time_column, training_indicator} | set(tie_breaker_columns)
    missing = sorted(required.difference(events.columns))
    if missing:
        raise ValueError(f"Missing point-in-time history columns: {missing}")
    if not entity_columns:
        raise ValueError("At least one entity column is required.")
    if not events.index.is_unique:
        raise ValueError("Point-in-time history requires a unique row index.")
    if not events[training_indicator].isin([0, 1, False, True]).all():
        raise ValueError("The training indicator must contain only binary values.")
    if events[time_column].isna().any():
        raise ValueError("Point-in-time history cannot use missing timestamps.")

    sort_columns = [time_column, *tie_breaker_columns]
    ordered = events.sort_values(sort_columns, kind="mergesort")
    entity_cumulative = ordered.groupby(entity_columns, dropna=False, observed=True, sort=False)[
        training_indicator
    ].cumsum()
    same_time_cumulative = ordered.groupby(
        [*entity_columns, time_column], dropna=False, observed=True, sort=False
    )[training_indicator].cumsum()
    counts = (entity_cumulative - same_time_cumulative).astype("int64")
    return counts.reindex(events.index)
