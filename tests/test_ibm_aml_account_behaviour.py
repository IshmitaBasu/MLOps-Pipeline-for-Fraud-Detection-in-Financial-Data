"""Safeguards for the IBM AML account-behaviour comparison."""

# %% Imports and fixtures
from __future__ import annotations

import csv
import inspect
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from fraud_detection.datasets.ibm_aml_account_behaviour import (
    HISTORY_FEATURES,
    attach_and_remove_private_keys,
    calculate_account_behaviour_features,
    comparison_decision,
    feature_contract,
)
from fraud_detection.datasets.ibm_aml_baseline import (
    ACCOUNT_COLUMNS,
    CATEGORICAL_FEATURES,
    EXPECTED_SHA256,
    ID_COLUMN,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    TIME_COLUMN,
    build_lightgbm_pipeline,
    prepare_modeling_population,
)
from fraud_detection.datasets.ibm_aml_feasibility import RAW_HEADER


def event_frame(rows: list[tuple[int, str, str, str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            ID_COLUMN: np.arange(1, len(rows) + 1, dtype=np.uint64),
            TIME_COLUMN: pd.to_datetime([row[1] for row in rows]),
            "from_bank": [row[2] for row in rows],
            "from_account": [row[3] for row in rows],
            "to_bank": [row[4] for row in rows],
            "to_account": [row[5] for row in rows],
            TARGET_COLUMN: [row[0] for row in rows],
        }
    )


# %% Point-in-time and privacy boundaries
class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.train = event_frame(
            [
                (0, "2022-09-01 00:00", "B1", "A", "B2", "R1"),
                (1, "2022-09-01 00:01", "B1", "A", "B2", "R2"),
                (0, "2022-09-01 00:01", "B1", "A", "B2", "R2"),
                (0, "2022-09-01 00:01", "B9", "A", "B2", "R2"),
            ]
        )
        self.validation = event_frame(
            [
                (1, "2022-09-01 00:02", "B1", "A", "B2", "R3"),
                (0, "2022-09-01 00:03", "B1", "A", "B2", "R3"),
                (0, "2022-09-01 00:03", "B9", "A", "B2", "R2"),
            ]
        )
        self.validation[ID_COLUMN] += 100

    def test_counts_are_past_only_equal_time_safe_and_bank_qualified(self):
        train_features, validation_features = calculate_account_behaviour_features(self.train, self.validation)
        self.assertEqual(train_features[HISTORY_FEATURES[0]].tolist(), [0, 1, 1, 0])
        self.assertEqual(train_features[HISTORY_FEATURES[2]].tolist(), [0, 0, 0, 0])
        self.assertEqual(validation_features[HISTORY_FEATURES[0]].tolist(), [3, 3, 1])
        self.assertEqual(validation_features[HISTORY_FEATURES[2]].tolist(), [0, 0, 1])
        self.assertEqual(validation_features[HISTORY_FEATURES[3]].tolist(), [1, 1, 0])

    def test_validation_events_never_update_history(self):
        _, validation_features = calculate_account_behaviour_features(self.train, self.validation)
        self.assertEqual(validation_features.loc[0, HISTORY_FEATURES[0]], 3)
        self.assertEqual(validation_features.loc[1, HISTORY_FEATURES[0]], 3)
        self.assertEqual(validation_features.loc[1, HISTORY_FEATURES[2]], 0)

    def test_labels_do_not_construct_history(self):
        first = calculate_account_behaviour_features(self.train, self.validation)
        changed_train = self.train.copy()
        changed_validation = self.validation.copy()
        changed_train[TARGET_COLUMN] = 1 - changed_train[TARGET_COLUMN]
        changed_validation[TARGET_COLUMN] = 1 - changed_validation[TARGET_COLUMN]
        second = calculate_account_behaviour_features(changed_train, changed_validation)
        pd.testing.assert_frame_equal(first[0], second[0])
        pd.testing.assert_frame_equal(first[1], second[1])

    def test_raw_accounts_are_removed_before_modelling(self):
        train_features, validation_features = calculate_account_behaviour_features(self.train, self.validation)
        train, validation = attach_and_remove_private_keys(
            self.train.copy(), self.validation.copy(), train_features, validation_features
        )
        self.assertFalse(set(ACCOUNT_COLUMNS).intersection(train.columns))
        self.assertFalse(set(ACCOUNT_COLUMNS).intersection(validation.columns))
        self.assertTrue(set(HISTORY_FEATURES).issubset(train.columns))

    def test_history_interface_cannot_receive_a_test_frame(self):
        self.assertEqual(set(inspect.signature(calculate_account_behaviour_features).parameters), {"train", "validation"})


# %% Source preparation, model contract and decision rule
class ContractTests(unittest.TestCase):
    def test_population_can_retain_private_keys_only_when_requested(self):
        rows = [
            ["2022/09/01 00:00", "010", "FROM-1", "020", "TO-1", "10", "USD", "10", "USD", "ACH", "0"],
            ["2022/09/01 00:01", "010", "FROM-1", "020", "TO-2", "20", "USD", "20", "USD", "ACH", "1"],
        ]
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "ibm.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(RAW_HEADER)
                writer.writerows(rows)
            population, receipt = prepare_modeling_population(
                path,
                source_sha256=EXPECTED_SHA256,
                row_limit=len(rows),
                retain_account_identifiers=True,
            )
        self.assertTrue(receipt["account_identifiers_retained"])
        self.assertTrue(set(ACCOUNT_COLUMNS).issubset(population.columns))

    def test_candidate_model_uses_counts_but_not_raw_accounts(self):
        contract = feature_contract()
        self.assertFalse(contract["raw_account_identifiers_used_as_model_inputs"])
        self.assertFalse(contract["target_used_to_construct_history"])
        self.assertFalse(contract["validation_events_update_history"])
        pipeline = build_lightgbm_pipeline(
            10.0,
            numeric_features=[*NUMERIC_FEATURES, *HISTORY_FEATURES],
            categorical_features=CATEGORICAL_FEATURES,
        )
        transformers = pipeline.named_steps["preprocessing"].transformers
        selected = {column for _, _, columns in transformers for column in columns}
        self.assertTrue(set(HISTORY_FEATURES).issubset(selected))
        self.assertFalse(set(ACCOUNT_COLUMNS).intersection(selected))

    def test_smoke_and_full_decisions_are_fixed(self):
        smoke = comparison_decision(
            control_average_precision=0.01,
            candidate_average_precision=0.02,
            control_top_one_recall=0.10,
            candidate_top_one_recall=0.20,
            candidate_stability_passes=True,
            smoke=True,
        )
        progress = comparison_decision(
            control_average_precision=0.01,
            candidate_average_precision=0.02,
            control_top_one_recall=0.10,
            candidate_top_one_recall=0.20,
            candidate_stability_passes=True,
            smoke=False,
        )
        no_gain = comparison_decision(
            control_average_precision=0.01,
            candidate_average_precision=0.02,
            control_top_one_recall=0.10,
            candidate_top_one_recall=0.09,
            candidate_stability_passes=True,
            smoke=False,
        )
        self.assertEqual(smoke["outcome"], "not_evaluated_smoke_test")
        self.assertEqual(progress["outcome"], "retain_account_behaviour_candidate")
        self.assertEqual(no_gain["outcome"], "no_clear_account_behaviour_gain")
        self.assertFalse(progress["test_split_evaluated"])


# %% Direct test entry point
if __name__ == "__main__":
    unittest.main()
