
import unittest

import numpy as np
import pandas as pd

from src.lightgbm_model import (
    FOLDS,
    FINAL_HOLDOUT_START,
    build_feature_row,
    encode_features,
    history_before_target,
    load_data,
    recursive_forecast,
)


class LeakageTests(unittest.TestCase):

    def setUp(self):

        # Deterministic artificial series for feature tests.
        self.values = np.array(
            [
                10 + (i % 7) + i * 0.2
                for i in range(42)
            ],
            dtype=float,
        )

        self.target_index = 30

        self.target_month = pd.Timestamp(
            "2021-07-01"
        )

        self.store = "Store_01"
        self.item = "Item_01"
        self.cluster = 0

    # --------------------------------------------------------
    # Helper: create the feature vector at a forecast origin.
    # --------------------------------------------------------

    def make_safe_features(self, values, target_index):

        history = history_before_target(
            values,
            target_index,
        )

        return build_feature_row(
            store=self.store,
            item=self.item,
            cluster=self.cluster,
            history=history,
            target_month=self.target_month,
        )

    # --------------------------------------------------------
    # Helper: check whether future target mutations change
    # features created at an earlier forecast origin.
    # --------------------------------------------------------

    def features_are_invariant(
        self,
        feature_builder,
        values,
        target_index,
    ):

        original_features = feature_builder(
            values,
            target_index,
        )

        changed_values = values.copy()

        # Deliberately change the target and all future values.
        changed_values[target_index:] += 1000

        changed_features = feature_builder(
            changed_values,
            target_index,
        )

        return original_features == changed_features

    # --------------------------------------------------------
    # Test 1: future changes must not affect historical features.
    # --------------------------------------------------------

    def test_future_target_changes_do_not_change_features(self):

        result = self.features_are_invariant(
            self.make_safe_features,
            self.values,
            self.target_index,
        )

        self.assertTrue(
            result,
            "Future target changes affected earlier features.",
        )

    # --------------------------------------------------------
    # Test 2: demonstrate that the test detects a deliberately
    # leaky feature using the target inside a rolling mean.
    # --------------------------------------------------------

    def test_leaky_rolling_feature_is_detected(self):

        def deliberately_leaky_features(
            values,
            target_index,
        ):

            features = self.make_safe_features(
                values,
                target_index,
            )

            # Incorrect: includes the target's actual value.
            features["unshifted_rolling_mean_3"] = float(
                np.mean(
                    values[target_index - 2:target_index + 1]
                )
            )

            return features

        result = self.features_are_invariant(
            deliberately_leaky_features,
            self.values,
            self.target_index,
        )

        self.assertFalse(
            result,
            "The leakage test failed to detect the deliberately leaky feature.",
        )

    # --------------------------------------------------------
    # Test 3: recursive forecasts must not depend on actual
    # validation targets.
    # --------------------------------------------------------

    def test_recursive_forecast_uses_only_prior_history(self):

        class SimpleTestModel:

            def predict(self, features):

                return (
                    2.0
                    + 0.25 * features["lag_1"].to_numpy()
                )

        original_history = history_before_target(
            self.values,
            self.target_index,
        )

        changed_values = self.values.copy()
        changed_values[self.target_index:] += 1000

        changed_history = history_before_target(
            changed_values,
            self.target_index,
        )

        initial_row = pd.DataFrame([
            build_feature_row(
                store=self.store,
                item=self.item,
                cluster=self.cluster,
                history=original_history,
                target_month=self.target_month,
            )
        ])

        feature_columns = list(
            encode_features(initial_row).columns
        )

        future_months = pd.date_range(
            self.target_month,
            periods=6,
            freq="MS",
        )

        model = SimpleTestModel()

        original_forecast = recursive_forecast(
            model=model,
            feature_columns=feature_columns,
            store=self.store,
            item=self.item,
            cluster=self.cluster,
            history=original_history,
            future_months=future_months,
            target_strategy="level",
        )

        changed_forecast = recursive_forecast(
            model=model,
            feature_columns=feature_columns,
            store=self.store,
            item=self.item,
            cluster=self.cluster,
            history=changed_history,
            future_months=future_months,
            target_strategy="level",
        )

        np.testing.assert_allclose(
            original_forecast,
            changed_forecast,
            err_msg=(
                "Recursive forecasts changed when future actuals changed."
            ),
        )

    # --------------------------------------------------------
    # Test 4: training and validation windows must not overlap.
    # --------------------------------------------------------

    def test_backtest_windows_do_not_overlap(self):

        for fold in FOLDS:

            train_end = pd.Timestamp(
                fold["train_end"]
            )

            validation_months = pd.date_range(
                fold["validation_start"],
                fold["validation_end"],
                freq="MS",
            )

            self.assertEqual(
                len(validation_months),
                6,
            )

            self.assertGreater(
                validation_months.min(),
                train_end,
            )

            self.assertLess(
                validation_months.max(),
                FINAL_HOLDOUT_START,
            )

    # --------------------------------------------------------
    # Test 5: development data loader must exclude final holdout.
    # --------------------------------------------------------

    def test_development_loader_excludes_final_holdout(self):

        data = load_data()

        self.assertLess(
            data["month"].max(),
            FINAL_HOLDOUT_START,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
