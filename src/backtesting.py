
from pathlib import Path

import json

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "nilemart_monthly_sales.csv"
CLUSTER_PATH = ROOT / "outputs" / "cluster_assignments.csv"

OUTPUT_DIR = ROOT / "outputs"

PREDICTIONS_PATH = OUTPUT_DIR / "baseline_predictions.csv"
METRICS_PATH = OUTPUT_DIR / "baseline_metrics.csv"
SUMMARY_PATH = OUTPUT_DIR / "backtesting_summary.json"
EXCLUSIONS_PATH = OUTPUT_DIR / "backtesting_exclusions.csv"

HORIZON = 6
SHORT_HISTORY_MONTHS = 12

FOLDS = [
    {
        "fold": 1,
        "train_end": "2021-12-01",
        "validation_start": "2022-01-01",
        "validation_end": "2022-06-01",
    },
    {
        "fold": 2,
        "train_end": "2022-06-01",
        "validation_start": "2022-07-01",
        "validation_end": "2022-12-01",
    },
    {
        "fold": 3,
        "train_end": "2022-12-01",
        "validation_start": "2023-01-01",
        "validation_end": "2023-06-01",
    },
]

FINAL_HOLDOUT_START = pd.Timestamp("2023-07-01")


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    if not CLUSTER_PATH.exists():
        raise FileNotFoundError(CLUSTER_PATH)

    data = pd.read_csv(
        DATA_PATH,
        parse_dates=["month"],
    )

    clusters = pd.read_csv(CLUSTER_PATH)

    required_columns = {
        "month",
        "store",
        "item",
        "units",
        "is_active",
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing monthly columns: {sorted(missing)}"
        )

    data["is_active"] = (
        data["is_active"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
    )

    if data["is_active"].isna().any():
        raise ValueError("Invalid values found in is_active.")

    data["units"] = pd.to_numeric(
        data["units"],
        errors="coerce",
    )

    data = data.sort_values(
        ["store", "item", "month"]
    ).reset_index(drop=True)

    if data.duplicated(
        ["store", "item", "month"]
    ).any():
        raise ValueError("Duplicate monthly series observations found.")

    if (data["units"].dropna() < 0).any():
        raise ValueError("Negative monthly demand found.")

    # Ensure the final holdout is not used in this script.
    development = data[
        data["month"] < FINAL_HOLDOUT_START
    ].copy()

    if development["month"].max() != pd.Timestamp("2023-06-01"):
        raise AssertionError(
            "Unexpected development end date."
        )

    cluster_columns = ["store", "item", "cluster"]

    if not set(cluster_columns).issubset(clusters.columns):
        raise ValueError(
            "Cluster assignment file has unexpected columns."
        )

    clusters = clusters[cluster_columns].copy()

    if clusters.duplicated(["store", "item"]).any():
        raise ValueError("Duplicate cluster assignments found.")

    development = development.merge(
        clusters,
        on=["store", "item"],
        how="left",
        validate="many_to_one",
    )

    if development["cluster"].isna().any():
        raise ValueError("Some series have no cluster assignment.")

    print("=" * 70)
    print("BACKTESTING DATA")
    print("=" * 70)

    print(f"Development rows: {len(development):,}")
    print(
        "Series:",
        development.groupby(["store", "item"]).ngroups,
    )
    print("Development end:", development["month"].max().date())
    print("Final holdout excluded from backtesting.")

    return development


# ============================================================
# 3. METRIC FUNCTIONS
# ============================================================

def calculate_metrics(actual, forecast):

    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)

    errors = forecast - actual

    mae = np.mean(np.abs(errors))

    denominator = (
        np.abs(actual) + np.abs(forecast)
    )

    smape_values = np.divide(
        2 * np.abs(errors),
        denominator,
        out=np.zeros_like(errors, dtype=float),
        where=denominator != 0,
    )

    smape = np.mean(smape_values) * 100

    bias = np.mean(errors)

    return {
        "mae": float(mae),
        "smape": float(smape),
        "bias": float(bias),
    }


# ============================================================
# 4. BUILD ONE FOLD
# ============================================================

def run_fold(data, fold_config):

    fold_number = fold_config["fold"]

    train_end = pd.Timestamp(
        fold_config["train_end"]
    )

    validation_start = pd.Timestamp(
        fold_config["validation_start"]
    )

    validation_end = pd.Timestamp(
        fold_config["validation_end"]
    )

    validation_months = pd.date_range(
        start=validation_start,
        end=validation_end,
        freq="MS",
    )

    if len(validation_months) != HORIZON:
        raise AssertionError(
            f"Fold {fold_number} does not contain six validation months."
        )

    if validation_end >= FINAL_HOLDOUT_START:
        raise AssertionError(
            "A validation window overlaps the final holdout."
        )

    print("\n" + "=" * 70)
    print(f"FOLD {fold_number}")
    print("=" * 70)

    print(f"Training end: {train_end.date()}")
    print(f"Validation: {validation_start.date()} to {validation_end.date()}")

    prediction_records = []
    exclusion_records = []

    grouped = data.groupby(
        ["store", "item"],
        sort=True,
    )

    eligible_series = 0
    short_history_series = 0
    seasonal_naive_series = 0

    for (store, item), group in grouped:

        group = group.sort_values("month")

        # Only active observations with actual demand are used.
        training = group[
            (group["month"] <= train_end)
            & (group["is_active"])
            & (group["units"].notna())
        ].copy()

        validation = group[
            (group["month"] >= validation_start)
            & (group["month"] <= validation_end)
            & (group["is_active"])
            & (group["units"].notna())
        ].copy()

        cluster = int(group["cluster"].iloc[0])

        # A series without training history cannot be forecast.
        if training.empty:

            exclusion_records.append({
                "fold": fold_number,
                "store": store,
                "item": item,
                "cluster": cluster,
                "reason": "No historical observations at forecast origin",
            })

            continue

        # Require six complete validation observations.
        validation = validation.sort_values("month")

        if (
            len(validation) != HORIZON
            or not validation["month"].reset_index(drop=True).equals(
                pd.Series(validation_months, name="month")
            )
        ):

            exclusion_records.append({
                "fold": fold_number,
                "store": store,
                "item": item,
                "cluster": cluster,
                "reason": "Incomplete validation window",
            })

            continue

        training = training.sort_values("month")

        history = training["units"].astype(float).to_numpy()

        actual = validation["units"].astype(float).to_numpy()

        # Temporal integrity checks.
        if training["month"].max() > train_end:
            raise AssertionError("Training data exceeds forecast origin.")

        if validation["month"].min() <= train_end:
            raise AssertionError("Training and validation overlap.")

        if len(history) < 1:
            raise AssertionError("Empty training history.")

        eligible_series += 1

        short_history = len(history) < SHORT_HISTORY_MONTHS

        if short_history:
            short_history_series += 1

        # ----------------------------------------------------
        # BASELINE 1: NAIVE
        # ----------------------------------------------------

        naive_forecast = np.repeat(
            history[-1],
            HORIZON,
        )

        # ----------------------------------------------------
        # BASELINE 2: SEASONAL NAIVE
        # ----------------------------------------------------

        seasonal_forecast = None

        if len(history) >= 12:

            seasonal_forecast = history[-12:-12 + HORIZON]

            if len(seasonal_forecast) != HORIZON:
                raise AssertionError(
                    "Seasonal naive forecast has incorrect length."
                )

            seasonal_naive_series += 1

        # ----------------------------------------------------
        # STORE PREDICTIONS
        # ----------------------------------------------------

        forecasts = {
            "naive": naive_forecast,
        }

        if seasonal_forecast is not None:
            forecasts["seasonal_naive"] = seasonal_forecast

        for method, forecast_values in forecasts.items():

            for horizon, (month, actual_value, forecast_value) in enumerate(
                zip(
                    validation_months,
                    actual,
                    forecast_values,
                ),
                start=1,
            ):

                prediction_records.append({
                    "fold": fold_number,
                    "store": store,
                    "item": item,
                    "cluster": cluster,
                    "method": method,
                    "forecast_origin": train_end,
                    "month": month,
                    "horizon": horizon,
                    "history_months": len(history),
                    "short_history_flag": short_history,
                    "actual": actual_value,
                    "forecast": float(forecast_value),
                })

    print(f"Eligible series: {eligible_series}")
    print(f"Short-history series: {short_history_series}")
    print(f"Seasonal-naive eligible series: {seasonal_naive_series}")
    print(f"Excluded series: {len(exclusion_records)}")

    return prediction_records, exclusion_records, {
        "fold": fold_number,
        "train_end": train_end.strftime("%Y-%m-%d"),
        "validation_start": validation_start.strftime("%Y-%m-%d"),
        "validation_end": validation_end.strftime("%Y-%m-%d"),
        "eligible_series": eligible_series,
        "short_history_series": short_history_series,
        "seasonal_naive_series": seasonal_naive_series,
        "excluded_series": len(exclusion_records),
    }


# ============================================================
# 5. CALCULATE METRICS BY SERIES AND FOLD
# ============================================================

def build_metrics(predictions):

    records = []

    group_columns = [
        "fold",
        "store",
        "item",
        "cluster",
        "method",
        "history_months",
        "short_history_flag",
    ]

    for keys, group in predictions.groupby(
        group_columns,
        sort=True,
    ):

        (
            fold,
            store,
            item,
            cluster,
            method,
            history_months,
            short_history_flag,
        ) = keys

        metrics = calculate_metrics(
            group["actual"],
            group["forecast"],
        )

        records.append({
            "fold": fold,
            "store": store,
            "item": item,
            "cluster": cluster,
            "method": method,
            "history_months": history_months,
            "short_history_flag": short_history_flag,
            **metrics,
        })

    metrics = pd.DataFrame(records)

    # Compare each method against seasonal naive for the same series/fold.
    seasonal = metrics[
        metrics["method"] == "seasonal_naive"
    ][
        ["fold", "store", "item", "mae"]
    ].rename(
        columns={"mae": "seasonal_naive_mae"}
    )

    metrics = metrics.merge(
        seasonal,
        on=["fold", "store", "item"],
        how="left",
        validate="many_to_one",
    )

    metrics["mae_ratio_to_seasonal_naive"] = np.where(
        metrics["seasonal_naive_mae"] > 0,
        metrics["mae"] / metrics["seasonal_naive_mae"],
        np.nan,
    )

    return metrics


# ============================================================
# 6. PRINT SUMMARY
# ============================================================

def print_summary(metrics):

    print("\n" + "=" * 70)
    print("BASELINE METRICS BY FOLD AND METHOD")
    print("=" * 70)

    summary = metrics.groupby(
        ["fold", "method"]
    ).agg(
        series_count=("item", "size"),
        mean_mae=("mae", "mean"),
        mean_smape=("smape", "mean"),
        mean_bias=("bias", "mean"),
        mean_mae_ratio=("mae_ratio_to_seasonal_naive", "mean"),
        worst_series_mae=("mae", "max"),
    ).reset_index()

    print(summary.round(3).to_string(index=False))

    print("\n" + "=" * 70)
    print("METRICS BY CLUSTER")
    print("=" * 70)

    cluster_summary = metrics.groupby(
        ["fold", "cluster", "method"]
    ).agg(
        series_count=("item", "size"),
        mean_mae=("mae", "mean"),
        mean_smape=("smape", "mean"),
        mean_bias=("bias", "mean"),
    ).reset_index()

    print(
        cluster_summary.round(3).to_string(index=False)
    )


# ============================================================
# 7. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = load_data()

    all_predictions = []
    all_exclusions = []
    fold_summaries = []

    for fold_config in FOLDS:

        predictions, exclusions, summary = run_fold(
            data,
            fold_config,
        )

        all_predictions.extend(predictions)
        all_exclusions.extend(exclusions)
        fold_summaries.append(summary)

    predictions = pd.DataFrame(all_predictions)
    exclusions = pd.DataFrame(all_exclusions)

    if predictions.empty:
        raise ValueError("No baseline predictions were generated.")

    # Final temporal integrity checks.
    if predictions["month"].max() >= FINAL_HOLDOUT_START:
        raise AssertionError(
            "Final holdout leaked into backtesting predictions."
        )

    if (
        predictions["month"]
        <= predictions["forecast_origin"]
    ).any():
        raise AssertionError(
            "A prediction month is not after its forecast origin."
        )

    # Each series/fold/method should have six predictions.
    prediction_counts = predictions.groupby(
        ["fold", "store", "item", "method"]
    ).size()

    if not (prediction_counts == HORIZON).all():
        raise AssertionError(
            "Some series/fold/method combinations do not have six predictions."
        )

    metrics = build_metrics(predictions)

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    metrics.to_csv(
        METRICS_PATH,
        index=False,
    )

    if not exclusions.empty:
        exclusions.to_csv(
            EXCLUSIONS_PATH,
            index=False,
        )
    else:
        pd.DataFrame(
            columns=["fold", "store", "item", "cluster", "reason"]
        ).to_csv(
            EXCLUSIONS_PATH,
            index=False,
        )

    print_summary(metrics)

    summary = {
        "folds": fold_summaries,
        "horizon_months": HORIZON,
        "short_history_threshold_months": SHORT_HISTORY_MONTHS,
        "final_holdout_start": FINAL_HOLDOUT_START.strftime("%Y-%m-%d"),
        "final_holdout_used": False,
        "prediction_rows": int(len(predictions)),
        "metric_rows": int(len(metrics)),
        "exclusion_rows": int(len(exclusions)),
        "methods": sorted(predictions["method"].unique().tolist()),
        "notes": [
            "All folds use expanding training windows.",
            "Naive forecasts repeat the final observed training value.",
            "Seasonal naive forecasts repeat the corresponding month from the previous year.",
            "Seasonal naive is unavailable when fewer than 12 training observations exist.",
            "Series with no history at the forecast origin are excluded.",
            "Short-history series are flagged.",
            "All forecasts use six months and do not access validation actuals.",
            "The final July-December 2023 holdout is excluded.",
        ],
    }

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 70)
    print("BACKTESTING COMPLETED")
    print("=" * 70)

    print(f"Predictions: {PREDICTIONS_PATH}")
    print(f"Metrics:     {METRICS_PATH}")
    print(f"Exclusions:  {EXCLUSIONS_PATH}")
    print(f"Summary:     {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
