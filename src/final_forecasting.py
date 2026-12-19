
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from statsmodels.tsa.holtwinters import ExponentialSmoothing

from interval_calibration import (
    load_prediction_files,
    build_calibration_errors,
    select_calibration_errors,
    empirical_interval,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "processed" / "nilemart_monthly_sales.csv"
)

CLUSTER_PATH = (
    ROOT / "outputs" / "cluster_assignments.csv"
)

OUTPUT_DIR = ROOT / "outputs"

HOLDOUT_RESULTS_PATH = (
    OUTPUT_DIR / "holdout_results.csv"
)

HOLDOUT_METRICS_PATH = (
    OUTPUT_DIR / "holdout_metrics.csv"
)

FUTURE_FORECAST_PATH = (
    OUTPUT_DIR / "forecast_future.csv"
)

SUMMARY_PATH = (
    OUTPUT_DIR / "final_forecasting_summary.json"
)

HOLDOUT_START = pd.Timestamp("2023-07-01")
HOLDOUT_END = pd.Timestamp("2023-12-01")

HOLDOUT_ORIGIN = pd.Timestamp("2023-06-01")

FUTURE_START = pd.Timestamp("2024-01-01")
FUTURE_END = pd.Timestamp("2024-06-01")

FUTURE_ORIGIN = pd.Timestamp("2023-12-01")

HORIZON = 6
SEASONAL_PERIODS = 12
MIN_HW_HISTORY = 24

CHAMPION_NAME = "champion_holt_winters"


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_monthly_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    if not CLUSTER_PATH.exists():
        raise FileNotFoundError(CLUSTER_PATH)

    data = pd.read_csv(
        DATA_PATH,
        parse_dates=["month"],
    )

    clusters = pd.read_csv(
        CLUSTER_PATH
    )

    data["is_active"] = (
        data["is_active"]
        .astype(str)
        .str.lower()
        .map({
            "true": True,
            "false": False,
        })
    )

    if data["is_active"].isna().any():
        raise ValueError(
            "Invalid is_active values."
        )

    data["units"] = pd.to_numeric(
        data["units"],
        errors="coerce",
    )

    data = data.merge(
        clusters[
            ["store", "item", "cluster"]
        ],
        on=["store", "item"],
        how="left",
        validate="many_to_one",
    )

    if data["cluster"].isna().any():
        raise ValueError(
            "Some series have no cluster assignment."
        )

    if data.duplicated(
        ["store", "item", "month"]
    ).any():
        raise ValueError(
            "Duplicate monthly observations found."
        )

    if (
        data.loc[data["is_active"], "units"].isna()
    ).any():
        raise ValueError(
            "Active monthly observations contain missing demand."
        )

    if (
        data.loc[data["is_active"], "units"] < 0
    ).any():
        raise ValueError(
            "Negative demand found."
        )

    return data.sort_values(
        ["store", "item", "month"]
    )


# ============================================================
# 3. FORECASTING METHODS
# ============================================================

def naive_forecast(history):

    values = np.asarray(
        history,
        dtype=float,
    )

    if len(values) == 0:
        raise ValueError(
            "Cannot forecast an empty history."
        )

    return np.repeat(
        max(float(values[-1]), 0.0),
        HORIZON,
    )


def seasonal_naive_forecast(history):

    values = np.asarray(
        history,
        dtype=float,
    )

    if len(values) < SEASONAL_PERIODS:
        raise ValueError(
            "Seasonal naive requires at least 12 observations."
        )

    forecast = values[
        -SEASONAL_PERIODS:
    ][:HORIZON]

    if len(forecast) != HORIZON:
        raise ValueError(
            "Seasonal naive returned an invalid horizon."
        )

    return np.maximum(
        forecast,
        0.0,
    )


def fit_holt_winters(history):

    values = np.asarray(
        history,
        dtype=float,
    )

    if len(values) < MIN_HW_HISTORY:
        raise ValueError(
            "Insufficient history for Holt-Winters."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite values in training history."
        )

    model = ExponentialSmoothing(
        values,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=SEASONAL_PERIODS,
        initialization_method="estimated",
    )

    fitted = model.fit(
        optimized=True,
        use_brute=True,
    )

    forecast = np.asarray(
        fitted.forecast(HORIZON),
        dtype=float,
    )

    if len(forecast) != HORIZON:
        raise ValueError(
            "Holt-Winters returned an invalid forecast length."
        )

    if not np.isfinite(forecast).all():
        raise ValueError(
            "Holt-Winters returned non-finite forecasts."
        )

    return np.maximum(
        forecast,
        0.0,
    )


# ============================================================
# 4. CHAMPION FORECAST POLICY
# ============================================================

def champion_forecast(history):
    """
    Selected forecasting policy:

    >= 24 months:
        Additive Holt-Winters.

    12 to 23 months:
        Seasonal-naive fallback.

    < 12 months:
        Naive fallback.

    Model fitting failure:
        Use the appropriate fallback.
    """

    values = np.asarray(
        history,
        dtype=float,
    )

    history_length = len(values)

    if history_length == 0:
        raise ValueError(
            "Cannot forecast a series with no history."
        )

    if history_length < SEASONAL_PERIODS:

        return (
            naive_forecast(values),
            "naive_fallback",
            "naive",
            "Less than 12 months of history",
        )

    if history_length < MIN_HW_HISTORY:

        return (
            seasonal_naive_forecast(values),
            "seasonal_naive_fallback",
            "seasonal_naive",
            "Between 12 and 23 months of history",
        )

    try:

        forecast = fit_holt_winters(
            values
        )

        return (
            forecast,
            "holt_winters",
            "holt_winters",
            "Holt-Winters fitted successfully",
        )

    except Exception as error:

        warnings.warn(
            f"Holt-Winters fitting failed: {error}"
        )

        try:

            forecast = seasonal_naive_forecast(
                values
            )

            return (
                forecast,
                "seasonal_naive_fallback",
                "seasonal_naive",
                f"Model fitting failed: {type(error).__name__}",
            )

        except Exception:

            forecast = naive_forecast(
                values
            )

            return (
                forecast,
                "naive_fallback",
                "naive",
                f"Model and seasonal fallback failed: {type(error).__name__}",
            )


# ============================================================
# 5. CALIBRATION HELPERS
# ============================================================

def create_interval(
    forecast,
    calibration,
    calibration_method,
    cluster,
    horizon,
):
    """
    Use all completed development folds for final
    holdout and future forecast interval calibration.

    No holdout-period actual values enter calibration.
    """

    errors, pooling_level, calibration_n, folds = (
        select_calibration_errors(
            calibration=calibration,
            method=calibration_method,
            cluster=int(cluster),
            horizon=int(horizon),
            current_fold=None,
        )
    )

    if errors is None:
        raise ValueError(
            "Insufficient development residuals for "
            f"{calibration_method}, cluster {cluster}, "
            f"horizon {horizon}. Available samples: {calibration_n}"
        )

    lower, upper, q_lower, q_upper = (
        empirical_interval(
            forecast=float(forecast),
            errors=errors,
        )
    )

    if lower > upper:
        raise AssertionError(
            "Invalid prediction interval."
        )

    return {
        "lower_80": float(lower),
        "upper_80": float(upper),
        "interval_width": float(upper - lower),
        "calibration_method": calibration_method,
        "pooling_level": pooling_level,
        "calibration_n": int(calibration_n),
        "calibration_folds": ",".join(
            map(str, folds)
        ),
        "error_q10": float(q_lower),
        "error_q90": float(q_upper),
    }


# ============================================================
# 6. METRICS
# ============================================================

def calculate_metrics(actual, forecast):

    actual = np.asarray(
        actual,
        dtype=float,
    )

    forecast = np.asarray(
        forecast,
        dtype=float,
    )

    errors = forecast - actual

    denominator = (
        np.abs(actual) + np.abs(forecast)
    )

    smape_values = np.divide(
        2 * np.abs(errors),
        denominator,
        out=np.zeros_like(errors),
        where=denominator != 0,
    )

    return {
        "mae": float(
            np.mean(np.abs(errors))
        ),
        "smape": float(
            np.mean(smape_values) * 100
        ),
        "bias": float(
            np.mean(errors)
        ),
    }


# ============================================================
# 7. BUILD ONE SERIES' HOLDOUT FORECASTS
# ============================================================

def forecast_holdout_series(
    group,
    calibration,
):

    store = group["store"].iloc[0]
    item = group["item"].iloc[0]
    cluster = int(group["cluster"].iloc[0])

    group = group.sort_values(
        "month"
    )

    training = group[
        (group["month"] <= HOLDOUT_ORIGIN)
        & group["is_active"]
        & group["units"].notna()
    ]

    validation = group[
        (group["month"] >= HOLDOUT_START)
        & (group["month"] <= HOLDOUT_END)
        & group["is_active"]
        & group["units"].notna()
    ].sort_values(
        "month"
    )

    expected_months = pd.date_range(
        HOLDOUT_START,
        HOLDOUT_END,
        freq="MS",
    )

    if len(validation) != HORIZON:
        raise ValueError(
            f"Incomplete holdout for {store}, {item}."
        )

    if not validation["month"].reset_index(
        drop=True
    ).equals(
        pd.Series(expected_months, name="month")
    ):
        raise ValueError(
            f"Incorrect holdout month sequence for {store}, {item}."
        )

    history = training[
        "units"
    ].astype(float).to_numpy()

    if len(history) == 0:
        raise ValueError(
            f"No training history for {store}, {item}."
        )

    # Champion forecast.
    (
        champion_values,
        champion_variant,
        champion_calibration_method,
        champion_reason,
    ) = champion_forecast(history)

    # Seasonal-naive comparison.
    if len(history) >= SEASONAL_PERIODS:

        baseline_values = seasonal_naive_forecast(
            history
        )

        baseline_variant = "seasonal_naive"
        baseline_calibration_method = "seasonal_naive"

    else:

        baseline_values = naive_forecast(
            history
        )

        baseline_variant = "naive_fallback"
        baseline_calibration_method = "naive"

    actual = validation[
        "units"
    ].astype(float).to_numpy()

    output = []

    forecast_methods = [
        {
            "method": CHAMPION_NAME,
            "values": champion_values,
            "method_used": champion_variant,
            "calibration_method": champion_calibration_method,
            "selection_reason": champion_reason,
        },
        {
            "method": "seasonal_naive",
            "values": baseline_values,
            "method_used": baseline_variant,
            "calibration_method": baseline_calibration_method,
            "selection_reason": "Development benchmark",
        },
    ]

    for method_info in forecast_methods:

        for index, (
            month,
            actual_value,
            forecast_value,
        ) in enumerate(
            zip(
                expected_months,
                actual,
                method_info["values"],
            ),
            start=1,
        ):

            interval = create_interval(
                forecast=forecast_value,
                calibration=calibration,
                calibration_method=method_info["calibration_method"],
                cluster=cluster,
                horizon=index,
            )

            lower = interval["lower_80"]
            upper = interval["upper_80"]

            output.append({
                "store": store,
                "item": item,
                "cluster": cluster,
                "method": method_info["method"],
                "method_used": method_info["method_used"],
                "selection_reason": method_info["selection_reason"],
                "forecast_origin": HOLDOUT_ORIGIN,
                "month": month,
                "horizon": index,
                "history_months": len(history),
                "short_history_flag": (
                    len(history) < MIN_HW_HISTORY
                ),
                "limited_history_flag": (
                    len(history) < MIN_HW_HISTORY
                ),
                "actual": float(actual_value),
                "forecast": float(forecast_value),
                **interval,
                "covered": bool(
                    lower <= actual_value <= upper
                ),
            })

    return output


# ============================================================
# 8. BUILD HOLDOUT METRICS
# ============================================================

def build_holdout_metrics(results):

    records = []

    for keys, group in results.groupby(
        ["method", "store", "item", "cluster"],
        sort=True,
    ):

        method, store, item, cluster = keys

        metric_values = calculate_metrics(
            group["actual"],
            group["forecast"],
        )

        records.append({
            "method": method,
            "store": store,
            "item": item,
            "cluster": cluster,
            "history_months": int(
                group["history_months"].iloc[0]
            ),
            "method_used": group[
                "method_used"
            ].iloc[0],
            "short_history_flag": bool(
                group["short_history_flag"].iloc[0]
            ),
            **metric_values,
            "coverage_pct": float(
                group["covered"].mean() * 100
            ),
            "mean_interval_width": float(
                group["interval_width"].mean()
            ),
        })

    metrics = pd.DataFrame(
        records
    )

    baseline = metrics[
        metrics["method"] == "seasonal_naive"
    ][
        ["store", "item", "mae"]
    ].rename(
        columns={
            "mae": "seasonal_naive_mae"
        }
    )

    metrics = metrics.merge(
        baseline,
        on=["store", "item"],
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
# 9. GENERATE HOLDOUT RESULTS
# ============================================================

def generate_holdout(
    data,
    calibration,
):

    print("\n" + "=" * 75)
    print("FINAL HOLDOUT: JULY-DECEMBER 2023")
    print("=" * 75)

    development = data[
        data["month"] <= HOLDOUT_END
    ].copy()

    all_records = []

    series_count = 0

    for (store, item), group in development.groupby(
        ["store", "item"],
        sort=True,
    ):

        records = forecast_holdout_series(
            group=group,
            calibration=calibration,
        )

        all_records.extend(records)

        series_count += 1

    results = pd.DataFrame(
        all_records
    )

    if series_count != 30:
        raise AssertionError(
            f"Expected 30 series, generated {series_count}."
        )

    expected_rows = 30 * HORIZON * 2

    if len(results) != expected_rows:
        raise AssertionError(
            f"Expected {expected_rows} holdout rows; "
            f"generated {len(results)}."
        )

    if (
        results["month"] < HOLDOUT_START
    ).any() or (
        results["month"] > HOLDOUT_END
    ).any():

        raise AssertionError(
            "Holdout predictions contain dates outside the holdout."
        )

    if (
        results["forecast_origin"] != HOLDOUT_ORIGIN
    ).any():

        raise AssertionError(
            "Incorrect holdout forecast origin."
        )

    results = results.sort_values(
        ["store", "item", "method", "month"]
    ).reset_index(drop=True)

    metrics = build_holdout_metrics(
        results
    )

    results.to_csv(
        HOLDOUT_RESULTS_PATH,
        index=False,
    )

    metrics.to_csv(
        HOLDOUT_METRICS_PATH,
        index=False,
    )

    print("\nHOLDOUT PERFORMANCE BY CLUSTER")

    summary = metrics.groupby(
        ["cluster", "method"]
    ).agg(
        series_count=("item", "size"),
        mean_mae=("mae", "mean"),
        mean_smape=("smape", "mean"),
        mean_bias=("bias", "mean"),
        mean_coverage_pct=("coverage_pct", "mean"),
        mean_interval_width=("mean_interval_width", "mean"),
        mean_mae_ratio=("mae_ratio_to_seasonal_naive", "mean"),
    )

    print(
        summary.round(3).to_string()
    )

    print("\nOVERALL HOLDOUT PERFORMANCE")

    overall = metrics.groupby(
        "method"
    ).agg(
        series_count=("item", "size"),
        mean_mae=("mae", "mean"),
        mean_smape=("smape", "mean"),
        mean_bias=("bias", "mean"),
        mean_coverage_pct=("coverage_pct", "mean"),
        mean_interval_width=("mean_interval_width", "mean"),
    )

    print(
        overall.round(3).to_string()
    )

    return results, metrics


# ============================================================
# 10. GENERATE FUTURE FORECASTS
# ============================================================

def generate_future_forecasts(
    data,
    calibration,
):

    print("\n" + "=" * 75)
    print("FUTURE FORECAST: JANUARY-JUNE 2024")
    print("=" * 75)

    future_months = pd.date_range(
        FUTURE_START,
        FUTURE_END,
        freq="MS",
    )

    if len(future_months) != HORIZON:
        raise AssertionError(
            "Future forecast horizon is not six months."
        )

    historical = data[
        data["month"] <= FUTURE_ORIGIN
    ].copy()

    records = []

    series_count = 0

    for (store, item), group in historical.groupby(
        ["store", "item"],
        sort=True,
    ):

        group = group.sort_values(
            "month"
        )

        cluster = int(
            group["cluster"].iloc[0]
        )

        training = group[
            group["is_active"]
            & group["units"].notna()
            & (group["month"] <= FUTURE_ORIGIN)
        ]

        if training.empty:
            raise ValueError(
                f"No historical data for {store}, {item}."
            )

        history = training[
            "units"
        ].astype(float).to_numpy()

        (
            forecasts,
            method_used,
            calibration_method,
            reason,
        ) = champion_forecast(history)

        if len(forecasts) != HORIZON:
            raise AssertionError(
                "Future forecast has an invalid horizon."
            )

        for horizon, (
            month,
            forecast_value,
        ) in enumerate(
            zip(
                future_months,
                forecasts,
            ),
            start=1,
        ):

            interval = create_interval(
                forecast=forecast_value,
                calibration=calibration,
                calibration_method=calibration_method,
                cluster=cluster,
                horizon=horizon,
            )

            records.append({
                "store": store,
                "item": item,
                "cluster": cluster,
                "method": CHAMPION_NAME,
                "method_used": method_used,
                "fallback_reason": reason,
                "forecast_origin": FUTURE_ORIGIN,
                "month": month,
                "horizon": horizon,
                "history_months": len(history),
                "short_history_flag": (
                    len(history) < MIN_HW_HISTORY
                ),
                "limited_history_flag": (
                    len(history) < MIN_HW_HISTORY
                ),
                "forecast": float(forecast_value),
                **interval,
            })

        series_count += 1

    future = pd.DataFrame(
        records
    )

    if series_count != 30:
        raise AssertionError(
            f"Expected 30 future series, got {series_count}."
        )

    expected_rows = 30 * HORIZON

    if len(future) != expected_rows:
        raise AssertionError(
            f"Expected {expected_rows} future forecasts, "
            f"got {len(future)}."
        )

    if (
        future["month"] < FUTURE_START
    ).any() or (
        future["month"] > FUTURE_END
    ).any():

        raise AssertionError(
            "Future forecast contains an unexpected month."
        )

    if future["forecast"].isna().any():
        raise AssertionError(
            "Missing future forecast values."
        )

    if (
        future["forecast"] < 0
    ).any():
        raise AssertionError(
            "Negative future forecasts found."
        )

    if (
        future["lower_80"] > future["forecast"]
    ).any() or (
        future["forecast"] > future["upper_80"]
    ).any():

        raise AssertionError(
            "Invalid future prediction interval."
        )

    future = future.sort_values(
        ["store", "item", "month"]
    ).reset_index(drop=True)

    future.to_csv(
        FUTURE_FORECAST_PATH,
        index=False,
    )

    print("\nFUTURE FORECAST MODEL USAGE")

    usage = future.groupby(
        ["cluster", "method_used"]
    ).size().rename(
        "forecast_rows"
    )

    print(
        usage.to_string()
    )

    print("\nFUTURE FORECAST SAMPLE")

    print(
        future.head(12)[
            [
                "store",
                "item",
                "month",
                "forecast",
                "lower_80",
                "upper_80",
                "history_months",
                "method_used",
            ]
        ].round(2).to_string(index=False)
    )

    return future


# ============================================================
# 11. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load monthly demand and clusters.
    # --------------------------------------------------------

    data = load_monthly_data()

    # --------------------------------------------------------
    # Rebuild calibration only from development OOF errors.
    # No holdout or future actual values enter calibration.
    # --------------------------------------------------------

    prediction_frames = load_prediction_files()

    calibration = build_calibration_errors(
        prediction_frames
    )

    if calibration["fold"].max() != 3:
        raise AssertionError(
            "Expected development calibration folds 1, 2 and 3."
        )

    print("DEVELOPMENT CALIBRATION RESIDUALS")
    print(
        calibration.groupby(
            "calibration_method"
        ).size().to_string()
    )

    # --------------------------------------------------------
    # Final holdout evaluation.
    # Forecasts are made using data only through June 2023.
    # Actuals are used only for evaluation.
    # --------------------------------------------------------

    holdout_results, holdout_metrics = generate_holdout(
        data=data,
        calibration=calibration,
    )

    # --------------------------------------------------------
    # Refit the selected policy on all available observations
    # through December 2023 and forecast January-June 2024.
    # --------------------------------------------------------

    future = generate_future_forecasts(
        data=data,
        calibration=calibration,
    )

    # --------------------------------------------------------
    # Save final summary.
    # --------------------------------------------------------

    summary = {
        "champion": CHAMPION_NAME,
        "champion_policy": {
            "minimum_history_for_holt_winters": MIN_HW_HISTORY,
            "holt_winters": (
                "Additive trend, additive seasonality, "
                "damped trend, seasonal period 12."
            ),
            "history_12_to_23_months": (
                "Seasonal-naive fallback."
            ),
            "history_below_12_months": (
                "Naive fallback."
            ),
            "model_fit_failure": (
                "Use seasonal-naive fallback when possible; "
                "otherwise naive fallback."
            ),
        },
        "selection_basis": (
            "Development backtest only. Holt-Winters outperformed "
            "seasonal naive across all three folds in both clusters."
        ),
        "holdout": {
            "forecast_origin": "2023-06-01",
            "start": str(HOLDOUT_START.date()),
            "end": str(HOLDOUT_END.date()),
            "forecast_rows": int(len(holdout_results)),
            "metric_rows": int(len(holdout_metrics)),
            "methods": [
                CHAMPION_NAME,
                "seasonal_naive",
            ],
            "actuals_used_for_model_fitting": False,
        },
        "future": {
            "forecast_origin": "2023-12-01",
            "start": str(FUTURE_START.date()),
            "end": str(FUTURE_END.date()),
            "forecast_rows": int(len(future)),
            "series_count": int(
                future[["store", "item"]]
                .drop_duplicates()
                .shape[0]
            ),
        },
        "interval_calibration": {
            "level": 0.80,
            "method": (
                "Empirical out-of-fold residual quantiles."
            ),
            "calibration_folds": [
                1,
                2,
                3,
            ],
            "holdout_actuals_used_for_calibration": False,
            "future_actuals_used": False,
        },
        "files": {
            "holdout_results": str(
                HOLDOUT_RESULTS_PATH.relative_to(ROOT)
            ),
            "holdout_metrics": str(
                HOLDOUT_METRICS_PATH.relative_to(ROOT)
            ),
            "future_forecast": str(
                FUTURE_FORECAST_PATH.relative_to(ROOT)
            ),
        },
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

    print("\n" + "=" * 75)
    print("FINAL FORECASTING COMPLETED")
    print("=" * 75)

    print("Holdout results:", HOLDOUT_RESULTS_PATH)
    print("Holdout metrics:", HOLDOUT_METRICS_PATH)
    print("Future forecast:", FUTURE_FORECAST_PATH)
    print("Summary:", SUMMARY_PATH)


if __name__ == "__main__":
    main()
