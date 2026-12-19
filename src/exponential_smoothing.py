
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from statsmodels.tsa.holtwinters import ExponentialSmoothing


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "nilemart_monthly_sales.csv"
CLUSTER_PATH = ROOT / "outputs" / "cluster_assignments.csv"

OUTPUT_DIR = ROOT / "outputs"

PREDICTIONS_PATH = OUTPUT_DIR / "holt_winters_predictions.csv"
METRICS_PATH = OUTPUT_DIR / "holt_winters_metrics.csv"
SUMMARY_PATH = OUTPUT_DIR / "holt_winters_summary.json"

HORIZON = 6
SEASONAL_PERIODS = 12
MIN_HW_HISTORY = 24

FINAL_HOLDOUT_START = pd.Timestamp("2023-07-01")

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


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data():

    data = pd.read_csv(
        DATA_PATH,
        parse_dates=["month"],
    )

    clusters = pd.read_csv(CLUSTER_PATH)

    data["is_active"] = (
        data["is_active"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
    )

    data["units"] = pd.to_numeric(
        data["units"],
        errors="coerce",
    )

    data = data[
        data["month"] < FINAL_HOLDOUT_START
    ].copy()

    data = data.merge(
        clusters[["store", "item", "cluster"]],
        on=["store", "item"],
        how="left",
        validate="many_to_one",
    )

    if data["cluster"].isna().any():
        raise ValueError("Missing cluster assignment.")

    if data.duplicated(
        ["store", "item", "month"]
    ).any():
        raise ValueError("Duplicate monthly observations.")

    return data.sort_values(
        ["store", "item", "month"]
    )


# ============================================================
# 3. FORECASTING METHODS
# ============================================================

def naive_forecast(history):

    return np.repeat(
        float(history[-1]),
        HORIZON,
    )


def seasonal_naive_forecast(history):

    if len(history) < SEASONAL_PERIODS:
        raise ValueError(
            "Seasonal naive requires at least 12 observations."
        )

    forecast = history[-SEASONAL_PERIODS:][
        :HORIZON
    ]

    if len(forecast) != HORIZON:
        raise ValueError(
            "Invalid seasonal naive forecast length."
        )

    return forecast.astype(float)


def holt_winters_forecast(history):

    if len(history) < MIN_HW_HISTORY:
        raise ValueError(
            "Insufficient history for Holt-Winters."
        )

    if not np.isfinite(history).all():
        raise ValueError(
            "Training history contains non-finite values."
        )

    model = ExponentialSmoothing(
        history,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=SEASONAL_PERIODS,
        initialization_method="estimated",
    )

    fitted_model = model.fit(
        optimized=True,
        use_brute=True,
    )

    forecast = np.asarray(
        fitted_model.forecast(HORIZON),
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

    return np.maximum(forecast, 0.0)


def generate_forecast(history):

    history_length = len(history)

    if history_length < 12:

        return (
            naive_forecast(history),
            "naive_fallback",
            "Less than 12 months of history",
        )

    if history_length < MIN_HW_HISTORY:

        return (
            seasonal_naive_forecast(history),
            "seasonal_naive_fallback",
            "Between 12 and 23 months of history",
        )

    try:

        forecast = holt_winters_forecast(history)

        return (
            forecast,
            "holt_winters",
            "Holt-Winters fitted successfully",
        )

    except Exception as error:

        warnings.warn(
            f"Holt-Winters failed; using fallback. Reason: {error}"
        )

        try:

            forecast = seasonal_naive_forecast(history)

            return (
                forecast,
                "seasonal_naive_fallback",
                f"Model fitting failed: {type(error).__name__}",
            )

        except Exception:

            forecast = naive_forecast(history)

            return (
                forecast,
                "naive_fallback",
                f"Model fitting and seasonal fallback failed: {type(error).__name__}",
            )


# ============================================================
# 4. METRICS
# ============================================================

def calculate_metrics(actual, forecast):

    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)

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
        "mae": float(np.mean(np.abs(errors))),
        "smape": float(np.mean(smape_values) * 100),
        "bias": float(np.mean(errors)),
    }


# ============================================================
# 5. RUN ONE FOLD
# ============================================================

def run_fold(data, config):

    fold = config["fold"]

    train_end = pd.Timestamp(
        config["train_end"]
    )

    validation_start = pd.Timestamp(
        config["validation_start"]
    )

    validation_end = pd.Timestamp(
        config["validation_end"]
    )

    validation_months = pd.date_range(
        validation_start,
        validation_end,
        freq="MS",
    )

    if len(validation_months) != HORIZON:
        raise AssertionError("Invalid validation horizon.")

    if validation_end >= FINAL_HOLDOUT_START:
        raise AssertionError("Validation overlaps final holdout.")

    predictions = []
    series_summary = []

    for (store, item), group in data.groupby(
        ["store", "item"],
        sort=True,
    ):

        group = group.sort_values("month")

        training = group[
            (group["month"] <= train_end)
            & group["is_active"]
            & group["units"].notna()
        ]

        validation = group[
            (group["month"] >= validation_start)
            & (group["month"] <= validation_end)
            & group["is_active"]
            & group["units"].notna()
        ].sort_values("month")

        cluster = int(group["cluster"].iloc[0])

        if training.empty:
            continue

        if len(validation) != HORIZON:
            continue

        if not validation["month"].reset_index(
            drop=True
        ).equals(
            pd.Series(validation_months, name="month")
        ):
            raise AssertionError(
                f"Incomplete validation months: {store}, {item}, fold {fold}"
            )

        if training["month"].max() > train_end:
            raise AssertionError("Training exceeds forecast origin.")

        if validation["month"].min() <= train_end:
            raise AssertionError("Training overlaps validation.")

        history = training["units"].astype(float).to_numpy()

        actual = validation["units"].astype(float).to_numpy()

        forecast, method_used, reason = generate_forecast(
            history
        )

        if len(forecast) != HORIZON:
            raise AssertionError("Invalid forecast horizon.")

        for horizon, (month, actual_value, forecast_value) in enumerate(
            zip(
                validation_months,
                actual,
                forecast,
            ),
            start=1,
        ):

            predictions.append({
                "fold": fold,
                "store": store,
                "item": item,
                "cluster": cluster,
                "method": "holt_winters",
                "method_used": method_used,
                "forecast_origin": train_end,
                "month": month,
                "horizon": horizon,
                "history_months": len(history),
                "short_history_flag": len(history) < MIN_HW_HISTORY,
                "actual": float(actual_value),
                "forecast": float(forecast_value),
            })

        series_summary.append({
            "fold": fold,
            "store": store,
            "item": item,
            "cluster": cluster,
            "history_months": len(history),
            "method_used": method_used,
            "reason": reason,
        })

    return predictions, series_summary


# ============================================================
# 6. BUILD METRICS
# ============================================================

def build_metrics(predictions):

    records = []

    group_columns = [
        "fold",
        "store",
        "item",
        "cluster",
        "method_used",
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
            method_used,
            history_months,
            short_history_flag,
        ) = keys

        result = calculate_metrics(
            group["actual"],
            group["forecast"],
        )

        records.append({
            "fold": fold,
            "store": store,
            "item": item,
            "cluster": cluster,
            "method": "holt_winters",
            "method_used": method_used,
            "history_months": history_months,
            "short_history_flag": short_history_flag,
            **result,
        })

    metrics = pd.DataFrame(records)

    # Merge baseline seasonal-naive metrics for fair comparisons.
    baseline_path = OUTPUT_DIR / "baseline_metrics.csv"

    if baseline_path.exists():

        baseline = pd.read_csv(baseline_path)

        baseline = baseline[
            baseline["method"] == "seasonal_naive"
        ][
            ["fold", "store", "item", "mae"]
        ].rename(
            columns={"mae": "seasonal_naive_mae"}
        )

        metrics = metrics.merge(
            baseline,
            on=["fold", "store", "item"],
            how="left",
            validate="one_to_one",
        )

        metrics["mae_ratio_to_seasonal_naive"] = np.where(
            metrics["seasonal_naive_mae"] > 0,
            metrics["mae"] / metrics["seasonal_naive_mae"],
            np.nan,
        )

    return metrics


# ============================================================
# 7. SUMMARY
# ============================================================

def print_summary(predictions, metrics, series_summary):

    print("\n" + "=" * 70)
    print("HOLT-WINTERS MODEL USAGE")
    print("=" * 70)

    usage = pd.DataFrame(series_summary).groupby(
        ["fold", "method_used"]
    ).size().rename("series_count")

    print(usage.to_string())

    print("\n" + "=" * 70)
    print("HOLT-WINTERS METRICS BY FOLD")
    print("=" * 70)

    summary = metrics.groupby("fold").agg(
        series_count=("item", "size"),
        mean_mae=("mae", "mean"),
        mean_smape=("smape", "mean"),
        mean_bias=("bias", "mean"),
        worst_series_mae=("mae", "max"),
    )

    print(summary.round(3).to_string())

    print("\n" + "=" * 70)
    print("METRICS BY CLUSTER")
    print("=" * 70)

    cluster_summary = metrics.groupby(
        ["fold", "cluster"]
    ).agg(
        series_count=("item", "size"),
        mean_mae=("mae", "mean"),
        mean_smape=("smape", "mean"),
        mean_bias=("bias", "mean"),
    )

    print(cluster_summary.round(3).to_string())

    print("\n" + "=" * 70)
    print("PAIRED COMPARISON AGAINST SEASONAL NAIVE")
    print("=" * 70)

    paired = metrics.dropna(
        subset=["mae_ratio_to_seasonal_naive"]
    )

    if not paired.empty:

        comparison = paired.groupby("fold").agg(
            paired_series=("item", "size"),
            holt_winters_mae=("mae", "mean"),
            seasonal_naive_mae=("seasonal_naive_mae", "mean"),
            mean_mae_ratio=("mae_ratio_to_seasonal_naive", "mean"),
        )

        print(comparison.round(3).to_string())


# ============================================================
# 8. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = load_data()

    all_predictions = []
    all_series_summary = []

    for config in FOLDS:

        print("\n" + "=" * 70)
        print(f"FOLD {config['fold']}")
        print("=" * 70)

        fold_predictions, fold_summary = run_fold(
            data,
            config,
        )

        all_predictions.extend(fold_predictions)
        all_series_summary.extend(fold_summary)

        print(
            "Forecasted series:",
            len(fold_summary),
        )

    predictions = pd.DataFrame(all_predictions)

    if predictions.empty:
        raise ValueError("No forecasts generated.")

    if predictions["month"].max() >= FINAL_HOLDOUT_START:
        raise AssertionError("Holdout leakage detected.")

    if (
        predictions["month"]
        <= predictions["forecast_origin"]
    ).any():
        raise AssertionError("Invalid forecast origin.")

    counts = predictions.groupby(
        ["fold", "store", "item"]
    ).size()

    if not (counts == HORIZON).all():
        raise AssertionError(
            "Some series do not have six forecasts."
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

    summary = {
        "model": "Holt-Winters additive",
        "trend": "additive",
        "damped_trend": True,
        "seasonality": "additive",
        "seasonal_periods": SEASONAL_PERIODS,
        "minimum_history_for_holt_winters": MIN_HW_HISTORY,
        "horizon": HORIZON,
        "final_holdout_used": False,
        "forecast_rows": int(len(predictions)),
        "metric_rows": int(len(metrics)),
        "method_usage": pd.DataFrame(
            all_series_summary
        ).groupby(
            ["fold", "method_used"]
        ).size().rename("count").reset_index().to_dict(
            orient="records"
        ),
        "notes": [
            "Only development data was used.",
            "The final holdout was excluded.",
            "Additive seasonality was used.",
            "The trend was damped.",
            "Forecasts were clipped at zero.",
            "Series with less than 24 observations used a fallback.",
            "Model fitting failures also used a fallback.",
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

    print_summary(
        predictions,
        metrics,
        all_series_summary,
    )

    print("\n" + "=" * 70)
    print("HOLT-WINTERS BACKTEST COMPLETED")
    print("=" * 70)

    print(PREDICTIONS_PATH)
    print(METRICS_PATH)
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()
