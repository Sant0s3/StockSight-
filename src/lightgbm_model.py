
from pathlib import Path
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "nilemart_monthly_sales.csv"
CLUSTER_PATH = ROOT / "outputs" / "cluster_assignments.csv"

OUTPUT_DIR = ROOT / "outputs"

PREDICTIONS_PATH = OUTPUT_DIR / "lightgbm_predictions.csv"
METRICS_PATH = OUTPUT_DIR / "lightgbm_metrics.csv"
SUMMARY_PATH = OUTPUT_DIR / "lightgbm_summary.json"
IMPORTANCE_PATH = OUTPUT_DIR / "lightgbm_feature_importance.csv"

HORIZON = 6
SEASONAL_PERIOD = 12
MIN_MODEL_HISTORY = 24

FINAL_HOLDOUT_START = pd.Timestamp("2023-07-01")

TARGET_STRATEGIES = [
    "level",
    "yoy_change",
]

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

LAGS = [1, 2, 3, 6, 12]
ROLLING_WINDOWS = [3, 6, 12]

RANDOM_STATE = 42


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
        raise ValueError("Missing cluster assignments.")

    if data.duplicated(
        ["store", "item", "month"]
    ).any():
        raise ValueError("Duplicate monthly observations.")

    return data.sort_values(
        ["store", "item", "month"]
    )


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================
def history_before_target(values, target_index):
    """
    Return observations strictly before the target index.
    """
    if target_index < 0 or target_index > len(values):
        raise IndexError("Invalid target index.")

    return np.asarray(
        values[:target_index],
        dtype=float,
    )
def build_feature_row(
    store,
    item,
    cluster,
    history,
    target_month,
):
    """
    Every demand feature is calculated exclusively
    from observations before target_month.
    """

    values = np.asarray(
        history,
        dtype=float,
    )

    if len(values) < SEASONAL_PERIOD:
        raise ValueError(
            "At least 12 observations are required for features."
        )

    row = {
        "store": store,
        "item": item,
        "cluster": str(int(cluster)),
    }

    # Historical lags.
    for lag in LAGS:

        row[f"lag_{lag}"] = float(
            values[-lag]
        )

    # Shifted rolling features.
    # The current target month is never included.
    for window in ROLLING_WINDOWS:

        recent = values[-window:]

        row[f"rolling_mean_{window}"] = float(
            np.mean(recent)
        )

        row[f"rolling_std_{window}"] = float(
            np.std(recent, ddof=0)
        )

    # Recent intermittent-demand behavior.
    recent_12 = values[-12:]

    row["zero_share_12"] = float(
        np.mean(recent_12 == 0)
    )

    # Calendar features are known in advance.
    month_number = target_month.month

    row["month_sin"] = float(
        np.sin(2 * np.pi * month_number / 12)
    )

    row["month_cos"] = float(
        np.cos(2 * np.pi * month_number / 12)
    )

    row["time_index"] = int(
        (target_month.year - 2019) * 12
        + target_month.month
        - 1
    )

    return row


def encode_features(frame):

    return pd.get_dummies(
        frame,
        columns=["store", "item", "cluster"],
        dtype=float,
    )


# ============================================================
# 4. CREATE SUPERVISED TRAINING DATA
# ============================================================

def build_training_data(
    data,
    train_end,
    target_strategy,
):

    train_end = pd.Timestamp(train_end)

    development = data[
        (data["month"] <= train_end)
        & data["is_active"]
        & data["units"].notna()
    ].copy()

    rows = []
    targets = []

    for (store, item), group in development.groupby(
        ["store", "item"],
        sort=True,
    ):

        group = group.sort_values("month")

        values = group["units"].astype(float).to_numpy()
        months = group["month"].to_numpy()

        cluster = int(
            group["cluster"].iloc[0]
        )

        # The first 12 observations are needed to
        # create lag-12 features and year-over-year targets.
        for index in range(SEASONAL_PERIOD, len(values)):

            history = history_before_target(values, index)

            target_month = pd.Timestamp(
                months[index]
            )

            feature_row = build_feature_row(
                store=store,
                item=item,
                cluster=cluster,
                history=history,
                target_month=target_month,
            )

            if target_strategy == "level":

                target_value = values[index]

            elif target_strategy == "yoy_change":

                # Difference from the same month one year earlier.
                target_value = (
                    values[index]
                    - values[index - SEASONAL_PERIOD]
                )

            else:
                raise ValueError(
                    f"Unknown target strategy: {target_strategy}"
                )

            rows.append(feature_row)
            targets.append(float(target_value))

    if not rows:
        raise ValueError(
            "No supervised training rows were created."
        )

    raw_features = pd.DataFrame(rows)

    X = encode_features(raw_features)

    y = np.asarray(
        targets,
        dtype=float,
    )

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "Training features contain non-finite values."
        )

    if not np.isfinite(y).all():
        raise ValueError(
            "Training targets contain non-finite values."
        )

    return X, y


# ============================================================
# 5. TRAIN LIGHTGBM
# ============================================================

def train_model(X, y):

    model = LGBMRegressor(
        objective="regression",
        n_estimators=300,
        learning_rate=0.03,
        max_depth=5,
        num_leaves=15,
        min_child_samples=10,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_lambda=1.5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )

    model.fit(X, y)

    return model


# ============================================================
# 6. FALLBACK METHODS
# ============================================================

def seasonal_naive_forecast(history):

    values = np.asarray(
        history,
        dtype=float,
    )

    if len(values) < SEASONAL_PERIOD:
        raise ValueError(
            "Insufficient history for seasonal naive."
        )

    return np.maximum(
        values[-SEASONAL_PERIOD:][:HORIZON],
        0,
    )


def naive_forecast(history):

    return np.repeat(
        max(float(history[-1]), 0.0),
        HORIZON,
    )


# ============================================================
# 7. RECURSIVE LIGHTGBM FORECAST
# ============================================================

def recursive_forecast(
    model,
    feature_columns,
    store,
    item,
    cluster,
    history,
    future_months,
    target_strategy,
):

    recursive_history = list(
        np.asarray(history, dtype=float)
    )

    forecasts = []

    for target_month in future_months:

        raw_row = build_feature_row(
            store=store,
            item=item,
            cluster=cluster,
            history=recursive_history,
            target_month=target_month,
        )

        row = pd.DataFrame([raw_row])

        encoded_row = encode_features(row)

        encoded_row = encoded_row.reindex(
            columns=feature_columns,
            fill_value=0,
        )

        prediction = float(
            model.predict(encoded_row)[0]
        )

        if target_strategy == "level":

            forecast_value = prediction

        elif target_strategy == "yoy_change":

            # Reconstruct the demand level from the
            # observed/predicted value 12 months earlier.
            year_ago_value = recursive_history[-12]

            forecast_value = (
                year_ago_value + prediction
            )

        else:
            raise ValueError(
                f"Unknown target strategy: {target_strategy}"
            )

        # Demand cannot be negative.
        forecast_value = max(
            float(forecast_value),
            0.0,
        )

        forecasts.append(forecast_value)

        # Append the prediction, never the actual validation value.
        recursive_history.append(
            forecast_value
        )

    return np.asarray(
        forecasts,
        dtype=float,
    )


# ============================================================
# 8. RUN ONE FOLD
# ============================================================

def run_fold(
    data,
    config,
    target_strategy,
):

    fold = config["fold"]

    train_end = pd.Timestamp(
        config["train_end"]
    )

    validation_months = pd.date_range(
        config["validation_start"],
        config["validation_end"],
        freq="MS",
    )

    if len(validation_months) != HORIZON:
        raise AssertionError(
            "Invalid validation horizon."
        )

    if validation_months.max() >= FINAL_HOLDOUT_START:
        raise AssertionError(
            "Validation overlaps final holdout."
        )

    print(
        f"\nTraining {target_strategy} model for fold {fold}"
    )

    X, y = build_training_data(
        data=data,
        train_end=train_end,
        target_strategy=target_strategy,
    )

    print(
        f"Training rows: {len(X)} | Features: {X.shape[1]}"
    )

    model = train_model(
        X,
        y,
    )

    feature_columns = list(
        X.columns
    )

    predictions = []

    for (store, item), group in data.groupby(
        ["store", "item"],
        sort=True,
    ):

        group = group.sort_values("month")

        cluster = int(
            group["cluster"].iloc[0]
        )

        training = group[
            (group["month"] <= train_end)
            & group["is_active"]
            & group["units"].notna()
        ]

        validation = group[
            group["month"].isin(validation_months)
            & group["is_active"]
            & group["units"].notna()
        ].sort_values("month")

        if training.empty:
            # This happens for Item_06 before launch.
            continue

        if len(validation) != HORIZON:
            continue

        if not validation["month"].reset_index(
            drop=True
        ).equals(
            pd.Series(validation_months, name="month")
        ):
            raise AssertionError(
                f"Incomplete validation: {store}, {item}, fold {fold}"
            )

        history = training["units"].astype(float).to_numpy()

        if len(history) < MIN_MODEL_HISTORY:

            if len(history) >= SEASONAL_PERIOD:

                forecast = seasonal_naive_forecast(
                    history
                )

                method_used = "seasonal_naive_fallback"

            else:

                forecast = naive_forecast(
                    history
                )

                method_used = "naive_fallback"

        else:

            forecast = recursive_forecast(
                model=model,
                feature_columns=feature_columns,
                store=store,
                item=item,
                cluster=cluster,
                history=history,
                future_months=validation_months,
                target_strategy=target_strategy,
            )

            method_used = "lightgbm"

        actual = validation["units"].astype(float).to_numpy()

        if len(forecast) != HORIZON:
            raise AssertionError(
                "Invalid forecast length."
            )

        for horizon, month, actual_value, forecast_value in zip(
            range(1, HORIZON + 1),
            validation_months,
            actual,
            forecast,
        ):

            predictions.append({
                "fold": fold,
                "store": store,
                "item": item,
                "cluster": cluster,
                "target_strategy": target_strategy,
                "method": f"lightgbm_{target_strategy}",
                "method_used": method_used,
                "forecast_origin": train_end,
                "month": month,
                "horizon": horizon,
                "history_months": len(history),
                "short_history_flag": len(history) < MIN_MODEL_HISTORY,
                "actual": float(actual_value),
                "forecast": float(forecast_value),
            })

    return predictions, model, len(X)


# ============================================================
# 9. METRICS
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
        "absolute_bias": float(
            abs(np.mean(errors))
        ),
    }


def build_metrics(predictions):

    records = []

    group_columns = [
        "fold",
        "store",
        "item",
        "cluster",
        "target_strategy",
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
            target_strategy,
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
            "target_strategy": target_strategy,
            "method": f"lightgbm_{target_strategy}",
            "method_used": method_used,
            "history_months": history_months,
            "short_history_flag": short_history_flag,
            **result,
        })

    metrics = pd.DataFrame(records)

    # Attach seasonal-naive errors for matched-series comparison.
    baseline_path = OUTPUT_DIR / "baseline_metrics.csv"

    if baseline_path.exists():

        baseline = pd.read_csv(
            baseline_path
        )

        baseline = baseline[
            baseline["method"] == "seasonal_naive"
        ][
            ["fold", "store", "item", "mae"]
        ].rename(
            columns={
                "mae": "seasonal_naive_mae"
            }
        )

        metrics = metrics.merge(
            baseline,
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
# 10. SUMMARY
# ============================================================

def print_summary(
    predictions,
    metrics,
    training_counts,
):

    print("\n" + "=" * 70)
    print("LIGHTGBM PERFORMANCE BY FOLD AND TARGET STRATEGY")
    print("=" * 70)

    overall = metrics.groupby(
        ["fold", "target_strategy"]
    ).agg(
        series_count=("item", "size"),
        mean_mae=("mae", "mean"),
        mean_smape=("smape", "mean"),
        mean_bias=("bias", "mean"),
        mean_absolute_bias=("absolute_bias", "mean"),
    )

    print(
        overall.round(3).to_string()
    )

    print("\n" + "=" * 70)
    print("LIGHTGBM PERFORMANCE BY CLUSTER")
    print("=" * 70)

    by_cluster = metrics.groupby(
        ["fold", "cluster", "target_strategy"]
    ).agg(
        series_count=("item", "size"),
        mean_mae=("mae", "mean"),
        mean_smape=("smape", "mean"),
        mean_bias=("bias", "mean"),
    )

    print(
        by_cluster.round(3).to_string()
    )

    print("\n" + "=" * 70)
    print("PAIRED COMPARISON AGAINST SEASONAL NAIVE")
    print("=" * 70)

    paired = metrics.dropna(
        subset=["seasonal_naive_mae"]
    )

    comparison = paired.groupby(
        ["fold", "target_strategy"]
    ).agg(
        paired_series=("item", "size"),
        lightgbm_mae=("mae", "mean"),
        seasonal_naive_mae=("seasonal_naive_mae", "mean"),
        mean_mae_ratio=("mae_ratio_to_seasonal_naive", "mean"),
        mean_bias=("bias", "mean"),
    )

    print(
        comparison.round(3).to_string()
    )

    print("\n" + "=" * 70)
    print("TRAINING ROW COUNTS")
    print("=" * 70)

    for key, count in training_counts.items():

        print(
            f"Fold {key[0]} | {key[1]}: {count} rows"
        )


# ============================================================
# 11. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = load_data()

    all_predictions = []
    training_counts = {}
    importance_records = []

    for config in FOLDS:

        for target_strategy in TARGET_STRATEGIES:

            fold_predictions, model, training_rows = run_fold(
                data=data,
                config=config,
                target_strategy=target_strategy,
            )

            all_predictions.extend(
                fold_predictions
            )

            training_counts[
                (config["fold"], target_strategy)
            ] = int(training_rows)

            for feature, importance in zip(
                model.feature_name_,
                model.feature_importances_,
            ):

                importance_records.append({
                    "fold": config["fold"],
                    "target_strategy": target_strategy,
                    "feature": feature,
                    "importance": int(importance),
                })

    predictions = pd.DataFrame(
        all_predictions
    )

    if predictions.empty:
        raise ValueError(
            "No LightGBM forecasts were generated."
        )

    if predictions["month"].max() >= FINAL_HOLDOUT_START:
        raise AssertionError(
            "Final holdout leakage detected."
        )

    if (
        predictions["month"]
        <= predictions["forecast_origin"]
    ).any():
        raise AssertionError(
            "Forecast origin violation."
        )

    counts = predictions.groupby(
        ["fold", "target_strategy", "store", "item"]
    ).size()

    if not (counts == HORIZON).all():
        raise AssertionError(
            "Some series do not have exactly six forecasts."
        )

    metrics = build_metrics(
        predictions
    )

    importance = pd.DataFrame(
        importance_records
    )

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    metrics.to_csv(
        METRICS_PATH,
        index=False,
    )

    importance.to_csv(
        IMPORTANCE_PATH,
        index=False,
    )

    summary = {
        "model": "LightGBM pooled global model",
        "target_strategies": TARGET_STRATEGIES,
        "lags": LAGS,
        "rolling_windows": ROLLING_WINDOWS,
        "minimum_history_for_model": MIN_MODEL_HISTORY,
        "horizon": HORIZON,
        "recursive_forecasting": True,
        "final_holdout_used": False,
        "prediction_rows": int(len(predictions)),
        "metric_rows": int(len(metrics)),
        "training_rows": {
            f"fold_{fold}_{strategy}": count
            for (fold, strategy), count in training_counts.items()
        },
        "notes": [
            "Pooled model trained across store-item series.",
            "Features use only historical observations before each target month.",
            "Rolling statistics are shifted and exclude the target month.",
            "The six-month forecast is recursive.",
            "Predicted values are appended to history; actual validation values are not used.",
            "Level and year-over-year change strategies are evaluated separately.",
            "Series with 12 to 23 months use seasonal naive fallback.",
            "Series with fewer than 12 months use naive fallback.",
            "The final holdout was excluded.",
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
        training_counts,
    )

    print("\n" + "=" * 70)
    print("LIGHTGBM BACKTEST COMPLETED")
    print("=" * 70)

    print(PREDICTIONS_PATH)
    print(METRICS_PATH)
    print(IMPORTANCE_PATH)
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()
