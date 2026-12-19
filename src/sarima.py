
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "nilemart_monthly_sales.csv"
CLUSTER_PATH = ROOT / "outputs" / "cluster_assignments.csv"

OUTPUT_DIR = ROOT / "outputs"

PREDICTIONS_PATH = OUTPUT_DIR / "sarima_predictions.csv"
METRICS_PATH = OUTPUT_DIR / "sarima_metrics.csv"
DIAGNOSTICS_PATH = OUTPUT_DIR / "sarima_diagnostics.csv"
SUMMARY_PATH = OUTPUT_DIR / "sarima_summary.json"

HORIZON = 6
SEASONAL_PERIOD = 12
FINAL_HOLDOUT_START = pd.Timestamp("2023-07-01")

# Three regular-demand series and three intermittent-demand series.
SELECTED_SERIES = [
    ("Store_01", "Item_01"),
    ("Store_03", "Item_03"),
    ("Store_05", "Item_04"),
    ("Store_01", "Item_05"),
    ("Store_03", "Item_05"),
    ("Store_05", "Item_05"),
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

# Small candidate set to keep runtime reasonable.
NON_SEASONAL_ORDERS = [
    (0, 0, 0),
    (1, 0, 0),
    (0, 0, 1),
    (1, 0, 1),
]

SEASONAL_ORDERS = [
    (0, 0, 0, SEASONAL_PERIOD),
    (1, 0, 0, SEASONAL_PERIOD),
    (0, 0, 1, SEASONAL_PERIOD),
    (1, 0, 1, SEASONAL_PERIOD),
]


# ============================================================
# 2. LOAD DEVELOPMENT DATA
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
# 3. STATIONARITY AND DIFFERENCING
# ============================================================

def adf_pvalue(values):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 15 or np.std(values) == 0:
        return np.nan

    try:
        return float(
            adfuller(values, autolag="AIC")[1]
        )
    except Exception:
        return np.nan


def determine_differencing(history):

    raw_pvalue = adf_pvalue(history)

    if np.isnan(raw_pvalue):
        d = 0
        ordinary_differenced = history
    else:
        d = 0 if raw_pvalue <= 0.05 else 1

        ordinary_differenced = (
            np.diff(history) if d == 1 else history
        )

    ordinary_pvalue = adf_pvalue(
        ordinary_differenced
    )

    if len(ordinary_differenced) > SEASONAL_PERIOD + 14:

        seasonal_difference = (
            ordinary_differenced[SEASONAL_PERIOD:]
            - ordinary_differenced[:-SEASONAL_PERIOD]
        )

        seasonal_pvalue = adf_pvalue(
            seasonal_difference
        )

    else:
        seasonal_pvalue = np.nan

    # Apply seasonal differencing only if the
    # ordinary-differenced series still appears nonstationary
    # and seasonal differencing makes it stationary.
    D = (
        1
        if (
            not np.isnan(ordinary_pvalue)
            and not np.isnan(seasonal_pvalue)
            and ordinary_pvalue > 0.05
            and seasonal_pvalue <= 0.05
        )
        else 0
    )

    return {
        "d": d,
        "D": D,
        "raw_adf_pvalue": raw_pvalue,
        "ordinary_adf_pvalue": ordinary_pvalue,
        "seasonal_adf_pvalue": seasonal_pvalue,
    }


# ============================================================
# 4. ACF / PACF DIAGNOSTICS
# ============================================================

def calculate_acf_pacf(history, d, D):

    values = np.asarray(history, dtype=float)

    if d == 1:
        values = np.diff(values)

    if D == 1 and len(values) > SEASONAL_PERIOD:
        values = (
            values[SEASONAL_PERIOD:]
            - values[:-SEASONAL_PERIOD]
        )

    max_lags = min(
        12,
        max(1, len(values) // 3),
    )

    if len(values) <= max_lags + 1:
        return [], []

    acf_values = acf(
        values,
        nlags=max_lags,
        fft=False,
    )

    pacf_values = pacf(
        values,
        nlags=max_lags,
        method="ywm",
    )

    return (
        [float(x) for x in acf_values[1:]],
        [float(x) for x in pacf_values[1:]],
    )


# ============================================================
# 5. SARIMA MODEL SELECTION
# ============================================================

def fit_best_sarima(history):

    differencing = determine_differencing(
        history
    )

    d = differencing["d"]
    D = differencing["D"]

    acf_values, pacf_values = calculate_acf_pacf(
        history,
        d,
        D,
    )

    best_result = None
    best_aic = np.inf
    candidate_count = 0

    for base_order in NON_SEASONAL_ORDERS:

        p, _, q = base_order

        order = (p, d, q)

        for seasonal_base in SEASONAL_ORDERS:

            P, _, Q, period = seasonal_base

            seasonal_order = (
                P,
                D,
                Q,
                period,
            )

            try:

                with warnings.catch_warnings():

                    warnings.simplefilter("ignore")

                    model = SARIMAX(
                        history,
                        order=order,
                        seasonal_order=seasonal_order,
                        trend="c" if d == 0 else "n",
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )

                    result = model.fit(
                        disp=False,
                        maxiter=100,
                    )

                candidate_count += 1

                if (
                    np.isfinite(result.aic)
                    and result.aic < best_aic
                ):

                    best_aic = float(result.aic)
                    best_result = result

            except Exception:
                continue

    if best_result is None:
        raise RuntimeError(
            "All SARIMA candidate models failed."
        )

    return {
        "result": best_result,
        "order": best_result.model.order,
        "seasonal_order": best_result.model.seasonal_order,
        "aic": best_aic,
        "differencing": differencing,
        "acf": acf_values,
        "pacf": pacf_values,
        "candidate_count": candidate_count,
    }


# ============================================================
# 6. RESIDUAL DIAGNOSTICS
# ============================================================

def residual_diagnostics(result):

    residuals = np.asarray(
        result.resid,
        dtype=float,
    )

    residuals = residuals[
        np.isfinite(residuals)
    ]

    lag = min(
        12,
        max(1, len(residuals) // 5),
    )

    try:

        lb = acorr_ljungbox(
            residuals,
            lags=[lag],
            return_df=True,
        )

        ljung_box_stat = float(
            lb["lb_stat"].iloc[0]
        )

        ljung_box_pvalue = float(
            lb["lb_pvalue"].iloc[0]
        )

    except Exception:

        ljung_box_stat = np.nan
        ljung_box_pvalue = np.nan

    return {
        "residual_mean": float(np.mean(residuals)),
        "residual_std": float(np.std(residuals)),
        "ljung_box_lag": lag,
        "ljung_box_stat": ljung_box_stat,
        "ljung_box_pvalue": ljung_box_pvalue,
        "residual_autocorrelation_flag": (
            bool(ljung_box_pvalue < 0.05)
            if np.isfinite(ljung_box_pvalue)
            else None
        ),
    }


# ============================================================
# 7. FORECAST AND INTERVALS
# ============================================================

def forecast_sarima(fitted_result):

    forecast_result = fitted_result.get_forecast(
        steps=HORIZON
    )

    point = np.asarray(
        forecast_result.predicted_mean,
        dtype=float,
    )

    # 80% prediction interval.
    interval = np.asarray(
        forecast_result.conf_int(alpha=0.20),
        dtype=float,
    )

    lower = interval[:, 0]
    upper = interval[:, 1]

    # Demand cannot be negative.
    point = np.maximum(point, 0)
    lower = np.maximum(lower, 0)
    upper = np.maximum(upper, 0)

    # Maintain valid interval ordering after clipping.
    lower = np.minimum(lower, point)
    upper = np.maximum(upper, point)

    return point, lower, upper


# ============================================================
# 8. METRICS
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
# 9. RUN ONE FOLD
# ============================================================

def run_fold(data, config):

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
        raise AssertionError("Invalid validation horizon.")

    if validation_months.max() >= FINAL_HOLDOUT_START:
        raise AssertionError("Final holdout overlap.")

    predictions = []
    diagnostics = []

    for store, item in SELECTED_SERIES:

        group = data[
            (data["store"] == store)
            & (data["item"] == item)
        ].sort_values("month")

        if group.empty:
            raise ValueError(
                f"Selected series not found: {store}, {item}"
            )

        cluster = int(group["cluster"].iloc[0])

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

        if len(training) < 24:
            raise ValueError(
                f"Insufficient training history: {store}, {item}"
            )

        if len(validation) != HORIZON:
            raise ValueError(
                f"Incomplete validation: {store}, {item}, fold {fold}"
            )

        history = training["units"].astype(float).to_numpy()

        actual = validation["units"].astype(float).to_numpy()

        selected = fit_best_sarima(history)

        result = selected["result"]

        point, lower, upper = forecast_sarima(
            result
        )

        residual_info = residual_diagnostics(
            result
        )

        for horizon, month, actual_value, point_value, lower_value, upper_value in zip(
            range(1, HORIZON + 1),
            validation_months,
            actual,
            point,
            lower,
            upper,
        ):

            predictions.append({
                "fold": fold,
                "store": store,
                "item": item,
                "cluster": cluster,
                "method": "sarima",
                "forecast_origin": train_end,
                "month": month,
                "horizon": horizon,
                "history_months": len(history),
                "actual": float(actual_value),
                "forecast": float(point_value),
                "lower_80": float(lower_value),
                "upper_80": float(upper_value),
            })

        diagnostics.append({
            "fold": fold,
            "store": store,
            "item": item,
            "cluster": cluster,
            "history_months": len(history),
            "order": str(selected["order"]),
            "seasonal_order": str(
                selected["seasonal_order"]
            ),
            "aic": selected["aic"],
            "d": selected["differencing"]["d"],
            "D": selected["differencing"]["D"],
            "raw_adf_pvalue": selected["differencing"]["raw_adf_pvalue"],
            "ordinary_adf_pvalue": selected["differencing"]["ordinary_adf_pvalue"],
            "seasonal_adf_pvalue": selected["differencing"]["seasonal_adf_pvalue"],
            "acf_values": json.dumps(selected["acf"]),
            "pacf_values": json.dumps(selected["pacf"]),
            "candidate_count": selected["candidate_count"],
            **residual_info,
        })

        print(
            f"{store} / {item} | "
            f"cluster={cluster} | "
            f"order={selected['order']} | "
            f"seasonal={selected['seasonal_order']} | "
            f"AIC={selected['aic']:.2f}"
        )

    return predictions, diagnostics


# ============================================================
# 10. BUILD METRICS
# ============================================================

def build_metrics(predictions):

    records = []

    for keys, group in predictions.groupby(
        ["fold", "store", "item", "cluster"],
        sort=True,
    ):

        fold, store, item, cluster = keys

        result = calculate_metrics(
            group["actual"],
            group["forecast"],
        )

        records.append({
            "fold": fold,
            "store": store,
            "item": item,
            "cluster": cluster,
            "method": "sarima",
            **result,
        })

    return pd.DataFrame(records)


# ============================================================
# 11. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = load_data()

    # Verify that selected series cover both clusters.
    selected_clusters = set()

    for store, item in SELECTED_SERIES:

        selected = data[
            (data["store"] == store)
            & (data["item"] == item)
        ]

        if selected.empty:
            raise ValueError(
                f"Missing selected series: {store}, {item}"
            )

        selected_clusters.add(
            int(selected["cluster"].iloc[0])
        )

    if len(selected_clusters) < 2:
        raise AssertionError(
            "SARIMA selection does not cover both clusters."
        )

    all_predictions = []
    all_diagnostics = []

    for config in FOLDS:

        print("\n" + "=" * 70)
        print(f"SARIMA FOLD {config['fold']}")
        print("=" * 70)

        fold_predictions, fold_diagnostics = run_fold(
            data,
            config,
        )

        all_predictions.extend(fold_predictions)
        all_diagnostics.extend(fold_diagnostics)

    predictions = pd.DataFrame(
        all_predictions
    )

    diagnostics = pd.DataFrame(
        all_diagnostics
    )

    metrics = build_metrics(
        predictions
    )

    if len(predictions) != len(SELECTED_SERIES) * len(FOLDS) * HORIZON:
        raise AssertionError(
            "Unexpected SARIMA prediction count."
        )

    if predictions["month"].max() >= FINAL_HOLDOUT_START:
        raise AssertionError("Holdout leakage detected.")

    if (
        predictions["month"]
        <= predictions["forecast_origin"]
    ).any():
        raise AssertionError("Forecast origin violation.")

    predictions.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )

    metrics.to_csv(
        METRICS_PATH,
        index=False,
    )

    diagnostics.to_csv(
        DIAGNOSTICS_PATH,
        index=False,
    )

    summary = {
        "model": "SARIMA",
        "selected_series": [
            {
                "store": store,
                "item": item,
            }
            for store, item in SELECTED_SERIES
        ],
        "folds": len(FOLDS),
        "horizon": HORIZON,
        "seasonal_period": SEASONAL_PERIOD,
        "candidate_models_per_series_fold": 16,
        "final_holdout_used": False,
        "prediction_rows": int(len(predictions)),
        "metric_rows": int(len(metrics)),
        "diagnostic_rows": int(len(diagnostics)),
        "interval_level": 0.80,
        "notes": [
            "ADF tests provide a heuristic for d and D.",
            "ACF and PACF diagnostics are recorded for each training window.",
            "Candidate orders are compared using training-only AIC.",
            "Ljung-Box tests are used to check residual autocorrelation.",
            "SARIMA prediction intervals are obtained from statsmodels.",
            "Negative demand forecasts and interval bounds are clipped to zero.",
            "The final six-month holdout was not used.",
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
    print("SARIMA METRICS")
    print("=" * 70)

    print(
        metrics.groupby("fold")[
            ["mae", "smape", "bias"]
        ].mean().round(3).to_string()
    )

    print("\n" + "=" * 70)
    print("SARIMA METRICS BY CLUSTER")
    print("=" * 70)

    print(
        metrics.groupby(["fold", "cluster"])[
            ["mae", "smape", "bias"]
        ].mean().round(3).to_string()
    )

    print("\n" + "=" * 70)
    print("RESIDUAL DIAGNOSTICS")
    print("=" * 70)

    print(
        diagnostics[
            [
                "fold",
                "store",
                "item",
                "order",
                "seasonal_order",
                "aic",
                "ljung_box_pvalue",
                "residual_autocorrelation_flag",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("SARIMA BACKTEST COMPLETED")
    print("=" * 70)

    print(PREDICTIONS_PATH)
    print(METRICS_PATH)
    print(DIAGNOSTICS_PATH)
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()
