
from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"

BASELINE_PATH = OUTPUT_DIR / "baseline_predictions.csv"
HW_PATH = OUTPUT_DIR / "holt_winters_predictions.csv"
SARIMA_PATH = OUTPUT_DIR / "sarima_predictions.csv"
LIGHTGBM_PATH = OUTPUT_DIR / "lightgbm_predictions.csv"

INTERVAL_PREDICTIONS_PATH = (
    OUTPUT_DIR / "interval_predictions.csv"
)

INTERVAL_EVALUATION_PATH = (
    OUTPUT_DIR / "interval_evaluation.csv"
)

CALIBRATION_ERRORS_PATH = (
    OUTPUT_DIR / "interval_calibration_errors.csv"
)

SUMMARY_PATH = (
    OUTPUT_DIR / "interval_calibration_summary.json"
)

HORIZON = 6

MIN_CALIBRATION_SAMPLES = 20

LOWER_QUANTILE = 0.10
UPPER_QUANTILE = 0.90

FINAL_HOLDOUT_START = pd.Timestamp("2023-07-01")


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def read_predictions(path):
    """
    Read a prediction CSV and validate its essential columns.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {path}"
        )

    data = pd.read_csv(
        path,
        parse_dates=[
            "month",
            "forecast_origin",
        ],
    )

    required_columns = [
        "fold",
        "store",
        "item",
        "cluster",
        "method",
        "forecast_origin",
        "month",
        "horizon",
        "actual",
        "forecast",
    ]

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {path.name}: {missing}"
        )

    data["fold"] = data["fold"].astype(int)
    data["cluster"] = data["cluster"].astype(int)
    data["horizon"] = data["horizon"].astype(int)

    data["actual"] = pd.to_numeric(
        data["actual"],
        errors="raise",
    )

    data["forecast"] = pd.to_numeric(
        data["forecast"],
        errors="raise",
    )

    if not np.isfinite(
        data[["actual", "forecast"]].to_numpy()
    ).all():

        raise ValueError(
            f"Non-finite values found in {path.name}."
        )

    if data.duplicated(
        ["fold", "store", "item", "month", "method"]
    ).any():

        raise ValueError(
            f"Duplicate forecast rows found in {path.name}."
        )

    if (
        data["month"] >= FINAL_HOLDOUT_START
    ).any():

        raise AssertionError(
            f"Final holdout data found in {path.name}."
        )

    if (
        data["month"] <= data["forecast_origin"]
    ).any():

        raise AssertionError(
            f"Invalid forecast origins found in {path.name}."
        )

    if not data["horizon"].between(1, HORIZON).all():

        raise AssertionError(
            f"Invalid forecast horizons in {path.name}."
        )

    return data


# ============================================================
# 3. LOAD AND STANDARDIZE PREDICTION FILES
# ============================================================

def load_prediction_files():

    frames = []

    # --------------------------------------------------------
    # A. NAIVE AND SEASONAL-NAIVE BASELINES
    # --------------------------------------------------------

    baseline = read_predictions(
        BASELINE_PATH
    )

    baseline["calibration_method"] = baseline["method"]

    baseline["calibration_source"] = "baseline_oof"

    # Baseline forecasts are genuine out-of-fold forecasts.
    baseline["_include_as_calibration"] = True

    frames.append(baseline)

    # --------------------------------------------------------
    # B. HOLT-WINTERS
    # --------------------------------------------------------

    hw = read_predictions(
        HW_PATH
    )

    if "method_used" not in hw.columns:
        raise ValueError(
            "Holt-Winters file is missing method_used."
        )

    hw_method_mapping = {
        "holt_winters": "holt_winters",
        "seasonal_naive_fallback": "seasonal_naive",
        "naive_fallback": "naive",
    }

    hw_source_mapping = {
        "holt_winters": "holt_winters_oof",
        "seasonal_naive_fallback": "seasonal_naive_oof",
        "naive_fallback": "baseline_naive_fallback",
    }

    hw["calibration_method"] = (
        hw["method_used"].map(hw_method_mapping)
    )

    hw["calibration_source"] = (
        hw["method_used"].map(hw_source_mapping)
    )

    if hw["calibration_method"].isna().any():
        raise ValueError(
            "Unknown Holt-Winters method_used value."
        )

    # Only successfully fitted Holt-Winters forecasts
    # contribute Holt-Winters calibration residuals.
    # Fallbacks use their corresponding baseline residuals.
    hw["_include_as_calibration"] = (
        hw["method_used"] == "holt_winters"
    )

    frames.append(hw)

    # --------------------------------------------------------
    # C. LIGHTGBM
    # --------------------------------------------------------

    lightgbm = read_predictions(
        LIGHTGBM_PATH
    )

    if "method_used" not in lightgbm.columns:
        raise ValueError(
            "LightGBM file is missing method_used."
        )

    lgbm_methods = {
        "lightgbm": None,
        "seasonal_naive_fallback": "seasonal_naive",
        "naive_fallback": "naive",
    }

    def map_lightgbm_method(row):

        used = row["method_used"]

        if used == "lightgbm":
            return row["method"]

        if used in lgbm_methods:
            return lgbm_methods[used]

        raise ValueError(
            f"Unknown LightGBM method_used value: {used}"
        )

    lightgbm["calibration_method"] = lightgbm.apply(
        map_lightgbm_method,
        axis=1,
    )

    def map_lightgbm_source(row):

        used = row["method_used"]

        if used == "lightgbm":
            return "lightgbm_oof"

        if used == "seasonal_naive_fallback":
            return "seasonal_naive_oof"

        if used == "naive_fallback":
            return "baseline_naive_fallback"

        raise ValueError(
            f"Unknown LightGBM method_used value: {used}"
        )

    lightgbm["calibration_source"] = lightgbm.apply(
        map_lightgbm_source,
        axis=1,
    )

    lightgbm["_include_as_calibration"] = (
        lightgbm["method_used"] == "lightgbm"
    )

    frames.append(lightgbm)

    # --------------------------------------------------------
    # D. SARIMA
    # --------------------------------------------------------

    sarima = read_predictions(
        SARIMA_PATH
    )

    required_sarima_columns = [
        "lower_80",
        "upper_80",
    ]

    for column in required_sarima_columns:

        if column not in sarima.columns:
            raise ValueError(
                f"SARIMA file is missing {column}."
            )

    sarima["lower_80"] = pd.to_numeric(
        sarima["lower_80"],
        errors="raise",
    )

    sarima["upper_80"] = pd.to_numeric(
        sarima["upper_80"],
        errors="raise",
    )

    if not np.isfinite(
        sarima[["lower_80", "upper_80"]].to_numpy()
    ).all():

        raise ValueError(
            "Invalid SARIMA prediction interval values."
        )

    if (
        sarima["lower_80"] > sarima["upper_80"]
    ).any():

        raise ValueError(
            "SARIMA lower interval exceeds upper interval."
        )

    sarima["calibration_method"] = "sarima"

    sarima["calibration_source"] = (
        "statsmodels_model_interval"
    )

    # SARIMA uses model-based intervals and is not an
    # empirical calibration-error source.
    sarima["_include_as_calibration"] = False

    frames.append(sarima)

    return frames


# ============================================================
# 4. BUILD OUT-OF-FOLD CALIBRATION ERRORS
# ============================================================

def build_calibration_errors(frames):

    records = []

    for frame in frames:

        source = frame[
            frame["_include_as_calibration"]
        ].copy()

        if source.empty:
            continue

        source = source[
            [
                "fold",
                "store",
                "item",
                "cluster",
                "horizon",
                "actual",
                "forecast",
                "calibration_method",
                "calibration_source",
            ]
        ].copy()

        # Error convention:
        # Positive error means actual demand exceeded forecast.
        source["error"] = (
            source["actual"] - source["forecast"]
        )

        records.append(source)

    if not records:
        raise ValueError(
            "No calibration residuals were generated."
        )

    calibration = pd.concat(
        records,
        ignore_index=True,
    )

    if not np.isfinite(
        calibration["error"].to_numpy()
    ).all():

        raise ValueError(
            "Calibration errors contain non-finite values."
        )

    return calibration


# ============================================================
# 5. SELECT CALIBRATION ERRORS
# ============================================================

def select_calibration_errors(
    calibration,
    method,
    cluster,
    horizon,
    current_fold=None,
):
    """
    Select out-of-fold errors for a forecast.

    Backtest:
        Only folds earlier than current_fold are allowed.

    Final future forecast:
        current_fold=None allows all development folds.

    Pooling hierarchy:
        1. Same method, cluster and horizon.
        2. Same method and cluster, all horizons.
        3. Same method and horizon, all clusters.
        4. Same method, all clusters and horizons.

    A minimum sample size is required at each level.
    """

    available = calibration[
        calibration["calibration_method"] == method
    ].copy()

    if current_fold is not None:

        available = available[
            available["fold"] < current_fold
        ].copy()

    candidates = [
        (
            "cluster_horizon",
            available[
                (available["cluster"] == cluster)
                & (available["horizon"] == horizon)
            ],
        ),
        (
            "cluster_all_horizons",
            available[
                available["cluster"] == cluster
            ],
        ),
        (
            "global_horizon",
            available[
                available["horizon"] == horizon
            ],
        ),
        (
            "global_all_horizons",
            available,
        ),
    ]

    for pooling_level, candidate in candidates:

        candidate = candidate.dropna(
            subset=["error"]
        )

        if len(candidate) >= MIN_CALIBRATION_SAMPLES:

            return (
                candidate["error"].to_numpy(dtype=float),
                pooling_level,
                int(len(candidate)),
                sorted(
                    candidate["fold"].unique().tolist()
                ),
            )

    return (
        None,
        "insufficient_prior_oof_errors",
        int(len(available)),
        sorted(
            available["fold"].unique().tolist()
        ),
    )


# ============================================================
# 6. CREATE EMPIRICAL 80% INTERVAL
# ============================================================

def empirical_interval(
    forecast,
    errors,
):
    """
    Construct an asymmetric 80% prediction interval.

    Residual definition:
        error = actual - forecast

    Therefore:
        lower = forecast + 10th percentile of errors
        upper = forecast + 90th percentile of errors

    Demand cannot be negative.
    """

    q_lower = float(
        np.quantile(
            errors,
            LOWER_QUANTILE,
            method="linear",
        )
    )

    q_upper = float(
        np.quantile(
            errors,
            UPPER_QUANTILE,
            method="linear",
        )
    )

    lower = max(
        0.0,
        float(forecast) + q_lower,
    )

    upper = max(
        lower,
        float(forecast) + q_upper,
    )

    return (
        lower,
        upper,
        q_lower,
        q_upper,
    )


# ============================================================
# 7. CALIBRATE BACKTEST PREDICTIONS
# ============================================================

def calibrate_backtest_predictions(
    frames,
    calibration,
):

    prediction_records = []

    for frame in frames:

        for row in frame.to_dict(
            orient="records"
        ):

            method = row["method"]

            cluster = int(row["cluster"])

            fold = int(row["fold"])

            horizon = int(row["horizon"])

            forecast = float(row["forecast"])

            actual = float(row["actual"])

            calibration_method = row[
                "calibration_method"
            ]

            calibration_source = row[
                "calibration_source"
            ]

            # ------------------------------------------------
            # SARIMA uses existing Statsmodels intervals.
            # ------------------------------------------------

            if method == "sarima":

                lower = max(
                    0.0,
                    float(row["lower_80"]),
                )

                upper = max(
                    lower,
                    float(row["upper_80"]),
                )

                pooling_level = (
                    "statsmodels_model_interval"
                )

                calibration_n = np.nan

                calibration_folds = []

                q_lower = np.nan
                q_upper = np.nan

                calibration_available = True

            # ------------------------------------------------
            # Other models use empirical OOF error calibration.
            # ------------------------------------------------

            else:

                errors, pooling_level, calibration_n, calibration_folds = (
                    select_calibration_errors(
                        calibration=calibration,
                        method=calibration_method,
                        cluster=cluster,
                        horizon=horizon,
                        current_fold=fold,
                    )
                )

                if errors is None:

                    lower = np.nan
                    upper = np.nan

                    q_lower = np.nan
                    q_upper = np.nan

                    calibration_available = False

                else:

                    (
                        lower,
                        upper,
                        q_lower,
                        q_upper,
                    ) = empirical_interval(
                        forecast=forecast,
                        errors=errors,
                    )

                    calibration_available = True

            if calibration_available:

                covered = bool(
                    lower <= actual <= upper
                )

                interval_width = float(
                    upper - lower
                )

            else:

                covered = np.nan
                interval_width = np.nan

            prediction_records.append({
                "fold": fold,
                "store": row["store"],
                "item": row["item"],
                "cluster": cluster,
                "method": method,
                "calibration_method": calibration_method,
                "calibration_source": calibration_source,
                "forecast_origin": row["forecast_origin"],
                "month": row["month"],
                "horizon": horizon,
                "actual": actual,
                "forecast": forecast,
                "lower_80": lower,
                "upper_80": upper,
                "interval_width": interval_width,
                "covered": covered,
                "interval_available": calibration_available,
                "pooling_level": pooling_level,
                "calibration_n": calibration_n,
                "calibration_folds": ",".join(
                    map(str, calibration_folds)
                ),
                "error_q10": q_lower,
                "error_q90": q_upper,
            })

    return pd.DataFrame(
        prediction_records
    )


# ============================================================
# 8. EVALUATE COVERAGE AND INTERVAL WIDTH
# ============================================================

def evaluate_intervals(interval_predictions):

    records = []

    group_columns = [
        "fold",
        "method",
        "cluster",
    ]

    for keys, group in interval_predictions.groupby(
        group_columns,
        sort=True,
    ):

        fold, method, cluster = keys

        available = group[
            group["interval_available"]
        ].copy()

        if available.empty:

            coverage = np.nan
            mean_width = np.nan
            median_width = np.nan
            mean_calibration_n = np.nan

        else:

            coverage = float(
                available["covered"].mean() * 100
            )

            mean_width = float(
                available["interval_width"].mean()
            )

            median_width = float(
                available["interval_width"].median()
            )

            valid_n = available[
                "calibration_n"
            ].dropna()

            mean_calibration_n = (
                float(valid_n.mean())
                if len(valid_n) > 0
                else np.nan
            )

        records.append({
            "fold": int(fold),
            "method": method,
            "cluster": int(cluster),
            "forecast_count": int(len(group)),
            "interval_count": int(len(available)),
            "unavailable_count": int(
                len(group) - len(available)
            ),
            "coverage_pct": coverage,
            "mean_interval_width": mean_width,
            "median_interval_width": median_width,
            "mean_calibration_sample_size": mean_calibration_n,
        })

    return pd.DataFrame(records)


# ============================================================
# 9. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load forecast files.
    # --------------------------------------------------------

    frames = load_prediction_files()

    # --------------------------------------------------------
    # Construct true out-of-fold calibration residuals.
    # --------------------------------------------------------

    calibration = build_calibration_errors(
        frames
    )

    # --------------------------------------------------------
    # Create backtest intervals.
    # --------------------------------------------------------

    interval_predictions = calibrate_backtest_predictions(
        frames=frames,
        calibration=calibration,
    )

    # --------------------------------------------------------
    # Evaluate interval quality.
    # --------------------------------------------------------

    evaluation = evaluate_intervals(
        interval_predictions
    )

    # --------------------------------------------------------
    # Integrity checks.
    # --------------------------------------------------------

    if (
        interval_predictions["month"]
        >= FINAL_HOLDOUT_START
    ).any():

        raise AssertionError(
            "Final holdout data found in development intervals."
        )

    mismatch = (
        interval_predictions["covered"].notna()
        != interval_predictions["interval_available"]
    )

    if mismatch.any():

        raise AssertionError(
            "Coverage availability mismatch."
        )

    # Fold 1 cannot use empirical intervals because
    # no earlier out-of-fold calibration errors exist.
    fold1_empirical = interval_predictions[
        (interval_predictions["fold"] == 1)
        & (interval_predictions["method"] != "sarima")
    ]

    if fold1_empirical["interval_available"].any():

        raise AssertionError(
            "Fold 1 used unavailable prior calibration data."
        )

    # Ensure all SARIMA intervals are present.
    sarima_rows = interval_predictions[
        interval_predictions["method"] == "sarima"
    ]

    if not sarima_rows["interval_available"].all():

        raise AssertionError(
            "SARIMA model-based intervals are missing."
        )

    # --------------------------------------------------------
    # Save outputs.
    # --------------------------------------------------------

    interval_predictions.to_csv(
        INTERVAL_PREDICTIONS_PATH,
        index=False,
    )

    evaluation.to_csv(
        INTERVAL_EVALUATION_PATH,
        index=False,
    )

    calibration.to_csv(
        CALIBRATION_ERRORS_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # Save calibration summary.
    # --------------------------------------------------------

    summary = {
        "interval_level": 0.80,
        "empirical_error_quantiles": [
            LOWER_QUANTILE,
            UPPER_QUANTILE,
        ],
        "minimum_calibration_samples": (
            MIN_CALIBRATION_SAMPLES
        ),
        "error_definition": (
            "actual minus forecast"
        ),
        "calibration_policy": (
            "Only earlier out-of-fold residuals are used "
            "when evaluating a backtest fold."
        ),
        "fold_policy": {
            "fold_1": (
                "Empirical intervals unavailable because "
                "no earlier OOF calibration errors exist."
            ),
            "fold_2": (
                "Uses fold 1 calibration errors only."
            ),
            "fold_3": (
                "Uses fold 1 and fold 2 calibration errors."
            ),
            "future_holdout": (
                "Uses all development folds for calibration."
            ),
        },
        "pooling_hierarchy": [
            "method + cluster + horizon",
            "method + cluster across all horizons",
            "method across clusters for the same horizon",
            "method across all clusters and horizons",
        ],
        "fallback_calibration": {
            "holt_winters": {
                "holt_winters": "holt_winters",
                "seasonal_naive_fallback": "seasonal_naive",
                "naive_fallback": "naive",
            },
            "lightgbm": {
                "lightgbm": "corresponding LightGBM strategy",
                "seasonal_naive_fallback": "seasonal_naive",
                "naive_fallback": "naive",
            },
        },
        "sarima": (
            "Uses Statsmodels model-based 80% prediction intervals."
        ),
        "prediction_rows": int(
            len(interval_predictions)
        ),
        "calibration_error_rows": int(
            len(calibration)
        ),
        "final_holdout_used": False,
        "notes": [
            "Empirical intervals use asymmetric 10th and 90th error quantiles.",
            "Only genuine fitted-model OOF predictions contribute to model-specific residual pools.",
            "Fallback predictions use corresponding baseline residuals.",
            "Intervals are clipped at zero because demand cannot be negative.",
            "Coverage and mean width are reported separately.",
            "Sparse groups are pooled according to the documented hierarchy.",
            "Fold 1 is excluded from empirical backtest coverage.",
            "Calibration residuals are pooled across series and may not be independent.",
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

    # --------------------------------------------------------
    # Print results.
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("INTERVAL COVERAGE BY FOLD AND CLUSTER")
    print("=" * 75)

    print(
        evaluation.round(3).to_string(
            index=False
        )
    )

    print("\n" + "=" * 75)
    print("INTERVAL AVAILABILITY")
    print("=" * 75)

    availability = interval_predictions.groupby(
        ["fold", "method"]
    ).agg(
        forecasts=("forecast", "size"),
        intervals_available=("interval_available", "sum"),
    )

    print(
        availability.to_string()
    )

    print("\n" + "=" * 75)
    print("CALIBRATION METHOD MAPPING")
    print("=" * 75)

    mapping_summary = interval_predictions.groupby(
        ["method", "calibration_method", "calibration_source"]
    ).size()

    print(
        mapping_summary.to_string()
    )

    print("\n" + "=" * 75)
    print("CALIBRATION POOLING LEVELS")
    print("=" * 75)

    pooling_summary = interval_predictions.groupby(
        ["method", "pooling_level"]
    ).size()

    print(
        pooling_summary.to_string()
    )

    print("\n" + "=" * 75)
    print("INTERVAL CALIBRATION COMPLETED")
    print("=" * 75)

    print(
        INTERVAL_PREDICTIONS_PATH
    )

    print(
        INTERVAL_EVALUATION_PATH
    )

    print(
        CALIBRATION_ERRORS_PATH
    )

    print(
        SUMMARY_PATH
    )


if __name__ == "__main__":
    main()
