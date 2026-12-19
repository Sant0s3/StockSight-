
from pathlib import Path

import json
import warnings

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "nilemart_monthly_sales.csv"
OUTPUT_DIR = ROOT / "outputs"

FEATURES_PATH = OUTPUT_DIR / "clustering_features.csv"
EVALUATION_PATH = OUTPUT_DIR / "clustering_evaluation.csv"
ASSIGNMENTS_PATH = OUTPUT_DIR / "cluster_assignments.csv"
SUMMARY_PATH = OUTPUT_DIR / "clustering_summary.json"

DEVELOPMENT_CUTOFF = pd.Timestamp("2023-06-01")

RANDOM_STATE = 42
K_VALUES = range(2, 7)
STABILITY_SEEDS = [7, 21, 42, 100, 2026]

FEATURE_COLUMNS = [
    "log_mean",
    "cv",
    "zero_share",
    "trend_pct_per_year",
    "seasonal_strength",
]


# ============================================================
# 2. LOAD DEVELOPMENT DATA
# ============================================================

def load_development_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Monthly dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH, parse_dates=["month"])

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
            f"Missing required columns: {sorted(missing)}"
        )

    # Only use observations available before the final holdout.
    development = data[
        (data["month"] <= DEVELOPMENT_CUTOFF)
        & (data["is_active"] == True)
    ].copy()

    development = development.dropna(subset=["units"])

    development = development.sort_values(
        ["store", "item", "month"]
    )

    if development.empty:
        raise ValueError("No development observations found.")

    if development["month"].max() > DEVELOPMENT_CUTOFF:
        raise AssertionError(
            "Development data contains observations after cutoff."
        )

    print("=" * 70)
    print("DEVELOPMENT DATA")
    print("=" * 70)

    print(f"Rows: {len(development):,}")
    print(f"Series: {development.groupby(['store', 'item']).ngroups}")
    print(f"Start: {development['month'].min().date()}")
    print(f"End:   {development['month'].max().date()}")

    return development


# ============================================================
# 3. CALCULATE FEATURES FOR EACH SERIES
# ============================================================

def calculate_series_features(group):

    group = group.sort_values("month")

    values = group["units"].astype(float).to_numpy()

    history_months = len(values)

    mean_demand = float(np.mean(values))
    std_demand = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

    # Mean demand is transformed to reduce scale dominance.
    log_mean = float(np.log1p(mean_demand))

    # Coefficient of variation.
    if mean_demand > 0:
        cv = std_demand / mean_demand
    else:
        cv = 0.0

    # Share of months with zero demand.
    zero_share = float(np.mean(values == 0))

    # A trend is only estimated when at least 24 months exist.
    # Twelve months cannot reliably separate trend from annual seasonality.
    if history_months >= 24 and mean_demand > 0:

        x = np.arange(history_months)

        slope = np.polyfit(x, values, 1)[0]

        trend_pct = (
            slope * 12 / mean_demand
        ) * 100

    else:
        trend_pct = np.nan

    # Annual seasonality strength.
    # Requires at least two complete annual cycles.
    if history_months >= 24:

        temp = group[["month", "units"]].copy()

        temp["month_of_year"] = temp["month"].dt.month

        monthly_means = (
            temp.groupby("month_of_year")["units"]
            .mean()
        )

        overall_variance = np.var(values)

        if overall_variance > 0 and len(monthly_means) >= 2:

            seasonal_variance = np.var(
                monthly_means.to_numpy()
            )

            seasonal_strength = (
                seasonal_variance / overall_variance
            )

            seasonal_strength = float(
                np.clip(seasonal_strength, 0, 1)
            )

        else:
            seasonal_strength = 0.0

    else:
        seasonal_strength = np.nan

    return {
        "history_months": history_months,
        "mean": mean_demand,
        "std": std_demand,
        "log_mean": log_mean,
        "cv": float(cv),
        "zero_share": zero_share,
        "trend_pct_per_year": trend_pct,
        "seasonal_strength": seasonal_strength,
    }


def build_feature_table(development):

    records = []

    for (store, item), group in development.groupby(
        ["store", "item"]
    ):

        features = calculate_series_features(group)

        records.append({
            "store": store,
            "item": item,
            **features,
        })

    features = pd.DataFrame(records)

    features = features.sort_values(
        ["item", "store"]
    ).reset_index(drop=True)

    print("\n" + "=" * 70)
    print("FEATURE QUALITY CHECK")
    print("=" * 70)

    print(
        features[FEATURE_COLUMNS]
        .isna()
        .sum()
        .to_string()
    )

    print("\nHistory length distribution:")

    print(
        features["history_months"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # Save the original features, including NaN values.
    features.to_csv(FEATURES_PATH, index=False)

    return features


# ============================================================
# 4. PREPARE FEATURES FOR CLUSTERING
# ============================================================

def prepare_feature_matrix(features):

    X = features[FEATURE_COLUMNS].copy()

    # Median imputation uses development-series features only.
    imputer = SimpleImputer(strategy="median")

    X_imputed = imputer.fit_transform(X)

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X_imputed)

    if not np.isfinite(X_scaled).all():
        raise ValueError(
            "Non-finite values found after preprocessing."
        )

    return X_scaled, imputer, scaler


# ============================================================
# 5. EVALUATE DIFFERENT NUMBERS OF CLUSTERS
# ============================================================

def evaluate_clusters(X_scaled):

    evaluation_records = []
    labels_by_k = {}

    for k in K_VALUES:

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20,
        )

        labels = model.fit_predict(X_scaled)

        labels_by_k[k] = labels

        silhouette = silhouette_score(
            X_scaled,
            labels,
        )

        # Compare cluster assignments across random seeds.
        stability_scores = []

        for seed in STABILITY_SEEDS:

            stability_model = KMeans(
                n_clusters=k,
                random_state=seed,
                n_init=20,
            )

            stability_labels = (
                stability_model.fit_predict(X_scaled)
            )

            ari = adjusted_rand_score(
                labels,
                stability_labels,
            )

            stability_scores.append(ari)

        evaluation_records.append({
            "k": k,
            "silhouette": silhouette,
            "stability_ari_mean": np.mean(stability_scores),
            "stability_ari_min": np.min(stability_scores),
        })

    evaluation = pd.DataFrame(evaluation_records)

    evaluation.to_csv(
        EVALUATION_PATH,
        index=False,
    )

    print("\n" + "=" * 70)
    print("CLUSTER EVALUATION")
    print("=" * 70)

    print(
        evaluation.round(4).to_string(index=False)
    )

    return evaluation, labels_by_k


# ============================================================
# 6. COMPARE BUSINESS MEANING OF k=2 AND k=3
# ============================================================

def print_business_profiles(features, labels_by_k):

    for selected_k in [2, 3]:

        assigned = features.copy()

        assigned["cluster"] = labels_by_k[selected_k]

        print("\n" + "=" * 70)
        print(f"BUSINESS PROFILE - k={selected_k}")
        print("=" * 70)

        profile = assigned.groupby("cluster").agg(
            series_count=("item", "size"),
            average_mean=("mean", "mean"),
            average_cv=("cv", "mean"),
            average_zero_share=("zero_share", "mean"),
            average_trend=("trend_pct_per_year", "mean"),
            average_seasonality=("seasonal_strength", "mean"),
            average_history=("history_months", "mean"),
        )

        print(profile.round(3).to_string())

        print("\nITEM COMPOSITION")

        composition = pd.crosstab(
            assigned["cluster"],
            assigned["item"],
        )

        print(composition.to_string())

        print("\nSERIES ASSIGNMENTS")

        print(
            assigned[
                ["store", "item", "mean", "cv", "zero_share", "cluster"]
            ]
            .sort_values(["cluster", "item", "store"])
            .round(3)
            .to_string(index=False)
        )


# ============================================================
# 7. SAVE CLUSTER ASSIGNMENTS AND SUMMARY
# ============================================================

def save_final_outputs(features, labels_by_k, evaluation):

    # Save k=3 assignments for inspection.
    # Final k selection will be justified after reviewing profiles.
    selected_k = 2

    assignments = features.copy()

    assignments["cluster"] = labels_by_k[selected_k]

    assignments.to_csv(
        ASSIGNMENTS_PATH,
        index=False,
    )

    summary = {
        "development_cutoff": DEVELOPMENT_CUTOFF.strftime("%Y-%m-%d"),
        "random_state": RANDOM_STATE,
        "feature_columns": FEATURE_COLUMNS,
        "selected_k_for_initial_profile": selected_k,
        "series_count": int(len(features)),
        "history_months_distribution": {
            str(key): int(value)
            for key, value in features[
                "history_months"
            ].value_counts().sort_index().items()
        },
        "cluster_evaluation": evaluation.to_dict(
            orient="records"
        ),
        "notes": [
            "Only development observations through 2023-06 were used.",
            "The final six-month holdout was excluded.",
            "Trend is unavailable for series with fewer than 24 observations.",
            "Missing feature values were median-imputed using development series.",
            "Cluster assignments are exploratory and require business interpretation.",
        ],
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 70)
    print("OUTPUT FILES")
    print("=" * 70)

    print(FEATURES_PATH)
    print(EVALUATION_PATH)
    print(ASSIGNMENTS_PATH)
    print(SUMMARY_PATH)


# ============================================================
# 8. MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    development = load_development_data()

    features = build_feature_table(development)

    X_scaled, imputer, scaler = prepare_feature_matrix(
        features
    )

    evaluation, labels_by_k = evaluate_clusters(
        X_scaled
    )

    print_business_profiles(
        features,
        labels_by_k,
    )

    save_final_outputs(
        features,
        labels_by_k,
        evaluation,
    )


if __name__ == "__main__":
    main()
