from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "nilemart_daily_sales.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

START_DATE = pd.Timestamp("2019-01-01")
END_DATE = pd.Timestamp("2023-12-31")
LAUNCH_DATE = pd.Timestamp("2022-07-01")

STORES = [
    "Store_01",
    "Store_02",
    "Store_03",
    "Store_04",
    "Store_05",
]

ITEMS = [
    "Item_01",
    "Item_02",
    "Item_03",
    "Item_04",
    "Item_05",
    "Item_06",
]

LATE_LAUNCH_ITEM = "Item_06"


# ============================================================
# 2. LOAD AND VALIDATE DAILY DATA
# ============================================================

def load_daily_data() -> pd.DataFrame:

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_PATH}")

    daily = pd.read_csv(INPUT_PATH)

    expected_columns = ["date", "store", "item", "units"]

    if daily.columns.tolist() != expected_columns:
        raise ValueError("Unexpected columns in daily dataset.")

    daily["date"] = pd.to_datetime(
        daily["date"],
        errors="raise",
    )

    if daily.isna().any().any():
        raise ValueError("Missing values detected in daily data.")

    if not pd.api.types.is_integer_dtype(daily["units"]):
        raise TypeError("Units must be integers.")

    if (daily["units"] < 0).any():
        raise ValueError("Negative sales detected.")

    if daily.duplicated(["date", "store", "item"]).any():
        raise ValueError("Duplicate date-store-item records detected.")

    if set(daily["store"].unique()) != set(STORES):
        raise ValueError("Unexpected store identifiers.")

    if set(daily["item"].unique()) != set(ITEMS):
        raise ValueError("Unexpected item identifiers.")

    if not daily["date"].between(START_DATE, END_DATE).all():
        raise ValueError("Dates outside the expected period.")

    return daily.sort_values(
        ["date", "store", "item"]
    ).reset_index(drop=True)


# ============================================================
# 3. VERIFY DAILY CALENDAR COVERAGE
# ============================================================

def verify_daily_coverage(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Compare observed daily dates against expected dates for
    every store-item combination.

    Item_06 is expected to start on its launch date.
    """

    coverage_records = []

    for store in STORES:
        for item in ITEMS:

            expected_start = (
                LAUNCH_DATE
                if item == LATE_LAUNCH_ITEM
                else START_DATE
            )

            expected_dates = pd.date_range(
                expected_start,
                END_DATE,
                freq="D",
            )

            observed_dates = pd.DatetimeIndex(
                daily.loc[
                    (daily["store"] == store)
                    & (daily["item"] == item),
                    "date",
                ].sort_values().unique()
            )

            missing_dates = expected_dates.difference(observed_dates)
            unexpected_dates = observed_dates.difference(expected_dates)

            coverage_records.append({
                "store": store,
                "item": item,
                "expected_start": expected_start,
                "expected_days": len(expected_dates),
                "observed_days": len(observed_dates),
                "missing_days": len(missing_dates),
                "unexpected_days": len(unexpected_dates),
                "coverage_status": (
                    "complete"
                    if len(missing_dates) == 0
                    and len(unexpected_dates) == 0
                    else "incomplete"
                ),
            })

    return pd.DataFrame(coverage_records)


# ============================================================
# 4. BUILD MONTHLY PANEL
# ============================================================

def build_monthly_panel(daily: pd.DataFrame) -> pd.DataFrame:

    # Aggregate observed daily records to month-start frequency.
    daily_with_month = daily.assign(
        month=daily["date"].dt.to_period("M").dt.to_timestamp()
    )

    observed_monthly = (
        daily_with_month
        .groupby(["store", "item", "month"], as_index=False)
        .agg(
            units=("units", "sum"),
            observed_days=("date", "nunique"),
        )
    )

    # Create all 30 series across all 60 months.
    months = pd.date_range(
        START_DATE,
        END_DATE,
        freq="MS",
    )

    complete_index = pd.MultiIndex.from_product(
        [STORES, ITEMS, months],
        names=["store", "item", "month"],
    )

    panel = complete_index.to_frame(index=False)

    # Add observed monthly values without filling missing demand
    # with zero.
    panel = panel.merge(
        observed_monthly,
        on=["store", "item", "month"],
        how="left",
        validate="one_to_one",
    )

    # Record the date at which each item becomes available.
    item_launch_dates = {
        item: (
            LAUNCH_DATE
            if item == LATE_LAUNCH_ITEM
            else START_DATE
        )
        for item in ITEMS
    }

    panel["launch_date"] = panel["item"].map(item_launch_dates)

    panel["is_active"] = (
        panel["month"] >= panel["launch_date"]
    )

    panel["expected_days"] = np.where(
        panel["is_active"],
        panel["month"].dt.days_in_month,
        0,
    )

    panel["observed_days"] = (
        panel["observed_days"]
        .fillna(0)
        .astype(int)
    )

    # Classify each series-month.
    panel["month_status"] = np.select(
        [
            ~panel["is_active"],
            panel["is_active"]
            & (panel["observed_days"] == panel["expected_days"]),
        ],
        [
            "pre_launch",
            "complete",
        ],
        default="incomplete",
    )

    panel = panel[
        [
            "month",
            "store",
            "item",
            "units",
            "observed_days",
            "expected_days",
            "launch_date",
            "is_active",
            "month_status",
        ]
    ]

    return panel.sort_values(
        ["store", "item", "month"]
    ).reset_index(drop=True)


# ============================================================
# 5. CREATE SUMMARY AND SAVE OUTPUTS
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("STOCKSIGHT - MONTHLY AGGREGATION AND DATA QUALITY AUDIT")
    print("=" * 70)

    daily = load_daily_data()

    print(f"\nDaily input rows: {len(daily):,}")

    daily_coverage = verify_daily_coverage(daily)

    panel = build_monthly_panel(daily)

    incomplete_daily_series = daily_coverage[
        daily_coverage["coverage_status"] != "complete"
    ]

    incomplete_months = panel[
        panel["month_status"] == "incomplete"
    ].copy()

    active_months = panel[
        panel["is_active"]
    ]

    pre_launch_months = panel[
        ~panel["is_active"]
    ]

    complete_active_months = active_months[
        active_months["month_status"] == "complete"
    ]

    zero_sales_months = complete_active_months[
        complete_active_months["units"] == 0
    ]

    summary = {
        "daily_input_rows": int(len(daily)),
        "daily_unique_dates": int(daily["date"].nunique()),
        "monthly_panel_rows": int(len(panel)),
        "number_of_stores": int(panel["store"].nunique()),
        "number_of_items": int(panel["item"].nunique()),
        "number_of_series": int(
            panel[["store", "item"]].drop_duplicates().shape[0]
        ),
        "monthly_periods": int(panel["month"].nunique()),
        "active_month_observations": int(len(active_months)),
        "complete_active_months": int(len(complete_active_months)),
        "pre_launch_months": int(len(pre_launch_months)),
        "incomplete_active_months": int(len(incomplete_months)),
        "incomplete_daily_series": int(len(incomplete_daily_series)),
        "zero_sales_months": int(len(zero_sales_months)),
        "total_observed_units": int(daily["units"].sum()),
        "monthly_date_start": str(panel["month"].min().date()),
        "monthly_date_end": str(panel["month"].max().date()),
        "late_launch_item": LATE_LAUNCH_ITEM,
        "late_launch_date": str(LAUNCH_DATE.date()),
    }

    panel_path = OUTPUT_DIR / "nilemart_monthly_sales.csv"
    coverage_path = OUTPUT_DIR / "daily_coverage_audit.csv"
    monthly_audit_path = OUTPUT_DIR / "monthly_completeness_audit.csv"
    summary_path = OUTPUT_DIR / "monthly_panel_summary.json"

    # Save the complete 30 x 60 panel.
    panel.to_csv(panel_path, index=False)

    # Save one row per store-item daily coverage check.
    daily_coverage.to_csv(coverage_path, index=False)

    # Save all active months, including any incomplete ones.
    active_months.to_csv(monthly_audit_path, index=False)

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nMONTHLY PANEL SUMMARY")
    print("-" * 70)

    for key, value in summary.items():
        print(f"{key}: {value:,}" if isinstance(value, int)
              else f"{key}: {value}")

    print("\nMONTHLY STATUS")
    print("-" * 70)
    print(panel["month_status"].value_counts().to_string())

    print("\nOUTPUT FILES")
    print("-" * 70)
    print(panel_path)
    print(coverage_path)
    print(monthly_audit_path)
    print(summary_path)

    if not incomplete_daily_series.empty:
        raise ValueError(
            "Daily coverage is incomplete. Review daily_coverage_audit.csv."
        )

    if not incomplete_months.empty:
        raise ValueError(
            "Some active monthly periods are incomplete. "
            "Review monthly_completeness_audit.csv."
        )

    print("\nAll active daily and monthly periods are complete.")
    print("Monthly aggregation completed successfully.")


if __name__ == "__main__":
    main()