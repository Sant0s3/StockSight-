from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"

START_DATE = pd.Timestamp("2019-01-01")
END_DATE = pd.Timestamp("2023-12-31")

LAUNCH_DATE = pd.Timestamp("2022-07-01")

RANDOM_SEED = 42

STORES = {
    "Store_01": 0.72,
    "Store_02": 0.88,
    "Store_03": 1.00,
    "Store_04": 1.16,
    "Store_05": 1.36,
}

# Item parameters:
# base_daily_demand, annual_growth, annual_seasonality, noise_sigma
ITEMS = {
    "Item_01": (8.0, 0.025, 0.18, 0.22),
    "Item_02": (5.5, 0.015, 0.15, 0.25),
    "Item_03": (3.8, 0.020, 0.22, 0.28),
    "Item_04": (2.4, 0.010, 0.12, 0.25),
    "Item_05": (0.045, 0.000, 0.30, 0.35),
    "Item_06": (4.5, 0.035, 0.20, 0.24),
}

LOW_VOLUME_ITEM = "Item_05"
LATE_LAUNCH_ITEM = "Item_06"

# Monday through Sunday.
# Friday and Saturday have higher demand.
WEEKLY_FACTORS = np.array([
    0.90,  # Monday
    0.93,  # Tuesday
    0.98,  # Wednesday
    1.00,  # Thursday
    1.18,  # Friday
    1.15,  # Saturday
    0.98,  # Sunday
])


# ============================================================
# 2. DAILY DEMAND GENERATION
# ============================================================

def generate_daily_sales(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate daily sales for five stores and six items.

    Item_06 is available only from 2022-07-01.
    Item_05 has deliberately low, intermittent demand.
    """

    rng = np.random.default_rng(seed)

    all_dates = pd.date_range(
        start=START_DATE,
        end=END_DATE,
        freq="D",
    )

    series_frames = []

    for store, store_factor in STORES.items():

        for item, parameters in ITEMS.items():

            base_demand, annual_growth, seasonal_amplitude, noise_sigma = (
                parameters
            )

            # The late-launch item has no records before launch.
            if item == LATE_LAUNCH_ITEM:
                dates = all_dates[all_dates >= LAUNCH_DATE]
            else:
                dates = all_dates

            # Calendar effects.
            weekday_effect = WEEKLY_FACTORS[dates.dayofweek]

            # Annual seasonality, with demand peaking around November.
            annual_effect = 1 + seasonal_amplitude * np.cos(
                2 * np.pi * (dates.dayofyear - 325) / 365.25
            )

            # Gradual annual trend.
            years_elapsed = (
                (dates - START_DATE).days / 365.25
            )

            trend_effect = (1 + annual_growth) ** years_elapsed

            # Lognormal noise with an approximate mean multiplier of one.
            random_effect = rng.lognormal(
                mean=-0.5 * noise_sigma**2,
                sigma=noise_sigma,
                size=len(dates),
            )

            expected_demand = (
                base_demand
                * store_factor
                * weekday_effect
                * annual_effect
                * trend_effect
                * random_effect
            )

            # Sales are nonnegative integer counts.
            units = rng.poisson(expected_demand)

            series_frames.append(
                pd.DataFrame({
                    "date": dates,
                    "store": store,
                    "item": item,
                    "units": units.astype(np.int64),
                })
            )

    daily = pd.concat(series_frames, ignore_index=True)

    daily = daily.sort_values(
        ["date", "store", "item"]
    ).reset_index(drop=True)

    return daily


# ============================================================
# 3. DATA VALIDATION
# ============================================================

def validate_daily_sales(daily: pd.DataFrame) -> dict:
    """Validate the generated dataset and summarize its coverage."""

    expected_columns = ["date", "store", "item", "units"]

    if daily.columns.tolist() != expected_columns:
        raise ValueError("Unexpected dataset columns.")

    if daily.isna().any().any():
        raise ValueError("The daily dataset contains missing values.")

    if not pd.api.types.is_integer_dtype(daily["units"]):
        raise TypeError("Units must have an integer data type.")

    if (daily["units"] < 0).any():
        raise ValueError("Negative sales were generated.")

    if not daily["date"].between(START_DATE, END_DATE).all():
        raise ValueError("Dates fall outside the requested period.")

    if daily.duplicated(["date", "store", "item"]).any():
        raise ValueError("Duplicate date-store-item records found.")

    expected_series = len(STORES) * len(ITEMS)

    actual_series = daily[["store", "item"]].drop_duplicates().shape[0]

    if actual_series != expected_series:
        raise ValueError(
            f"Expected {expected_series} series; found {actual_series}."
        )

    # Every item except Item_06 must have five complete years.
    month_counts = (
        daily.assign(month=daily["date"].dt.to_period("M"))
        .groupby(["store", "item"])["month"]
        .nunique()
    )

    for (store, item), months in month_counts.items():
        expected_months = 18 if item == LATE_LAUNCH_ITEM else 60

        if months != expected_months:
            raise ValueError(
                f"{store}/{item}: expected {expected_months} months, "
                f"found {months}."
            )

    # Confirm the new item starts on the specified date.
    launch_dates = daily.loc[
        daily["item"] == LATE_LAUNCH_ITEM, "date"
    ]

    if launch_dates.min() != LAUNCH_DATE:
        raise ValueError("The new item's launch date is incorrect.")

    # Monthly zero-sales check for the low-volume item.
    monthly = (
        daily.assign(month=daily["date"].dt.to_period("M"))
        .groupby(["store", "item", "month"], as_index=False)["units"]
        .sum()
    )

    low_volume_monthly = monthly[
        monthly["item"] == LOW_VOLUME_ITEM
    ]

    zero_sales_months = int(
        (low_volume_monthly["units"] == 0).sum()
    )

    if zero_sales_months == 0:
        raise ValueError(
            "The low-volume item did not produce any zero-sales months."
        )

    expected_daily_rows = (
        len(STORES) * (len(ITEMS) - 1) * len(
            pd.date_range(START_DATE, END_DATE, freq="D")
        )
        + len(STORES) * len(
            pd.date_range(LAUNCH_DATE, END_DATE, freq="D")
        )
    )

    if len(daily) != expected_daily_rows:
        raise ValueError(
            f"Expected {expected_daily_rows} daily rows, "
            f"found {len(daily)}."
        )

    return {
        "seed": RANDOM_SEED,
        "start_date": str(START_DATE.date()),
        "end_date": str(END_DATE.date()),
        "launch_date": str(LAUNCH_DATE.date()),
        "stores": len(STORES),
        "items": len(ITEMS),
        "store_item_series": actual_series,
        "daily_rows": len(daily),
        "unique_dates": int(daily["date"].nunique()),
        "total_units": int(daily["units"].sum()),
        "zero_unit_days": int((daily["units"] == 0).sum()),
        "low_volume_item": LOW_VOLUME_ITEM,
        "low_volume_zero_sales_months": zero_sales_months,
        "late_launch_item": LATE_LAUNCH_ITEM,
        "late_launch_observations": int(
            (daily["item"] == LATE_LAUNCH_ITEM).sum()
        ),
        "monthly_observations": int(len(monthly)),
    }


# ============================================================
# 4. SAVE OUTPUTS
# ============================================================

def main() -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("STOCKSIGHT - NILEMART DAILY SALES GENERATOR")
    print("=" * 65)

    daily = generate_daily_sales()

    summary = validate_daily_sales(daily)

    daily_path = OUTPUT_DIR / "nilemart_daily_sales.csv"
    summary_path = OUTPUT_DIR / "generator_summary.json"

    daily.to_csv(daily_path, index=False)

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nVALIDATION SUMMARY")
    print("-" * 65)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nFILES SAVED")
    print("-" * 65)
    print(daily_path)
    print(summary_path)

    print("\nData generation completed successfully.")


if __name__ == "__main__":
    main()