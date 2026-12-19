
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

MONTHLY_PATH = ROOT / "data" / "processed" / "nilemart_monthly_sales.csv"
FUTURE_PATH = ROOT / "outputs" / "forecast_future.csv"

FIGURES_DIR = ROOT / "reports" / "figures"

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# One regular-demand series and one intermittent-demand series.
SELECTED_SERIES = [
    {
        "store": "Store_03",
        "item": "Item_03",
        "description": "Regular demand",
        "filename": "fan_chart_regular_demand.png",
    },
    {
        "store": "Store_03",
        "item": "Item_05",
        "description": "Intermittent demand",
        "filename": "fan_chart_intermittent_demand.png",
    },
]


def create_fan_chart(
    monthly,
    future,
    config,
):

    store = config["store"]
    item = config["item"]

    history = monthly[
        (monthly["store"] == store)
        & (monthly["item"] == item)
        & (monthly["is_active"])
        & (monthly["units"].notna())
    ].sort_values("month")

    forecast = future[
        (future["store"] == store)
        & (future["item"] == item)
    ].sort_values("month")

    if history.empty:
        raise ValueError(
            f"No historical data for {store}, {item}."
        )

    if len(forecast) != 6:
        raise ValueError(
            f"Expected six future forecasts for {store}, {item}."
        )

    if forecast["lower_80"].isna().any():
        raise ValueError("Missing lower prediction bounds.")

    if forecast["upper_80"].isna().any():
        raise ValueError("Missing upper prediction bounds.")

    fig, ax = plt.subplots(
        figsize=(11, 5.5)
    )

    # Historical actual demand.
    ax.plot(
        history["month"],
        history["units"],
        label="Historical monthly demand",
        linewidth=1.7,
    )

    # Future point forecast.
    ax.plot(
        forecast["month"],
        forecast["forecast"],
        label="2024 point forecast",
        marker="o",
        linewidth=2,
    )

    # 80% prediction interval.
    ax.fill_between(
        forecast["month"],
        forecast["lower_80"],
        forecast["upper_80"],
        alpha=0.22,
        label="80% prediction interval",
    )

    # Forecast boundary.
    ax.axvline(
        pd.Timestamp("2024-01-01"),
        linestyle="--",
        linewidth=1,
        label="Forecast begins",
    )

    ax.set_title(
        f"{store} – {item}: {config['description']}",
        fontsize=13,
    )

    ax.set_xlabel("Month")
    ax.set_ylabel("Units sold")

    ax.grid(
        True,
        alpha=0.25,
    )

    ax.legend(
        loc="best",
        fontsize=9,
    )

    fig.autofmt_xdate()

    fig.tight_layout()

    output_path = (
        FIGURES_DIR / config["filename"]
    )

    fig.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Created: {output_path}"
    )

    print(
        f"Historical observations: {len(history)}"
    )

    print(
        f"Forecast observations: {len(forecast)}"
    )


def main():

    monthly = pd.read_csv(
        MONTHLY_PATH,
        parse_dates=["month"],
    )

    monthly["is_active"] = (
        monthly["is_active"]
        .astype(str)
        .str.lower()
        .map({
            "true": True,
            "false": False,
        })
    )

    future = pd.read_csv(
        FUTURE_PATH,
        parse_dates=["month"],
    )

    for config in SELECTED_SERIES:

        create_fan_chart(
            monthly=monthly,
            future=future,
            config=config,
        )

    print("\nFan chart generation completed.")


if __name__ == "__main__":
    main()
