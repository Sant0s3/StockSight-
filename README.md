# StockSight — NileMart Demand Forecaster

A reproducible monthly demand forecasting project covering 30 store-item series across five stores and six items.

## Project overview

StockSight generates synthetic daily retail demand, aggregates it into a monthly panel, identifies demand-behavior groups, evaluates forecasting methods through expanding-window backtesting, calibrates prediction intervals, and produces a six-month forecast.

**Forecast period:** January–June 2024  
**Historical period:** January 2019–December 2023  
**Random seed:** 42  
**Final champion:** Holt-Winters policy with history-based fallbacks

## Dataset

The primary dataset is generated locally by `src/data_generator.py`. It contains:

- Five stores and six items, giving 30 store-item series.
- Daily observations from 2019-01-01 to 2023-12-31.
- Different store and item demand levels.
- Trend, weekly seasonality, annual seasonality and random variation.
- One low-volume intermittent item with zero-sales months.
- One item launched on 2022-07-01.

The monthly panel contains 1,800 rows: 30 series × 60 calendar months. Pre-launch periods are retained as missing demand, not treated as zero sales.

An additional UCI Online Retail workbook is stored under `data/reference/`. It is an auxiliary reference dataset and is not used to train or evaluate the synthetic NileMart forecasting models. Credit: Chen, D. (2015), UCI Online Retail dataset, DOI: 10.24432/C5BW33, CC BY 4.0.

## Repository structure

```text
StockSight/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   ├── processed/
│   └── reference/
├── src/
│   ├── data_generator.py
│   ├── monthly_processing.py
│   ├── clustering.py
│   ├── backtesting.py
│   ├── exponential_smoothing.py
│   ├── sarima.py
│   ├── lightgbm_model.py
│   ├── interval_calibration.py
│   ├── final_forecasting.py
│   └── create_figures.py
├── tests/
│   └── test_leakage.py
├── outputs/
│   ├── figures/
│   └── [generated CSV and JSON results]
└── reports/
    ├── report.md
    └── figures/
        ├── fan_chart_regular_demand.png
        └── fan_chart_intermittent_demand.png
```

## Installation

Use Python 3.11.

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install the pinned dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Reproducing the project

Run commands from the project root, in this order:

```bash
python src/data_generator.py
python src/monthly_processing.py
python src/clustering.py
python src/backtesting.py
python src/exponential_smoothing.py
python src/sarima.py
python src/lightgbm_model.py
python -m unittest discover -s tests -v
python src/interval_calibration.py
python src/final_forecasting.py
python src/create_figures.py
```

The pipeline generates the raw daily data, monthly panel, clustering outputs, backtest predictions, model metrics, interval evaluation, final holdout evaluation, future forecasts and fan charts.

The forecasting scripts assume that earlier pipeline outputs exist. Running them out of sequence may result in missing-file errors.

## Data processing and clustering

Daily data is aggregated to calendar month-start totals. Completeness audits check daily coverage and monthly observations. Pre-launch periods are not converted to zero.

Clustering uses development data only, ending 2023-06-01. Per-series features include log mean demand, coefficient of variation, zero-sales share, trend and seasonal strength. Features are median-imputed and standardized before KMeans.

Two clusters are retained for business interpretability:

- Cluster 0: 25 regular-demand series.
- Cluster 1: five intermittent-demand series.

The two-cluster solution was selected for its interpretable separation and stable assignments. Its mean adjusted Rand index across five tested seeds was 1.00.

## Forecast evaluation

The final six-month holdout, July–December 2023, is excluded from model selection and development backtesting.

Three expanding-window folds are used:

| Fold | Training ends | Validation period |
|---|---|---|
| 1 | December 2021 | January–June 2022 |
| 2 | June 2022 | July–December 2022 |
| 3 | December 2022 | January–June 2023 |

The evaluated approaches are:

- Naive and seasonal-naive baselines.
- Additive Holt-Winters with damped trend and 12-month seasonality.
- SARIMA on six representative series from both clusters.
- A pooled recursive LightGBM model using level and year-over-year-change targets.

Metrics include MAE, sMAPE, bias and MAE ratio to seasonal naive. Percentage metrics are interpreted cautiously for intermittent series because actual demand can be zero or close to zero.

## Champion policy

The selected champion policy is based on development backtest results:

- At least 24 observations: additive Holt-Winters with damped trend and additive 12-month seasonality.
- 12–23 observations: seasonal-naive fallback.
- Fewer than 12 observations: naive fallback.
- If Holt-Winters fitting fails: use seasonal naive when possible, otherwise naive.

Holt-Winters beat seasonal naive in all three development folds for both clusters. It was therefore retained as the champion policy for final evaluation.

## Prediction intervals

Empirical 80% intervals use the 10th and 90th percentiles of out-of-fold forecast errors. The calibration hierarchy pools by method, cluster and forecast horizon, relaxing the grouping when sample counts are insufficient.

For backtest evaluation, only errors from earlier folds are used to calibrate each fold. Fold 1 has no earlier out-of-fold calibration data, so empirical intervals are unavailable for that fold. SARIMA uses Statsmodels model-based prediction intervals.

Negative interval bounds are clipped to zero because demand cannot be negative. Calibration sample size and pooling level are stored with the interval outputs.

Observed holdout interval coverage was 73.9%, below the nominal 80% target. This limitation is reported rather than hidden.

## Final results

The final holdout comparison produced:

| Metric | Champion policy | Seasonal naive |
|---|---:|---:|
| Mean MAE | 13.181 | 15.294 |
| Mean sMAPE | 22.226% | 24.940% |
| Mean bias | -1.604 | -1.650 |
| Interval coverage | 73.9% | 73.9% |
| Mean interval width | 37.475 | 40.589 |

The champion reduced mean holdout MAE by approximately 13.8%.

The final future file contains 180 forecasts: 30 series × six months, covering January–June 2024.

## Leakage and validation tests

Run:

```bash
python -m unittest discover -s tests -v
```

The five automated tests check:

1. Future target changes do not alter historical features.
2. An intentionally unshifted rolling feature is detected.
3. Recursive forecasts do not use actual future validation targets.
4. Backtest training and validation windows do not overlap or enter the final holdout.
5. The development data loader excludes the final holdout.

The tests passed during project execution.

## Main output files

| Output | Description |
|---|---|
| `outputs/baseline_metrics.csv` | Baseline errors by fold and series |
| `outputs/holt_winters_metrics.csv` | Holt-Winters errors and fallback information |
| `outputs/sarima_metrics.csv` | SARIMA evaluation for selected series |
| `outputs/lightgbm_metrics.csv` | LightGBM strategy comparison |
| `outputs/interval_evaluation.csv` | Observed interval coverage and width |
| `outputs/holdout_results.csv` | Final holdout forecasts and intervals |
| `outputs/holdout_metrics.csv` | Holdout metrics by series and method |
| `outputs/forecast_future.csv` | January–June 2024 forecasts |
| `reports/report.md` | Final business report and fan charts |

## Limitations

The demand data is synthetic and does not establish performance on real retail sales. The final holdout covers only six months. Intermittent demand makes percentage metrics unstable. Interval calibration uses limited pooled out-of-fold residuals and did not achieve nominal 80% coverage on the final holdout. Newly launched products have limited history and therefore use simpler fallback forecasts.

## AI assistance and verification log

AI assistance was used for code suggestions, implementation guidance, debugging and methodological review. The following suggestions were checked by running the project scripts and inspecting their outputs:

| Suggested work | Verification performed | Outcome |
|---|---|---|
| Seeded demand generator with seasonality, intermittent demand and a late launch | Ran generator and inspected its JSON summary, data shape, date range and demand values | Generation and validation completed |
| Monthly aggregation and pre-launch handling | Ran monthly processing and checked daily-coverage and monthly-completeness audits | Active periods complete; pre-launch demand retained as missing |
| KMeans features and cluster selection | Inspected silhouette scores, seed stability and cluster assignments | Two interpretable, stable clusters selected |
| Expanding-window baselines and model comparisons | Executed three backtest folds and compared matched series | Seasonal naive, Holt-Winters, SARIMA and LightGBM results recorded |
| Recursive LightGBM and leakage checks | Ran five automated unit tests, including a deliberately leaky rolling feature | All five tests passed |
| Empirical interval calibration | Checked residual sign convention, pooling logic, coverage and interval width | Formula corrected and intervals regenerated; below-target holdout coverage reported |
| Final champion policy and future forecasts | Executed final holdout and future forecasting scripts; checked row counts, duplicates and interval ordering | Final outputs generated and integrity checks passed |

All reported model results are from the executed project outputs. AI-generated suggestions were not treated as experimental evidence until checked against the generated data or test results.