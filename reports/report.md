# StockSight Demand Forecasting — Final Report

**Project:** NileMart Monthly Demand Forecasting  
**Forecast horizon:** January–June 2024  
**Evaluation period:** July–December 2023

## 1. Executive summary

StockSight forecasts monthly product demand across five stores and six items. The synthetic dataset contains 30 store-item series, covering January 2019 to December 2023. One item launches in July 2022, while another represents low-volume intermittent demand.

The selected champion is an additive Holt-Winters policy with damped trend and 12-month seasonality. It uses seasonal-naive fallback when a series has 12–23 months of history, and naive fallback when it has fewer than 12 months.

On the untouched six-month holdout, the champion achieved a mean MAE of **13.181 units**, compared with **15.294 units** for seasonal naive, a **13.8% reduction**. Both methods achieved 73.9% observed interval coverage.

## 2. Data and methodology

A seeded generator (`random_state = 42`) created daily integer demand with store and item volume differences, trend, weekly and annual seasonality, and multiplicative noise. It also introduced intermittent zero-demand months and a late product launch.

Daily sales were aggregated into a 30-series monthly panel with 60 calendar months. The panel contains 1,800 rows, including 210 pre-launch observations correctly retained as missing rather than converted to zero. All active daily and monthly periods passed completeness checks.

KMeans clustering used standardized development-only features: log mean demand, coefficient of variation, zero share, trend and seasonal strength. Two clusters were selected for business interpretability and stability: 25 regular-demand series and five intermittent-demand series. The five-seed stability check achieved a mean adjusted Rand index of 1.00.

Model evaluation used three expanding-window, six-month backtests. The final holdout (July–December 2023) was excluded from model selection. Methods included naive and seasonal-naive baselines, Holt-Winters, SARIMA on six representative series, and pooled recursive LightGBM using level and year-over-year-change targets.

## 3. Model comparison and final holdout

Holt-Winters beat seasonal naive in all three development folds for both clusters. Its MAE improvement ranged from 13.4% to 20.2% for regular demand and from 6.3% to 16.0% for intermittent demand. LightGBM was less consistent, while selected SARIMA models showed residual autocorrelation for several regular-demand series.

| Holdout metric | Champion policy | Seasonal naive |
|---|---:|---:|
| Mean MAE (units) | **13.181** | 15.294 |
| Mean sMAPE | 22.226% | 24.940% |
| Mean bias (units) | -1.604 | -1.650 |
| Observed 80% interval coverage | 73.9% | 73.9% |
| Mean interval width (units) | 37.475 | 40.589 |

The champion reduced mean MAE by 13.8%. Negative bias indicates slight underforecasting. Coverage was below the nominal 80% target, so the prediction intervals should be treated as useful uncertainty estimates rather than guaranteed 80% coverage.

## 4. Forecast output and business recommendation

The final refit produced **180 forecasts** for January–June 2024, one for each of the 30 series in each of six months. Twenty-five series use fitted Holt-Winters. The five late-launched Item_06 series use seasonal-naive fallback because only 18 months of history are available.

Use the forecasts as monthly planning estimates, not fixed purchase commitments. Review intermittent products separately and retain safety stock decisions appropriate to their uncertain demand.

**Regular-demand example**

![Regular demand fan chart](figures/fan_chart_regular_demand.png)

**Intermittent-demand example**

![Intermittent demand fan chart](figures/fan_chart_intermittent_demand.png)

## 5. Limitations

1. The dataset is synthetic; its patterns and model performance may not represent actual retail operations.
2. The final holdout covers only six months, so the measured improvement may not persist across different demand conditions.
3. Intermittent demand contains many zero or near-zero observations, making sMAPE unstable and model rankings sensitive to a small number of sales.
4. Observed interval coverage was 73.9%, below the nominal 80%; calibration pools are limited and sometimes combine forecast horizons.
5. Newly launched products have limited history and require fallback methods rather than a fully fitted seasonal model.

**Reproducibility:** Fixed random seed 42. Run instructions, dependencies, tests and output definitions are provided in `README.md`.