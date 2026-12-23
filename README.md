#live Link
https://salesforcasting-fromvaishali.streamlit.app

# SalesIQ — Sales Intelligence & Forecasting

SalesIQ helps retail planners compare historical revenue, inspect seasonal patterns, and prepare a short-term revenue plan. It runs locally with the supplied Superstore snapshot. No API keys, training jobs or Colab session are needed.

## Run on macOS

From the project directory, use the existing environment.

```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m streamlit run app.py
```

Open [SalesIQ](http://127.0.0.1:8501). The server binds to loopback. Stop it with Ctrl+C before restarting.

For a fresh checkout with Homebrew, run these setup commands first.

```sh
brew install python@3.12 libomp
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
unzip -n sales_forecasting_artifacts.zip -d artifacts
```

The original files stay at the project root. Only the extracted model is loaded. Its SHA-256 must match the trusted original before Joblib deserialization. Never substitute an untrusted pickle. For an intentional model update, independently verify the source, update the digest in salesiq/data.py, replace the matching exports together, restart to clear cached results and rerun the tests. A missing OpenMP library on macOS requires Homebrew libomp.

## Data and application structure

Superstore.csv has 9,994 order lines and 21 columns. Order dates use day-month-year and the file uses Latin-1. The notebook sums Sales by order date, fills missing dates with zero and retains large sales events. The resulting 1,458 calendar days run from 4 January 2011 through 31 December 2014 and total $2,297,200.86. January 2011 is partial. Exported dates use ISO year-month-day.

| Module | Responsibility |
| --- | --- |
| app.py and .streamlit/config.toml | Navigation, error boundary, local server and theme |
| salesiq/data.py | Cached CSV and metadata reads, notebook HTML extraction, trusted model resource |
| salesiq/core.py | UI-independent validation, feature generation, recursion and metrics |
| salesiq/ui.py | Shared Plotly charts, KPI cards and horizon controls |
| salesiq/views.py | Executive overview, forecasting, deterministic planning advice |
| salesiq/history.py | Historical filters, trends, outliers, profitability and mix |
| salesiq/performance.py | Holdout diagnostics, experiments and feature gain |
| tests/ | Artifact regression and Streamlit interaction checks |

The five pages share a single validated history. Historical filters reconstruct the selected slice from transactions and keep zero days. They never change the aggregate forecast. Weekly totals end Sunday. Calendar periods at the edges can be partial. The download follows the selected interval and includes cumulative dollars.

## Method and model choice

The notebook split the series chronologically into 1,278 initial training days, 90 validation days and 90 independent test days. Each evaluation uses three expanding windows. The model forecasts 30 days before the next block of actuals is added. Test predictions come from the original evaluation export. The deployed estimator was fitted on the entire history for subsequent forecasts.

Validation RMSE fell from $2,430.92 with L2 to $2,340.86 with Pseudo-Huber and $2,285.49 after tuning. Removing nine raw calendar fields lowered RMSE to $2,217.94. The dashboard reads the notebook's saved objective, fold, tuning, ablation and blend tables without executing cells. Only the top ten tuning and blend candidates are tabulated. Direct XGBoost scored $2,658.77. The best blend assigned 100% to recursive XGBoost.

The final model uses 300 trees, learning rate 0.03, depth 4, minimum child weight 5, full row and column sampling, alpha 0.1 and lambda 5. The 33 retained features represent a 21.43% reduction from 42. They include eight lags, trailing mean, sample standard deviation, median, maximum and minimum over 7, 14, 30 and 90 days, sine and cosine pairs for weekday and zero-based month, and elapsed days. Each step uses prior values only, orders inputs according to the bundle and appends the nonnegative estimate. The first time index is 1,458.

| Evaluation | RMSE | MAE | WAPE | Signed bias | RMSE improvement over weekday average |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | $2,217.94 | $1,571.95 | 73.89% | −7.83% | 5.42% |
| Independent test | $2,989.17 | $2,043.21 | 66.37% | −21.98% | 6.70% |

Bias uses predicted minus actual revenue divided by actual revenue in aggregate. SARIMA achieved a slightly better test RMSE of $2,956.51 but a higher validation RMSE of $2,285.06 and greater absolute test bias at −31.09%. The original validation-based choice remains fixed. The weekday baseline also had slightly lower test MAE and WAPE than XGBoost.

## Verification and limitations

The 60-day replay checks every daily value against future_forecast.csv within $0.001. This verifies implementation consistency. Independent evaluation covered 30-day windows only. Forecasts start on 1 January 2015 and extend through 1 March 2015 at most. Recursive errors may compound and spikes can be missed. Treat projections as planning inputs, especially given test underforecasting. No calibrated intervals or product-level demand estimates are available. Gain measures model usage, not causality.

For screenshots, open each page at desktop width, wait for charts to render and press Shift+Command+4 on macOS. Capture the overview, a 30-day forecast, a historical filter, the independent test tab and the planning summary. Keep the date caption and applicable warnings visible.

Future improvements include rolling 60-day backtests, calibrated intervals from held-out residuals, promotion and holiday inputs known at forecast time, and monitoring forecast errors as new actuals arrive.
