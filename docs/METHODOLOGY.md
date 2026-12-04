# Methodology and analysis notes

## Data structure

The included analysis table is monthly and state-level, with dengue case counts and three climate covariates: temperature, humidity and precipitation. The file has 600 records, five state abbreviations and 120 monthly observations per state over 2015–2024.

The original repository scripts sort observations by state and month and construct 12-month input sequences. The individual neural-network scripts define chronological partitions in the source code (training before 2022, validation during 2022, and testing from 2023 onward). Confirm this split is applied consistently in every ensemble script before treating model comparisons as strictly comparable.

## Models in the original repository

### LSTM
A recurrent neural network intended to learn temporal dependencies from sequences of dengue and climate features.

### Transformer
An attention-based sequence model. The included implementation projects input features to a model dimension and applies Transformer encoder layers.

### DLinear
A decomposition-based linear forecasting architecture included as a neural forecasting baseline.

### Ensemble experiments
The repository contains pairwise and three-model stacking scripts. Stacking uses model predictions as inputs to a downstream regression model. To avoid information leakage, the meta-model must be trained using predictions generated out-of-sample on training data, not in-sample fitted predictions. Verify this detail in each script before reporting ensemble performance.

## Additional analyses

- Lagged Pearson correlation is calculated for lags 0 through 3 months for temperature, humidity and precipitation, separately for selected states.
- Sensitivity analysis compares model metrics before and after excluding two specified RS observations.
- Data visualisation scripts create plots of state-level monthly case counts, climate summaries, seasonal patterns and prediction comparisons.

Correlation is not causation. Monthly series may exhibit seasonality, autocorrelation and common trends, which can affect ordinary Pearson correlation and its p-values. The lagged analysis also performs multiple comparisons; interpret nominal p-values cautiously and consider a multiple-testing correction in a future revision.

## Evaluation

The repository's supplied baseline metric CSVs contain RMSE and MAE by state for LSTM, Transformer and DLinear. They do not include forecast dates, prediction rows, forecast horizon, or metric calculation details. The metrics can be displayed as recorded, but cannot be independently audited from these files alone.

For a complete academic report, retain a prediction-level table with at least:
- `state`
- `year_month`
- `actual`
- `predicted`
- `model`
- `forecast_horizon` (if relevant)

Then calculate metrics from that table using the same held-out dates for every model. Add a seasonal-naïve benchmark and, where appropriate, scaled metrics such as MASE or state-normalised errors to support comparisons across states with different case-count magnitudes.

## Reproducibility requirements

Record:
- Source and download date for dengue and climate datasets.
- Case definition and aggregation method.
- Climate variable units and spatial/temporal aggregation.
- Missing-data treatment.
- Exact chronological split and forecast horizon.
- Model architecture and hyperparameters.
- Random seeds, software versions and hardware.
- Whether saved metrics were produced by the current source code.
