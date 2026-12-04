# Dengue Forecasting in Brazil

**Time-series forecasting | Deep learning | Climate covariates | Ensemble learning**

This repository contains an experimental study of monthly dengue case forecasting across five Brazilian states (AM, BA, GO, RS and SP), using dengue counts and climate variables. The supplied modelling scripts implement LSTM, Transformer and DLinear approaches, alongside pairwise and stacked ensemble experiments.

> **Reproducibility note:** The original analysis scripts and supplied metric CSVs have been retained. This repository upgrade adds documentation, dependency guidance, data checks and visual summaries. It does not silently retrain models or claim that the existing metrics have been independently reproduced. The prediction files and all raw source datasets needed to rerun every experiment were not included in the uploaded repository archive.

## Research questions

1. How do monthly dengue case patterns vary across the five included states?
2. How do the supplied LSTM, Transformer and DLinear results compare by state?
3. Do ensemble approaches provide a useful avenue for combining model predictions?
4. How are the included climate variables associated with dengue counts at contemporaneous and lagged time points?

These are exploratory research questions. Correlation does not establish causation, and the results should not be interpreted as operational public-health forecasts without further validation.

## Dataset included

`Brazil_Final_Dataset.csv` contains 600 rows and six columns:

| Field | Description |
|---|---|
| `state` | State abbreviation |
| `year_month` | Monthly date |
| `dengue_cases` | Dengue case count |
| `temperature` | Temperature measure (source/unit should be documented) |
| `humidity` | Humidity measure (source/unit should be documented) |
| `precipitation` | Precipitation measure (source/unit should be documented) |

The included file covers 5 states and 120 monthly periods per state, from January 2015 through December 2024. Confirm the original source, case definition, climate-data units, missing-data handling and aggregation method before treating this as a fully documented public dataset.

### Existing metric files

The repository includes `lstm_metrics.csv`, `transformer_metrics.csv` and `dlinear_metrics.csv`, each with RMSE and MAE by state. These are **previously saved outputs supplied with the project**. Their evaluation dates, exact prediction generation procedure and aggregation details are not encoded in the CSV files. They are therefore presented as recorded results, not independently verified results.

The charts in `results/figures/` visualise these supplied metrics. Lowest recorded RMSE by state is summarised in `results/tables/lowest_recorded_rmse_by_state.csv`. Model comparisons across states should be interpreted carefully because case-count scales differ substantially between states.

## Repository contents

```text
.
├── Brazil_Final_Dataset.csv
├── data_visualisations.py
├── dlinear_model.py
├── lstm_model.py
├── transformer_model.py
├── ensemble_pairwise_models.py
├── stacking_all_three.py
├── stacking_lstm_dlinear.py
├── stacking_lstm_transformer.py
├── stacking_transformer_dlinear.py
├── lagged_correlation_analysis.py
├── sensitivity_analysis.py
├── merge_datasets.py
├── monthly_cases.py
├── normalize_data.py
├── results/
│   ├── figures/
│   └── tables/
├── docs/
├── requirements.txt
└── .gitignore
```

The original scripts are kept at the repository root to avoid breaking their existing relative file paths. Some scripts expect additional files or folders (for example, train/validation/test CSVs, prediction CSVs, or source datasets) that were not present in the uploaded archive. See `docs/REPRODUCIBILITY.md`.

## Quick start

Python 3.10–3.11 is a sensible starting point. PyTorch installation can vary by operating system and hardware; use the official PyTorch installation selector if the standard package install is unsuitable.

```bash
git clone https://github.com/sylashahid23/dengue-forecasting-brazil.git
cd dengue-forecasting-brazil

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the data validation and descriptive visualisation scripts:

```bash
python validate_dataset.py
python data_visualisations.py
```

The modelling scripts are standalone research scripts and should be run only after their expected inputs and output directories have been prepared. They may require substantial training time.

## Modelling approach

- **LSTM:** recurrent neural network for sequential dependencies.
- **Transformer:** attention-based sequence model.
- **DLinear:** decomposition-based linear forecasting architecture.
- **Ensembles:** pairwise and stacked combinations of model predictions.
- **Lagged correlation:** Pearson correlations between climate variables shifted by 0–3 months and dengue cases, separately by state.
- **Sensitivity analysis:** compares supplied model prediction errors under the specified observation-exclusion scenario.

See `docs/METHODOLOGY.md` for the workflow and methodological cautions.

## Current recorded results

The included baseline metric files show that the model with the lowest supplied RMSE differs by state:

| State | Lowest recorded RMSE model |
|---|---|
| AM | LSTM |\n| BA | LSTM |\n| GO | DLINEAR |\n| RS | LSTM |\n| SP | DLINEAR |

This is a descriptive comparison of the provided metric CSVs only. It is not evidence that one architecture is universally superior. See the state-level metric table and charts in `results/`.

## Important limitations and next steps

- Confirm provenance, definitions and units for all dataset variables.
- Add the source datasets and documented preprocessing steps if they may legally be redistributed.
- Record the exact train/validation/test periods, forecast horizon and evaluation protocol.
- Save prediction-level outputs with state, timestamp, actual and predicted values.
- Report uncertainty and use suitable temporal validation; avoid random train/test splitting for time series.
- Compare against simple baselines (for example, seasonal naïve) before claiming deep-learning improvement.
- Review lagged-correlation multiple testing and temporal dependence before interpreting p-values.
- Document package versions, hardware, random seeds and model hyperparameters.
- Do not describe the work as a validated early-warning system without external and prospective validation.

## Citation

If you use this repository, cite the repository URL and include the dataset/source citations once the original data sources and study authorship details have been confirmed. Do not invent a publication reference.

## License

The repository includes an MIT license template. Confirm that you own or have permission to license the code and redistribute the data before making the repository public. The dataset may have separate terms from the code.
