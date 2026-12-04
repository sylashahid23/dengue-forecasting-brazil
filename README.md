# Dengue Forecasting in Brazil

![Dataset validation](https://github.com/sylashahid23/dengue-forecasting-brazil/actions/workflows/validate-data.yml/badge.svg)

**Time-series forecasting · Deep learning · Climate covariates · Ensemble learning**

This repository explores monthly dengue case forecasting across five Brazilian states (AM, BA, GO, RS and SP), using dengue counts and climate variables. The original modelling scripts include LSTM, Transformer and DLinear approaches, plus pairwise and stacked ensemble experiments.

> **Reproducibility status:** The original modelling scripts and recorded metric CSVs are retained. This repository documents the available data and workflow, adds validation and result summaries, and identifies missing inputs required for full reproduction. The saved model metrics have not been independently regenerated as part of this documentation update.

## Research questions

1. How do monthly dengue case patterns vary across the five included states?
2. How do the recorded LSTM, Transformer and DLinear metrics compare within each state?
3. Do pairwise and stacked ensemble approaches offer a useful way to combine model predictions?
4. How are the included climate variables associated with dengue counts at contemporaneous and lagged time points?

These are exploratory questions. Correlation does not establish causation, and the models should not be interpreted as operational public-health forecasts without external validation.

## Dataset

The included `Brazil_Final_Dataset.csv` has 600 rows and six columns:

| Variable | Description |
|---|---|
| `state` | Brazilian state abbreviation |
| `year_month` | Monthly observation date |
| `dengue_cases` | Recorded dengue case count |
| `temperature` | Temperature measure; source and unit need confirmation |
| `humidity` | Humidity measure; source and unit need confirmation |
| `precipitation` | Precipitation measure; source and unit need confirmation |

The file contains five states and 120 monthly observations per state, covering January 2015–December 2024. Before interpreting the data as a fully documented research dataset, confirm the original data sources, case definition, measurement units, spatial aggregation, missing-data handling and redistribution permissions.

## Exploratory visualisations

### Monthly dengue cases by state

![Monthly dengue cases by state](results/figures/monthly_cases_by_state.png)

### Recorded model error comparison

These figures display the RMSE and MAE values in the supplied model metric CSVs. They are recorded outputs, not independently regenerated estimates.

![RMSE by state](results/figures/rmse_by_state.png)

![MAE by state](results/figures/mae_by_state.png)

## Models and analyses

- **LSTM:** recurrent neural network for temporal dependencies.
- **Transformer:** attention-based sequence model.
- **DLinear:** decomposition-based linear forecasting architecture.
- **Ensembles:** pairwise and three-model stacking experiments.
- **Lagged correlation:** climate/dengue Pearson correlations at lags 0–3 months.
- **Sensitivity analysis:** comparison under the observation-exclusion scenario encoded in the original script.

The original scripts remain at the repository root to avoid breaking relative file paths. See [methodology](docs/METHODOLOGY.md) and [reproducibility notes](docs/REPRODUCIBILITY.md).

## Recorded baseline metrics

The repository contains `lstm_metrics.csv`, `transformer_metrics.csv` and `dlinear_metrics.csv`, reporting RMSE and MAE by state. The CSV files do not identify the evaluation dates, forecast horizon, prediction rows or full metric-generation procedure. Treat these as **previously saved results**, not independently audited estimates.

The lowest recorded RMSE per state in these three metric files is:

| State | Lowest recorded RMSE |
|---|---|
| AM | LSTM |
| BA | LSTM |
| GO | DLinear |
| RS | LSTM |
| SP | DLinear |

These are within-state comparisons only. Raw RMSE and MAE are scale-dependent, so values should not be compared directly across states with very different case counts. The tables and figures under `results/` visualise the supplied metrics.

## Repository structure

```text
.
├── Brazil_Final_Dataset.csv
├── data/                         # Additional data inputs, if supplied
├── docs/
│   ├── METHODOLOGY.md
│   ├── REPRODUCIBILITY.md
│   └── RESULTS_NOTES.md
├── results/
│   ├── figures/
│   └── tables/
├── data_visualisations.py
├── validate_dataset.py
├── merge_datasets.py
├── monthly_cases.py
├── normalize_data.py
├── lstm_model.py
├── transformer_model.py
├── dlinear_model.py
├── ensemble_pairwise_models.py
├── stacking_*.py
├── lagged_correlation_analysis.py
├── sensitivity_analysis.py
├── requirements.txt
└── CHANGELOG.md
```

## Setup

Python 3.10–3.11 is a practical starting point. PyTorch installation can depend on operating system and hardware. For a compatible CPU/GPU build, use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

```bash
git clone https://github.com/sylashahid23/dengue-forecasting-brazil.git
cd dengue-forecasting-brazil

python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\\Scripts\\activate       # Windows PowerShell

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Validate the included dataset:

```bash
python validate_dataset.py
```

Generate the descriptive plots:

```bash
python data_visualisations.py
```

The original model scripts are standalone experiments. Some require intermediate files or prediction outputs that are not included in the current repository snapshot. Review [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) before attempting to run the full workflow.

## Limitations and next steps

- Confirm and cite the original dengue and climate data sources, case definition, climate units and aggregation method.
- Record the exact train/validation/test dates and forecast horizon consistently across every model.
- Save prediction-level outputs (`state`, `year_month`, `actual`, `predicted`, `model`) so all metrics can be recalculated on the same held-out period.
- Verify that ensemble meta-models are trained on out-of-sample base-model predictions to avoid leakage.
- Add a seasonal-naïve benchmark and consider scale-aware metrics for comparisons across states.
- Review temporal dependence, seasonality and multiple testing in lagged-correlation analyses.
- Record random seeds, model hyperparameters, package versions and hardware.
- Do not claim a validated early-warning system without external and prospective validation.

## Citation and licensing

Cite this repository and the original data sources in any downstream work. The source data citations and ownership/redistribution terms should be added once confirmed. The repository's code license does not automatically grant permission to redistribute third-party data.
