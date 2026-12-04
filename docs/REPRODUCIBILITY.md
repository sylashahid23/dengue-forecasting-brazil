# Reproducing the project

## Files available in the uploaded repository snapshot

The snapshot contains:
- `Brazil_Final_Dataset.csv`
- Three baseline metric files (LSTM, Transformer and DLinear)
- Original Python scripts for model training, ensembles, data preparation and analysis.

## Inputs referenced but not included in the snapshot

Some scripts refer to files that are not present in this archive, including:
- `State_Dengue_Monthly.csv`
- `Climate_Monthly.csv`
- `train.csv`
- `validation.csv`
- `test.csv`
- model prediction files under `results/` (for example `lstm_predictions.csv`)
- other intermediate CSVs produced during the original workflow.

Consequently, the full data-ingestion, preprocessing, sensitivity-analysis and ensemble workflow cannot be run end-to-end from this snapshot alone.

## Working directory

Several original scripts use relative paths such as `Brazil_Final_Dataset.csv`, `../Brazil_Final_Dataset.csv` and `results/...`. They were written for different working-directory assumptions. Run each script from the directory expected by its path comments, or revise the paths to be based on `Path(__file__).resolve().parent` before combining them into a single automated pipeline.

## Recommended reproduction sequence

1. Verify the source and license of the included final dataset.
2. Obtain the missing source/intermediate data files, if permitted.
3. Run `python validate_dataset.py`.
4. Recreate the chronological train/validation/test partitions.
5. Run the LSTM, Transformer and DLinear experiments.
6. Save test predictions with state, month, actual and predicted columns.
7. Run ensemble experiments using leakage-safe out-of-fold/meta-training predictions.
8. Recalculate all metrics from a common held-out test period.
9. Run the lagged-correlation and sensitivity analyses after checking their input files and assumptions.
10. Archive package versions, configuration, seeds and generated outputs.

Do not claim exact reproduction until the above steps have been completed successfully.
