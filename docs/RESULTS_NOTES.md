# Results: interpretation notes

The supplied `*_metrics.csv` files report RMSE and MAE for five states and three baseline models. The accompanying charts and CSV summaries reproduce those values for easier inspection.

The lowest recorded RMSE model in the supplied files is:
- AM: LSTM
- BA: LSTM
- GO: DLinear
- RS: LSTM
- SP: DLinear

These state-specific winners are based only on the metric files included in the repository snapshot. The files do not document the evaluation window or prediction generation details, so these comparisons should be described as preliminary recorded results rather than independently validated findings.

Raw RMSE and MAE values are affected by the scale of dengue counts. Comparing values between states is therefore not equivalent to comparing relative forecasting quality. Use state-wise comparisons, common test periods and additional scale-aware metrics where justified.
