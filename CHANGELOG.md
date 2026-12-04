# Changelog

## 2026-12-04 — Repository documentation and quality-of-life update

- Expanded the README with the research scope, research questions, dataset fields, model inventory, setup instructions, recorded-results caveats, and research limitations.
- Added methodology, reproducibility, and results-interpretation documentation.
- Added a dataset validation utility with checks for required fields, date parsing, numeric values, negative case counts, duplicate state-month keys, and gaps in monthly sequences.
- Added curated result tables and figures based only on the dataset and metric CSVs already included in the repository.
- Added a `.gitignore` for local environments, caches, logs, and trained-model artefacts.
- Added a GitHub Actions workflow that runs the dataset validation script on pushes and pull requests.
- Preserved the original forecasting and ensemble scripts; model training logic and saved metrics were not silently changed or retrained.

## Scope note

This update improves presentation, documentation, and basic data-quality checks. It does not establish that all model experiments can be reproduced end-to-end. See `docs/REPRODUCIBILITY.md` for missing inputs and remaining verification work.
