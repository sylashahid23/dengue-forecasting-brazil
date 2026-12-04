"""Validate the included monthly state-level dengue dataset.

Run from any working directory:
    python validate_dataset.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Brazil_Final_Dataset.csv"
REQUIRED_COLUMNS = {
    "state",
    "year_month",
    "dengue_cases",
    "temperature",
    "humidity",
    "precipitation",
}
NUMERIC_COLUMNS = ["dengue_cases", "temperature", "humidity", "precipitation"]


def main() -> None:
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")

    df = pd.read_csv(DATA)
    missing_columns = REQUIRED_COLUMNS.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    # Standardise dates and check that every date can be interpreted.
    df["year_month"] = pd.to_datetime(df["year_month"], errors="coerce")
    invalid_dates = int(df["year_month"].isna().sum())
    if invalid_dates:
        raise ValueError(f"{invalid_dates} year_month values could not be parsed.")

    # Convert expected numeric fields explicitly rather than relying on
    # pandas' inferred types. Non-empty, non-numeric values are rejected.
    for column in NUMERIC_COLUMNS:
        original = df[column]
        converted = pd.to_numeric(original, errors="coerce")
        invalid_numeric = int((original.notna() & converted.isna()).sum())
        if invalid_numeric:
            raise ValueError(
                f"{column} contains {invalid_numeric} non-numeric value(s)."
            )
        df[column] = converted

    if df["state"].isna().any() or (df["state"].astype(str).str.strip() == "").any():
        raise ValueError("The state column contains blank values.")

    if (df["dengue_cases"].dropna() < 0).any():
        raise ValueError("Dengue case counts should not be negative.")

    duplicate_count = int(df.duplicated(["state", "year_month"]).sum())
    if duplicate_count:
        raise ValueError(
            f"Found {duplicate_count} duplicate state-month observation(s)."
        )

    print(f"Dataset: {DATA.name}")
    print(f"Rows: {len(df):,}")
    states = sorted(df["state"].astype(str).str.strip().unique().tolist())
    print(f"States ({len(states)}): {', '.join(states)}")
    print(
        "Date range: "
        f"{df['year_month'].min():%Y-%m} to {df['year_month'].max():%Y-%m}"
    )
    print("Missing values by column:")
    print(df[list(REQUIRED_COLUMNS)].isna().sum().to_string())

    # Report possible gaps in each state's monthly sequence. A gap is a
    # warning rather than a failure because some studies intentionally omit
    # periods and should document that decision.
    gaps = []
    for state, group in df.groupby("state"):
        months = group["year_month"].dt.to_period("M").sort_values()
        if months.empty:
            continue
        expected = pd.period_range(months.min(), months.max(), freq="M")
        absent = expected.difference(months)
        if len(absent):
            gaps.append(f"{state}: {len(absent)} missing month(s)")

    if gaps:
        print("WARNING: monthly gaps detected:")
        for item in gaps:
            print(f"  - {item}")
    else:
        print("Monthly continuity: no gaps detected within each state's date range.")

    print("Duplicate state-month keys: 0")
    print("Dataset validation passed.")


if __name__ == "__main__":
    main()
