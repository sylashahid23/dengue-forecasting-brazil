"""Validate the included monthly state-level dengue dataset."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Brazil_Final_Dataset.csv"
REQUIRED = {
    "state", "year_month", "dengue_cases",
    "temperature", "humidity", "precipitation"
}

def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")
    df = pd.read_csv(DATA)
    missing = REQUIRED.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["year_month"] = pd.to_datetime(df["year_month"], errors="coerce")
    if df["year_month"].isna().any():
        raise ValueError("Some year_month values could not be parsed.")
    if df[list(REQUIRED - {"state", "year_month"})].isna().any().any():
        print("WARNING: numeric fields contain missing values.")
    if (df["dengue_cases"].dropna() < 0).any():
        raise ValueError("Dengue case counts should not be negative.")

    duplicates = int(df.duplicated(["state", "year_month"]).sum())
    print(f"Rows: {len(df)}")
    print(f"States: {sorted(df['state'].dropna().unique().tolist())}")
    print(f"Date range: {df['year_month'].min():%Y-%m} to {df['year_month'].max():%Y-%m}")
    print(f"Missing values by column:\\n{df.isna().sum().to_string()}")
    print(f"Duplicate state-month keys: {duplicates}")
    if duplicates:
        raise ValueError("Duplicate state-month observations found.")
    print("Dataset validation passed.")

if __name__ == "__main__":
    main()
