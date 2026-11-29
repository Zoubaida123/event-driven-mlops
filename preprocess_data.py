
import pandas as pd
from pathlib import Path


def clean_taxi_data(df):
    """
    Clean NYC Yellow Taxi data using the project's cleaning rules.
    """

    df = df.copy()

    # Convert dates
    df["tpep_pickup_datetime"] = pd.to_datetime(
        df["tpep_pickup_datetime"]
    )
    df["tpep_dropoff_datetime"] = pd.to_datetime(
        df["tpep_dropoff_datetime"]
    )

    # Calculate trip duration in minutes
    df["duration_minutes"] = (
        df["tpep_dropoff_datetime"]
        - df["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60

    # Keep trips from January 2026
    df = df[
        (df["tpep_pickup_datetime"] >= "2026-01-01") &
        (df["tpep_pickup_datetime"] < "2026-02-01")
    ]

    # Keep valid fares
    df = df[
        (df["fare_amount"] > 0) &
        (df["fare_amount"] <= 200)
    ]

    # Keep valid distances
    df = df[
        (df["trip_distance"] > 0) &
        (df["trip_distance"] <= 100)
    ]

    # Keep valid durations
    df = df[
        (df["duration_minutes"] > 0) &
        (df["duration_minutes"] <= 240)
    ]

    return df


def main():
    input_path = Path(
        "data/raw/yellow_taxi/yellow_tripdata_2026-01.parquet"
    )
    output_path = Path(
        "data/processed/yellow_taxi_2026-01_clean.parquet"
    )

    print("Loading original data...")
    df = pd.read_parquet(input_path)

    initial_rows = len(df)

    print(f"Initial rows: {initial_rows:,}")

    # Apply cleaning
    df = clean_taxi_data(df)

    final_rows = len(df)
    removed_rows = initial_rows - final_rows
    removed_percentage = (removed_rows / initial_rows) * 100

    print("\n========== CLEANING REPORT ==========")
    print(f"Initial rows: {initial_rows:,}")
    print(f"Remaining rows: {final_rows:,}")
    print(f"Removed rows: {removed_rows:,}")
    print(f"Removed percentage: {removed_percentage:.2f}%")

    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())

    # Save cleaned dataset
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    print(f"\nCleaned dataset saved to: {output_path}")
    print("\n========== PREPROCESSING FINISHED ==========")


if __name__ == "__main__":
    main()
