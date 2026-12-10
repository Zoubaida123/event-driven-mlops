
import pandas as pd
from pathlib import Path
import argparse


def clean_taxi_data(df, year, month):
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

    # Define the selected month
    start_date = pd.Timestamp(year=year, month=month, day=1)
    end_date = start_date + pd.DateOffset(months=1)

    # Keep trips from the selected month
    df = df[
        (df["tpep_pickup_datetime"] >= start_date) &
        (df["tpep_pickup_datetime"] < end_date)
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

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--month",
        type=str,
        default="2026-01",
        help="Month to process, format YYYY-MM"
    )

    args = parser.parse_args()

    # Extract year and month
    try:
        period = pd.Period(args.month, freq="M")
    except ValueError:
        raise ValueError("Invalid month format. Use YYYY-MM.")

    year = period.year
    month = period.month

    # Define input and output paths
    input_path = Path(
        f"data/raw/yellow_taxi/yellow_tripdata_{args.month}.parquet"
    )

    output_path = Path(
        f"data/processed/yellow_taxi_{args.month}_clean.parquet"
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    print(f"Processing month: {args.month}")
    print("Loading original data...")

    df = pd.read_parquet(input_path)

    initial_rows = len(df)

    print(f"Initial rows: {initial_rows:,}")

    # Apply cleaning
    df = clean_taxi_data(df, year, month)

    final_rows = len(df)
    removed_rows = initial_rows - final_rows
    removed_percentage = (
        removed_rows / initial_rows * 100
        if initial_rows > 0 else 0
    )

    print("\n========== CLEANING REPORT ==========")
    print(f"Month: {args.month}")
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
