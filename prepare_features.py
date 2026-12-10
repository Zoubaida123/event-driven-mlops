
import pandas as pd
from pathlib import Path
import argparse


# Features used by the model
FEATURES = [
    "trip_distance",
    "duration_minutes",
    "passenger_count",
    "pickup_hour",
    "pickup_day_of_week",
    "PULocationID",
    "DOLocationID",
    "VendorID"
]

TARGET = "fare_amount"


def prepare_features(month):

    # Load cleaned dataset
    input_path = Path(
        f"data/processed/yellow_taxi_{month}_clean.parquet"
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {input_path}"
        )

    print(f"Loading cleaned data for {month}...")
    df = pd.read_parquet(input_path)

    # Create new features
    df["pickup_hour"] = df["tpep_pickup_datetime"].dt.hour

    df["pickup_day_of_week"] = (
        df["tpep_pickup_datetime"].dt.day_of_week
    )

    # Keep model features, target and timestamp
    model_df = df[
        FEATURES + [TARGET]
    ].copy()

    model_df.insert(
        0,
        "pickup_datetime",
        df["tpep_pickup_datetime"]
    )

    # Save monthly features
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    features_path = output_dir / f"features_{month}.parquet"

    model_df.to_parquet(features_path, index=False)

    print(f"Monthly features saved to: {features_path}")

    # Preserve the original January baseline split
    if month == "2026-01":

        cutoff_date = pd.Timestamp("2026-01-26")

        train_df = model_df[
            model_df["pickup_datetime"] < cutoff_date
        ]

        test_df = model_df[
            model_df["pickup_datetime"] >= cutoff_date
        ]

        # Remove timestamp from model inputs
        train_df = train_df[FEATURES + [TARGET]]
        test_df = test_df[FEATURES + [TARGET]]

        train_df.to_parquet(
            output_dir / "train.parquet",
            index=False
        )

        test_df.to_parquet(
            output_dir / "test.parquet",
            index=False
        )

        print("\nJanuary baseline split preserved.")
        print(f"Training rows: {len(train_df):,}")
        print(f"Test rows: {len(test_df):,}")

    print("\n========== FEATURE ENGINEERING REPORT ==========")
    print(f"Month: {month}")
    print(f"Features: {len(FEATURES)}")
    print(f"Target: {TARGET}")
    print(f"Total rows: {len(model_df):,}")
    print(f"Variables: {FEATURES}")

    print("\n========== FEATURE ENGINEERING FINISHED ==========")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--month",
        type=str,
        default="2026-01",
        help="Month to process (YYYY-MM)"
    )

    args = parser.parse_args()

    try:
        month = str(pd.Period(args.month, freq="M"))
    except ValueError:
        raise ValueError("Invalid month format. Use YYYY-MM.")

    prepare_features(month)
