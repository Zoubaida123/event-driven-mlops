
import pandas as pd
import great_expectations as gx
from pathlib import Path
import argparse


def validate_taxi_data(month):

    # 1. Load the cleaned dataset
    data_path = Path(
        f"data/processed/yellow_taxi_{month}_clean.parquet"
    )

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    print(f"Loading dataset for {month}...")
    df = pd.read_parquet(data_path)

    print(f"Dataset loaded: {df.shape[0]:,} rows")

    # 2. Create a Great Expectations Data Context
    context = gx.get_context()

    # 3. Create a Pandas Data Source
    data_source = context.data_sources.add_pandas(
        name=f"taxi_data_source_{month}"
    )

    # 4. Create a Data Asset
    data_asset = data_source.add_dataframe_asset(
        name=f"taxi_data_{month}"
    )

    # 5. Create a Batch Definition
    batch_definition = (
        data_asset.add_batch_definition_whole_dataframe(
            f"taxi_batch_{month}"
        )
    )

    # 6. Create a Batch
    batch = batch_definition.get_batch(
        batch_parameters={"dataframe": df}
    )

    # 7. Define expectations
    expectations = [
        gx.expectations.ExpectColumnToExist(
            column="fare_amount"
        ),
        gx.expectations.ExpectColumnToExist(
            column="trip_distance"
        ),
        gx.expectations.ExpectColumnToExist(
            column="duration_minutes"
        ),
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="fare_amount",
            min_value=0,
            max_value=200,
            strict_min=True
        ),
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="trip_distance",
            min_value=0,
            max_value=100,
            strict_min=True
        ),
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="duration_minutes",
            min_value=0,
            max_value=240,
            strict_min=True
        ),
    ]

    # 8. Run validations
    print("\n========== DATA VALIDATION ==========")

    all_passed = True

    for expectation in expectations:

        result = batch.validate(expectation)

        if result.success:
            print(f"PASS: {expectation.expectation_type}")
        else:
            print(f"FAIL: {expectation.expectation_type}")
            all_passed = False

    print("\n========== VALIDATION SUMMARY ==========")

    if not all_passed:
        print("DATA VALIDATION FAILED!")
        print("Pipeline must be stopped.")
        raise SystemExit(1)

    print("All data quality checks passed!")
    print(f"Dataset {month} is ready.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--month",
        default="2026-01",
        help="Month to validate (YYYY-MM)"
    )

    args = parser.parse_args()

    try:
        month = str(pd.Period(args.month, freq="M"))
    except ValueError:
        raise ValueError("Invalid month format. Use YYYY-MM.")

    validate_taxi_data(month)
