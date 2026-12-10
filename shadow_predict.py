
import argparse
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient


MODEL_NAME = "NYC-Taxi-Fare-Predictor"

FEATURES = [
    "trip_distance",
    "duration_minutes",
    "passenger_count",
    "pickup_hour",
    "pickup_day_of_week",
    "PULocationID",
    "DOLocationID",
    "VendorID",
]


def run_shadow_prediction(month, candidate_version):

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()

    # Get Champion and exact Challenger versions
    champion_info = client.get_model_version_by_alias(
        MODEL_NAME, "champion"
    )

    candidate_info = client.get_model_version(
        MODEL_NAME, str(candidate_version)
    )

    if candidate_info.tags.get("role") != "candidate":
        raise ValueError(
            f"Version {candidate_version} is not a candidate."
        )

    # Load the same evaluation period used for training
    period = pd.Period(month, freq="M")
    cutoff = period.end_time.normalize() - pd.Timedelta(days=4)

    data_path = Path("data/processed") / f"features_{month}.parquet"

    if not data_path.exists():
        raise FileNotFoundError(data_path)

    df = pd.read_parquet(data_path)
    df["pickup_datetime"] = pd.to_datetime(
        df["pickup_datetime"]
    )

    test = df[df["pickup_datetime"] >= cutoff].copy()

    if test.empty:
        raise ValueError("No observations available.")

    test = test.sample(
        n=min(100_000, len(test)),
        random_state=42,
    )

    X_test = test[FEATURES]

    # Load both models
    champion_model = mlflow.pyfunc.load_model(
        f"models:/{MODEL_NAME}@champion"
    )

    candidate_model = mlflow.pyfunc.load_model(
        f"models:/{MODEL_NAME}/{candidate_version}"
    )

    # Predict on exactly the same observations
    champion_predictions = champion_model.predict(X_test)
    candidate_predictions = candidate_model.predict(X_test)

    # Save predictions and model metadata
    shadow_log = pd.DataFrame({
        "row_id": test.index.astype(str),
        "pickup_datetime": test["pickup_datetime"].values,
        "actual_fare": test["fare_amount"].values,
        "champion_prediction": champion_predictions,
        "challenger_prediction": candidate_predictions,
        "champion_version": str(champion_info.version),
        "challenger_version": str(candidate_info.version),
        "data_month": month,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    output_path = reports_dir / f"shadow_predictions_{month}.csv"
    shadow_log.to_csv(output_path, index=False)

    print(f"Champion version: {champion_info.version}")
    print(f"Challenger version: {candidate_info.version}")
    print(f"Observations logged: {len(shadow_log):,}")
    print(f"Saved to: {output_path}")

    return str(output_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--month", required=True)
    parser.add_argument("--candidate-version", required=True)

    args = parser.parse_args()

    run_shadow_prediction(
        args.month,
        args.candidate_version,
    )
