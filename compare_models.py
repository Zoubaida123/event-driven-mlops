
import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd

from mlflow import MlflowClient
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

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

TARGET = "fare_amount"


def evaluate(model, X, y):
    predictions = model.predict(X)

    return {
        "MAE": float(mean_absolute_error(y, predictions)),
        "RMSE": float(
            mean_squared_error(y, predictions) ** 0.5
        ),
        "R2": float(r2_score(y, predictions)),
    }


def compare_models(month, candidate_version):

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()

    # Retrieve the exact candidate version
    candidate = client.get_model_version(
        MODEL_NAME,
        str(candidate_version),
    )

    if candidate.tags.get("role") != "candidate":
        raise ValueError(
            f"Version {candidate_version} is not tagged as candidate."
        )

    # Retrieve the current Champion through its MLflow alias
    champion = client.get_model_version_by_alias(
        MODEL_NAME,
        "champion",
    )

    if champion.version == candidate.version:
        raise ValueError(
            "Candidate and Champion cannot be the same version."
        )

    # Recreate exactly the same temporal test set
    period = pd.Period(month, freq="M")
    cutoff = (
        period.end_time.normalize()
        - pd.Timedelta(days=4)
    )

    test_path = (
        Path("data/processed")
        / f"features_{month}.parquet"
    )

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    df = pd.read_parquet(test_path)
    df["pickup_datetime"] = pd.to_datetime(
        df["pickup_datetime"]
    )

    test = df[
        df["pickup_datetime"] >= cutoff
    ].copy()

    if test.empty:
        raise ValueError("The evaluation test set is empty.")

    test = test.sample(
        n=min(100_000, len(test)),
        random_state=42,
    )

    X_test = test[FEATURES]
    y_test = test[TARGET]

    print(f"Evaluation rows: {len(test):,}")
    print(f"Test period starts: {cutoff.date()}")
    print(f"Champion version: {champion.version}")
    print(f"Candidate version: {candidate.version}")

    # Load both registered models
    champion_model = mlflow.pyfunc.load_model(
        f"models:/{MODEL_NAME}@champion"
    )

    candidate_model = mlflow.pyfunc.load_model(
        f"models:/{MODEL_NAME}/{candidate.version}"
    )

    champion_metrics = evaluate(
        champion_model, X_test, y_test
    )

    candidate_metrics = evaluate(
        candidate_model, X_test, y_test
    )

    print("Champion:", champion_metrics)
    print("Candidate:", candidate_metrics)

    # Challenger must improve all three metrics
    wins = (
        candidate_metrics["MAE"] < champion_metrics["MAE"]
        and candidate_metrics["RMSE"] < champion_metrics["RMSE"]
        and candidate_metrics["R2"] > champion_metrics["R2"]
    )

    if wins:
        decision = "promoted"
        reason = "Candidate improved all three metrics."

        client.set_model_version_tag(
            MODEL_NAME,
            champion.version,
            "role",
            "previous_champion",
        )

        client.set_registered_model_alias(
            MODEL_NAME,
            "champion",
            candidate.version,
        )

        client.set_model_version_tag(
            MODEL_NAME,
            candidate.version,
            "role",
            "champion",
        )

    else:
        decision = "rejected"
        reason = (
            "Candidate did not improve all three metrics. "
            "Champion retained."
        )

        client.set_model_version_tag(
            MODEL_NAME,
            candidate.version,
            "role",
            "rejected",
        )

    # Capture Git commit for the audit trail
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        commit = "unknown"

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data_month": month,
        "test_start": str(cutoff.date()),
        "test_rows": len(test),
        "git_commit": commit,
        "champion_before": str(champion.version),
        "challenger_version": str(candidate.version),
        "champion_metrics": champion_metrics,
        "challenger_metrics": candidate_metrics,
        "decision": decision,
        "reason": reason,
        "champion_after": (
            str(candidate.version)
            if wins
            else str(champion.version)
        ),
    }

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = reports_dir / "model_comparison.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    # Keep a separate immutable audit record for each run
    audit_dir = reports_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    audit_path = audit_dir / (
        f"audit_{month}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    )

    audit_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print(f"Decision: {decision}")
    print(f"Audit report: {report_path}")
    print(f"Audit record: {audit_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--month",
        required=True,
        help="Evaluation month (YYYY-MM)",
    )

    parser.add_argument(
        "--candidate-version",
        required=True,
        help="Exact MLflow candidate version",
    )

    args = parser.parse_args()

    compare_models(
        args.month,
        args.candidate_version,
    )
