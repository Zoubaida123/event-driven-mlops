
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mlflow import MlflowClient
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

ROOT = Path(__file__).resolve().parent

MODEL_NAME = "NYC-Taxi-Fare-Predictor"
MAX_TRAIN_ROWS = 200_000
MAX_TEST_ROWS = 100_000
WINDOW_MONTHS = 3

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


def balanced_sample(monthly_data, max_rows):
    """Sample approximately equal numbers from each month."""

    total = sum(len(df) for _, df in monthly_data)
    target = min(max_rows, total)

    allocations = {
        month: min(len(df), target // len(monthly_data))
        for month, df in monthly_data
    }

    remaining = target - sum(allocations.values())

    while remaining > 0:
        progressed = False

        for month, df in monthly_data:
            available = len(df) - allocations[month]

            if available > 0 and remaining > 0:
                allocations[month] += 1
                remaining -= 1
                progressed = True

        if not progressed:
            break

    samples = []

    for month, df in monthly_data:
        n = allocations[month]

        if n == len(df):
            samples.append(df)
        else:
            samples.append(
                df.sample(n=n, random_state=42)
            )

    return pd.concat(samples, ignore_index=True)


def calculate_file_sha256(path):
    """Calculate SHA-256 of a data file."""

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def get_data_versions(months):
    """Retrieve DVC hashes or SHA-256 fingerprints."""

    versions = {}

    for month in months:
        filename = f"yellow_tripdata_{month}.parquet"

        raw_path = (
            ROOT / "data" / "raw" / "yellow_taxi" / filename
        )

        dvc_path = raw_path.with_suffix(
            raw_path.suffix + ".dvc"
        )

        if dvc_path.exists():
            content = dvc_path.read_text(encoding="utf-8")

            match = re.search(
                r"md5:\s*([a-f0-9]+)",
                content,
            )

            if match:
                versions[month] = {
                    "type": "dvc_md5",
                    "hash": match.group(1),
                }
                continue

        if raw_path.exists():
            versions[month] = {
                "type": "sha256",
                "hash": calculate_file_sha256(raw_path),
            }
        else:
            versions[month] = {
                "type": "missing",
            }

    return versions


def get_git_commit():
    """Get the current Git commit."""

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    except Exception:
        return "unknown"


def train_challenger(month):

    period = pd.Period(month, freq="M")

    cutoff = (
        period.end_time.normalize()
        - pd.Timedelta(days=4)
    )

    data_dir = ROOT / "data" / "processed"
    reference_dir = ROOT / "data" / "reference"

    monthly_files = []

    for path in data_dir.glob("features_*.parquet"):

        match = re.fullmatch(
            r"features_(\d{4}-\d{2})\.parquet",
            path.name,
        )

        if match:
            file_month = pd.Period(
                match.group(1),
                freq="M",
            )

            if file_month <= period:
                monthly_files.append(
                    (file_month, path)
                )

    monthly_files.sort(key=lambda item: item[0])

    # Keep only the three most recent months.
    monthly_files = monthly_files[-WINDOW_MONTHS:]

    if not monthly_files:
        raise RuntimeError(
            "No monthly feature files found."
        )

    training_parts = []
    test = None
    training_months = []

    for file_month, path in monthly_files:

        df = pd.read_parquet(path)

        df["pickup_datetime"] = pd.to_datetime(
            df["pickup_datetime"]
        )

        if file_month == period:

            train_part = df[
                df["pickup_datetime"] < cutoff
            ]

            test = df[
                df["pickup_datetime"] >= cutoff
            ].copy()


        else:

            train_part = df.copy()

            # Keep the fixed February 24-28 holdout

            # completely outside the training data.

            if file_month == pd.Period("2026-02"):
                train_part = train_part[

                    ~(

                            (train_part["pickup_datetime"] >= pd.Timestamp("2026-02-24"))

                            & (train_part["pickup_datetime"] < pd.Timestamp("2026-03-01"))

                    )

                ]

        if not train_part.empty:
            training_parts.append(
                (str(file_month), train_part)
            )

            training_months.append(str(file_month))

    if not training_parts:
        raise RuntimeError(
            "No training data available."
        )

    if test is None or test.empty:
        raise RuntimeError(
            "Evaluation test set is empty."
        )

    # Retrieve versions of the actual training data.
    data_versions = get_data_versions(training_months)

    # Balanced sampling across selected months.
    train = balanced_sample(
        training_parts,
        MAX_TRAIN_ROWS,
    )

    test = test.sample(
        n=min(MAX_TEST_ROWS, len(test)),
        random_state=42,
    )

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    print("========== TRAINING DATA ==========")
    print("Training months:", training_months)
    print("Training rows:", f"{len(train):,}")
    print("Test rows:", f"{len(test):,}")
    print("Test starts:", cutoff.date())
    print("Data versions:", data_versions)

    numeric_features = [
        "trip_distance",
        "duration_minutes",
        "passenger_count",
        "pickup_hour",
        "pickup_day_of_week",
    ]

    categorical_features = [
        "PULocationID",
        "DOLocationID",
        "VendorID",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                numeric_features,
            ),
            (
                "cat",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="most_frequent"
                        ),
                    ),
                    (
                        "onehot",
                        OneHotEncoder(
                            handle_unknown="ignore"
                        ),
                    ),
                ]),
                categorical_features,
            ),
        ]
    )

    challenger = Pipeline([
        ("preprocessor", preprocessor),
        (
            "regressor",
            ExtraTreesRegressor(
                n_estimators=50,
                max_depth=20,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    client = MlflowClient()

    git_commit = get_git_commit()

    with mlflow.start_run(
        run_name=f"ExtraTrees_Challenger_{month}"
    ) as run:

        challenger.fit(X_train, y_train)

        predictions = challenger.predict(X_test)

        mae = mean_absolute_error(
            y_test,
            predictions,
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        mlflow.log_params({
            "algorithm": "ExtraTreesRegressor",
            "data_month": month,
            "training_months": ",".join(training_months),
            "window_months": WINDOW_MONTHS,
            "training_rows": len(train),
            "test_rows": len(test),
            "test_start": str(cutoff.date()),
            "git_commit": git_commit,
        })

        mlflow.log_metrics({
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })

        logged_model = mlflow.sklearn.log_model(
            sk_model=challenger,
            name="challenger_model",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree",
            ],
        )

        registered = mlflow.register_model(
            model_uri=logged_model.model_uri,
            name=MODEL_NAME,
            await_registration_for=300,
        )

    # Save exact training features for drift reference.
    reference_dir.mkdir(parents=True, exist_ok=True)

    reference_path = (
        reference_dir
        / f"challenger_{month}_v{registered.version}.parquet"
    )

    X_train.to_parquet(
        reference_path,
        index=False,
    )

    # Register metadata in MLflow.
    tags = {
        "role": "candidate",
        "data_month": month,
        "training_months": ",".join(training_months),
        "reference_file": str(
            reference_path.relative_to(ROOT)
        ),
        "data_versions": json.dumps(data_versions),
        "git_commit": git_commit,
        "fixed_holdout_excluded": "true",
    }

    for key, value in tags.items():
        client.set_model_version_tag(
            MODEL_NAME,
            registered.version,
            key,
            value,
        )

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")
    print(f"Git commit: {git_commit}")
    print(f"Data versions: {data_versions}")
    print(f"Reference saved: {reference_path}")
    print(f"CHALLENGER_VERSION={registered.version}")

    return registered.version


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--month",
        required=True,
        help="Month to train on (YYYY-MM)",
    )

    args = parser.parse_args()

    train_challenger(args.month)
