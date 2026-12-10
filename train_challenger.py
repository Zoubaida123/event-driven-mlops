
import argparse
import re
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


def train_challenger(month):

    period = pd.Period(month, freq="M")

    # Test = last 5 calendar days of the current month
    cutoff = (
        period.end_time.normalize() - pd.Timedelta(days=4)
    )

    data_dir = Path("data/processed")
    monthly_files = sorted(data_dir.glob("features_*.parquet"))

    training_parts = []
    test = None

    for path in monthly_files:

        match = re.fullmatch(
            r"features_(\d{4}-\d{2})\.parquet",
            path.name,
        )

        if not match:
            continue

        file_month = pd.Period(match.group(1), freq="M")

        if file_month > period:
            continue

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

            if not train_part.empty:
                training_parts.append(train_part)

        else:
            training_parts.append(df)

    if not training_parts:
        raise RuntimeError("No training data available.")

    if test is None or test.empty:
        raise RuntimeError(
            f"No test data available for {month}, "
            f"starting at {cutoff.date()}."
        )

    train = pd.concat(
        training_parts,
        ignore_index=True,
    )

    # Sample for manageable CPU training
    train = train.sample(
        n=min(200_000, len(train)),
        random_state=42,
    )

    test = test.sample(
        n=min(100_000, len(test)),
        random_state=42,
    )

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    print(f"Training rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Test starts: {cutoff.date()}")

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

    with mlflow.start_run(
        run_name=f"ExtraTrees_Challenger_{month}"
    ) as run:

        challenger.fit(X_train, y_train)

        predictions = challenger.predict(X_test)

        mae = mean_absolute_error(
            y_test, predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        mlflow.log_params({
            "algorithm": "ExtraTreesRegressor",
            "data_month": month,
            "training_rows": len(train),
            "test_rows": len(test),
            "test_start": str(cutoff.date()),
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

    client.set_model_version_tag(
        name=MODEL_NAME,
        version=registered.version,
        key="role",
        value="candidate",
    )

    client.set_model_version_tag(
        name=MODEL_NAME,
        version=registered.version,
        key="data_month",
        value=month,
    )

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")

    # Airflow will read this exact version from task output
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
