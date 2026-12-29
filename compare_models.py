
import argparse
import hashlib
import json
import os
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

ROOT = Path(__file__).resolve().parent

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

MAX_TEST_ROWS = 100_000

FIXED_HOLDOUT_MONTH = "2026-02"
FIXED_HOLDOUT_START = pd.Timestamp("2026-02-24")
FIXED_HOLDOUT_END = pd.Timestamp("2026-03-01")


def evaluate(model, X, y):
    predictions = model.predict(X)

    return {
        "MAE": float(mean_absolute_error(y, predictions)),
        "RMSE": float(mean_squared_error(y, predictions) ** 0.5),
        "R2": float(r2_score(y, predictions)),
    }


def metrics_win(candidate_metrics, champion_metrics):
    return (
        candidate_metrics["MAE"] < champion_metrics["MAE"]
        and candidate_metrics["RMSE"] < champion_metrics["RMSE"]
        and candidate_metrics["R2"] > champion_metrics["R2"]
    )


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def calculate_sha256(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def get_candidate_data_versions(candidate):
    value = candidate.tags.get("data_versions", "{}")

    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return {}


def prepare_test(df, start=None, end=None):
    df = df.copy()

    df["pickup_datetime"] = pd.to_datetime(
        df["pickup_datetime"]
    )

    if start is not None:
        df = df[df["pickup_datetime"] >= start]

    if end is not None:
        df = df[df["pickup_datetime"] < end]

    if df.empty:
        raise ValueError("Evaluation dataset is empty.")

    missing = set(FEATURES + [TARGET]) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing evaluation columns: {sorted(missing)}"
        )

    return df.sample(
        n=min(MAX_TEST_ROWS, len(df)),
        random_state=42,
    )


def load_fixed_test():
    path = (
        ROOT
        / "data"
        / "processed"
        / f"features_{FIXED_HOLDOUT_MONTH}.parquet"
    )

    if not path.is_file():
        raise FileNotFoundError(
            f"Fixed evaluation data not found: {path}"
        )

    df = pd.read_parquet(path)

    test = prepare_test(
        df,
        start=FIXED_HOLDOUT_START,
        end=FIXED_HOLDOUT_END,
    )

    return test, path


def load_recent_test(month):
    path = (
        ROOT
        / "data"
        / "processed"
        / f"features_{month}.parquet"
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    period = pd.Period(month, freq="M")

    cutoff = (
        period.end_time.normalize()
        - pd.Timedelta(days=4)
    )

    df = pd.read_parquet(path)

    test = prepare_test(
        df,
        start=cutoff,
    )

    return test, cutoff, path


def prepare_new_reference(candidate):
    reference_file = candidate.tags.get("reference_file")

    if not reference_file:
        raise ValueError(
            "Candidate has no reference_file tag."
        )

    reference_path = (ROOT / reference_file).resolve()

    if not reference_path.is_relative_to(ROOT):
        raise ValueError(
            "Candidate reference path is outside the project."
        )

    if not reference_path.is_file():
        raise FileNotFoundError(reference_path)

    reference_df = pd.read_parquet(reference_path)

    missing = set(FEATURES) - set(reference_df.columns)

    if missing:
        raise ValueError(
            f"Candidate reference is missing: {sorted(missing)}"
        )

    return {
        "champion_version": str(candidate.version),
        "reference_file": reference_path.relative_to(ROOT).as_posix(),
        "reference_type": "champion_training_data",
        "training_months": candidate.tags.get(
            "training_months", ""
        ),
        "rows": len(reference_df),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Reference contains the features used "
            "to train the promoted champion."
        ),
    }


def update_champion_and_reference(
    client,
    champion,
    candidate,
    metadata,
):
    metadata_path = (
        ROOT
        / "data"
        / "reference"
        / "reference_metadata.json"
    )

    metadata_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = metadata_path.with_suffix(".json.tmp")

    temp_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    try:
        client.set_registered_model_alias(
            MODEL_NAME,
            "champion",
            candidate.version,
        )

        os.replace(temp_path, metadata_path)

    except Exception:
        client.set_registered_model_alias(
            MODEL_NAME,
            "champion",
            champion.version,
        )

        if temp_path.exists():
            temp_path.unlink()

        raise

    client.set_model_version_tag(
        MODEL_NAME,
        champion.version,
        "role",
        "previous_champion",
    )

    client.set_model_version_tag(
        MODEL_NAME,
        candidate.version,
        "role",
        "champion",
    )


def compare_models(month, candidate_version):

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    client = MlflowClient()

    candidate = client.get_model_version(
        MODEL_NAME,
        str(candidate_version),
    )

    if candidate.tags.get("role") != "candidate":
        raise ValueError(
            "The selected model is not tagged as candidate."
        )

    # Do not evaluate models trained using the fixed holdout.
    if candidate.tags.get("fixed_holdout_excluded") != "true":
        raise ValueError(
            "Candidate has no fixed_holdout_excluded=true tag. "
            "Train a new candidate after excluding the fixed holdout."
        )

    champion = client.get_model_version_by_alias(
        MODEL_NAME,
        "champion",
    )

    if champion.version == candidate.version:
        raise ValueError(
            "Candidate and Champion cannot be the same version."
        )

    metadata_path = (
        ROOT
        / "data"
        / "reference"
        / "reference_metadata.json"
    )

    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)

    old_metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    # Load both evaluation datasets.
    fixed_test, fixed_path = load_fixed_test()

    recent_test, recent_cutoff, recent_path = load_recent_test(
        month
    )

    print("Fixed test rows:", len(fixed_test))
    print("Recent test rows:", len(recent_test))
    print("Champion:", champion.version)
    print("Candidate:", candidate.version)

    # Load models.
    champion_model = mlflow.pyfunc.load_model(
        f"models:/{MODEL_NAME}@champion"
    )

    candidate_model = mlflow.pyfunc.load_model(
        f"models:/{MODEL_NAME}/{candidate.version}"
    )

    # Fixed evaluation.
    fixed_champion_metrics = evaluate(
        champion_model,
        fixed_test[FEATURES],
        fixed_test[TARGET],
    )

    fixed_candidate_metrics = evaluate(
        candidate_model,
        fixed_test[FEATURES],
        fixed_test[TARGET],
    )

    # Recent evaluation.
    recent_champion_metrics = evaluate(
        champion_model,
        recent_test[FEATURES],
        recent_test[TARGET],
    )

    recent_candidate_metrics = evaluate(
        candidate_model,
        recent_test[FEATURES],
        recent_test[TARGET],
    )

    print("\n===== FIXED TEST =====")
    print("Champion:", fixed_champion_metrics)
    print("Candidate:", fixed_candidate_metrics)

    print("\n===== RECENT TEST =====")
    print("Champion:", recent_champion_metrics)
    print("Candidate:", recent_candidate_metrics)

    fixed_win = metrics_win(
        fixed_candidate_metrics,
        fixed_champion_metrics,
    )

    recent_win = metrics_win(
        recent_candidate_metrics,
        recent_champion_metrics,
    )

    wins = fixed_win and recent_win

    if wins:
        new_metadata = prepare_new_reference(candidate)

        update_champion_and_reference(
            client,
            champion,
            candidate,
            new_metadata,
        )

        decision = "promoted"

        reason = (
            "Candidate improved MAE, RMSE and R2 "
            "on both fixed and recent evaluation datasets."
        )

        new_reference = new_metadata["reference_file"]

    else:
        decision = "rejected"

        reasons = []

        if not fixed_win:
            reasons.append(
                "Candidate did not improve all metrics "
                "on the fixed test."
            )

        if not recent_win:
            reasons.append(
                "Candidate did not improve all metrics "
                "on the recent test."
            )

        reason = " ".join(reasons)

        client.set_model_version_tag(
            MODEL_NAME,
            candidate.version,
            "role",
            "rejected",
        )

        new_reference = old_metadata["reference_file"]

    timestamp = datetime.now(timezone.utc)

    report = {
        "timestamp": timestamp.isoformat(),
        "data_month": month,
        "git_commit": get_git_commit(),
        "data_versions": get_candidate_data_versions(candidate),
        "fixed_holdout": {
            "file": fixed_path.relative_to(ROOT).as_posix(),
            "period": "2026-02-24 to 2026-02-28",
            "rows": len(fixed_test),
            "champion_metrics": fixed_champion_metrics,
            "candidate_metrics": fixed_candidate_metrics,
            "candidate_wins": fixed_win,
        },
        "recent_test": {
            "file": recent_path.relative_to(ROOT).as_posix(),
            "period_start": str(recent_cutoff.date()),
            "rows": len(recent_test),
            "champion_metrics": recent_champion_metrics,
            "candidate_metrics": recent_candidate_metrics,
            "candidate_wins": recent_win,
        },
        "champion_before": str(champion.version),
        "challenger_version": str(candidate.version),
        "decision": decision,
        "reason": reason,
        "champion_after": (
            str(candidate.version)
            if wins
            else str(champion.version)
        ),
        "reference_before": old_metadata["reference_file"],
        "reference_after": new_reference,
    }

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = reports_dir / "model_comparison.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    audit_dir = reports_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    audit_path = audit_dir / (
        f"audit_{month}_{timestamp.strftime('%Y%m%d_%H%M%S')}.json"
    )

    audit_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n===== FINAL DECISION =====")
    print("Decision:", decision)
    print("Reason:", reason)
    print("Champion after:", report["champion_after"])
    print("Drift reference:", new_reference)
    print("Comparison report:", report_path)
    print("Audit record:", audit_path)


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
