
from datetime import datetime
from pathlib import Path
import re
import shutil
import subprocess

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator, BranchPythonOperator
from airflow.providers.standard.sensors.python import PythonSensor


PROJECT_DIR = Path("/opt/mlops")
INCOMING_DIR = PROJECT_DIR / "data" / "incoming"
RAW_DIR = PROJECT_DIR / "data" / "raw" / "yellow_taxi"


def find_new_file():
    """Wait for a new monthly Yellow Taxi Parquet file."""
    files = sorted(INCOMING_DIR.glob("yellow_tripdata_????-??.parquet"))
    return len(files) > 0


def ingest_file():
    """Move the incoming file to the raw data directory."""
    files = sorted(INCOMING_DIR.glob("yellow_tripdata_????-??.parquet"))

    if not files:
        raise FileNotFoundError("No incoming Parquet file found.")

    source = files[0]
    match = re.fullmatch(r"yellow_tripdata_(\d{4}-\d{2})\.parquet", source.name)

    if not match:
        raise ValueError(f"Unexpected filename: {source.name}")

    month = match.group(1)
    destination = RAW_DIR / source.name

    if destination.exists():
        raise FileExistsError(f"Raw file already exists: {destination}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(destination))

    print(f"Ingested file: {destination}")
    return month


def run_preprocessing(ti):
    month = ti.xcom_pull(task_ids="ingest_file")

    subprocess.run(
        ["python", "preprocess_data.py", "--month", month],
        cwd=PROJECT_DIR,
        check=True,
    )


def run_validation(ti):
    month = ti.xcom_pull(task_ids="ingest_file")

    subprocess.run(
        ["python", "validate_data.py", "--month", month],
        cwd=PROJECT_DIR,
        check=True,
    )


def run_feature_engineering(ti):
    month = ti.xcom_pull(task_ids="ingest_file")

    subprocess.run(
        ["python", "prepare_features.py", "--month", month],
        cwd=PROJECT_DIR,
        check=True,
    )


def run_drift_detection(ti):
    import sys

    sys.path.insert(0, str(PROJECT_DIR))

    from detect_drift import detect_drift

    month = ti.xcom_pull(task_ids="ingest_file")

    return detect_drift("2026-01", month)

def run_training(ti):
    month = ti.xcom_pull(task_ids="ingest_file")

    result = subprocess.run(
        [
            "python",
            "train_challenger.py",
            "--month",
            month,
        ],
        cwd=PROJECT_DIR,
        check=True,
        capture_output=True,
        text=True,
    )

    print(result.stdout)

    match = re.search(
        r"CHALLENGER_VERSION=(\d+)",
        result.stdout,
    )

    if not match:
        raise ValueError(
            "Could not retrieve the Challenger version."
        )

    version = match.group(1)

    print(f"Candidate version received: {version}")

    return version


def run_shadow_prediction(ti):
    month = ti.xcom_pull(task_ids="ingest_file")

    candidate_version = ti.xcom_pull(
        task_ids="train_challenger"
    )

    subprocess.run(
        [
            "python",
            "shadow_predict.py",
            "--month",
            month,
            "--candidate-version",
            str(candidate_version),
        ],
        cwd=PROJECT_DIR,
        check=True,
    )



def run_comparison(ti):
    month = ti.xcom_pull(task_ids="ingest_file")

    candidate_version = ti.xcom_pull(
        task_ids="train_challenger"
    )

    subprocess.run(
        [
            "python",
            "compare_models.py",
            "--month",
            month,
            "--candidate-version",
            str(candidate_version),
        ],
        cwd=PROJECT_DIR,
        check=True,
    )

def choose_next_step(ti):
    drift_detected = ti.xcom_pull(task_ids="detect_drift")

    if drift_detected:
        return "drift_detected"

    return "no_drift"


def report_drift():
    print("Drift detected. Challenger training is required.")


def report_no_drift():
    print("No significant drift. Current Champion is retained.")


def pull_dvc_data():
    subprocess.run(
        ["dvc", "pull"],
        cwd=PROJECT_DIR,
        check=True,
    )


with DAG(
    dag_id="event_driven_mlops",
    description="Event-driven ML pipeline with data validation and drift detection",
    start_date=datetime(2026, 1, 1),
    schedule="*/2 * * * *",
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "event-driven", "taxi"],
) as dag:

    wait_for_data = PythonSensor(
        task_id="wait_for_new_data",
        python_callable=find_new_file,
        poke_interval=30,
        timeout=60 * 60 * 24,
        mode="reschedule",
    )

    ingest = PythonOperator(
        task_id="ingest_file",
        python_callable=ingest_file,
    )

    preprocess = PythonOperator(
        task_id="preprocess_data",
        python_callable=run_preprocessing,
    )

    validate = PythonOperator(
        task_id="validate_data",
        python_callable=run_validation,
    )

    features = PythonOperator(
        task_id="prepare_features",
        python_callable=run_feature_engineering,
    )

    drift = PythonOperator(
        task_id="detect_drift",
        python_callable=run_drift_detection,
    )

    branch = BranchPythonOperator(
        task_id="choose_next_step",
        python_callable=choose_next_step,
    )

    drift_yes = PythonOperator(
        task_id="drift_detected",
        python_callable=report_drift,
    )

    drift_no = PythonOperator(
        task_id="no_drift",
        python_callable=report_no_drift,
    )

    train = PythonOperator(
        task_id="train_challenger",
        python_callable=run_training,
    )

    compare = PythonOperator(
        task_id="compare_models",
        python_callable=run_comparison,
    )

    dvc_pull = PythonOperator(
        task_id="dvc_pull",
        python_callable=pull_dvc_data,
    )

    shadow = PythonOperator(
        task_id="shadow_prediction",
        python_callable=run_shadow_prediction,
    )

    wait_for_data >> dvc_pull >> ingest >> preprocess >> validate
    validate >> features >> drift >> branch

    branch >> drift_yes >> train >> shadow >> compare
    branch >> drift_no