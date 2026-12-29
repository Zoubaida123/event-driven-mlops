
import json
import argparse
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


ROOT = Path(__file__).resolve().parent

FEATURE_COLUMNS = [
    "trip_distance",
    "duration_minutes",
    "passenger_count",
    "pickup_hour",
    "pickup_day_of_week",
    "PULocationID",
    "DOLocationID",
    "VendorID",
]

DRIFT_THRESHOLD = 0.25


def detect_drift(current_month):

    reference_dir = ROOT / "data" / "reference"
    metadata_path = reference_dir / "reference_metadata.json"

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    reference_path = ROOT / metadata["reference_file"]

    current_path = (
        ROOT / "data" / "processed"
        / f"features_{current_month}.parquet"
    )

    if not reference_path.exists():
        raise FileNotFoundError(reference_path)

    if not current_path.exists():
        raise FileNotFoundError(current_path)

    reference = pd.read_parquet(reference_path)
    current = pd.read_parquet(current_path)

    reference = reference[FEATURE_COLUMNS]
    current = current[FEATURE_COLUMNS]

    reference = reference.sample(
        n=min(50_000, len(reference)),
        random_state=42,
    )

    current = current.sample(
        n=min(50_000, len(current)),
        random_state=42,
    )

    champion_version = metadata["champion_version"]

    print("========== DATA DRIFT DETECTION ==========")
    print(f"Champion reference: v{champion_version}")
    print(f"Current data: {current_month}")
    print(f"Reference rows: {len(reference):,}")
    print(f"Current rows: {len(current):,}")

    report = Report([
        DataDriftPreset(
            columns=FEATURE_COLUMNS,
            drift_share=DRIFT_THRESHOLD,
        )
    ])

    result = report.run(
        current_data=current,
        reference_data=reference,
    )

    results_dict = result.dict()

    drift_metric = next(
        metric for metric in results_dict["metrics"]
        if metric["config"]["type"].endswith(
            "DriftedColumnsCount"
        )
    )

    drift_count = int(drift_metric["value"]["count"])
    drift_share = drift_metric["value"]["share"]

    drift_detected = drift_share >= DRIFT_THRESHOLD

    print(f"Drifted columns: {drift_count}/{len(FEATURE_COLUMNS)}")
    print(f"Drift share: {drift_share:.2%}")
    print(f"Threshold: {DRIFT_THRESHOLD:.2%}")
    print(f"Drift detected: {drift_detected}")

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = (
        reports_dir
        / f"data_drift_v{champion_version}_vs_{current_month}.html"
    )

    result.save_html(str(report_path))

    print(f"Report saved: {report_path}")

    return drift_detected


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--current",
        required=True,
        help="Current month (YYYY-MM)",
    )

    args = parser.parse_args()

    detect_drift(args.current)
