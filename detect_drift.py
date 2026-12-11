
import pandas as pd
from pathlib import Path
import argparse

from evidently import Report
from evidently.presets import DataDriftPreset


FEATURE_COLUMNS = [
    "trip_distance",
    "duration_minutes",
    "passenger_count",
    "pickup_hour",
    "pickup_day_of_week",
    "PULocationID",
    "DOLocationID",
    "VendorID"
]

DRIFT_THRESHOLD = 0.25

PROJECT_DIR = Path(__file__).resolve().parent


def detect_drift(reference_month="2026-01",
                 current_month="2026-02"):

    # Define monthly feature files
    reference_path = (
            PROJECT_DIR / "data" / "processed"
            / f"features_{reference_month}.parquet"
    )

    current_path = (
            PROJECT_DIR / "data" / "processed"
            / f"features_{current_month}.parquet"
    )

    report_path = (
            PROJECT_DIR / "reports"
            / f"data_drift_{reference_month}_vs_{current_month}.html"
    )

    # Check files
    if not reference_path.exists():
        raise FileNotFoundError(reference_path)

    if not current_path.exists():
        raise FileNotFoundError(current_path)

    print("Loading datasets...")

    reference = pd.read_parquet(reference_path)
    current = pd.read_parquet(current_path)

    print(f"Reference ({reference_month}): {len(reference):,} rows")
    print(f"Current ({current_month}): {len(current):,} rows")

    # Keep only model input features
    reference = reference[FEATURE_COLUMNS]
    current = current[FEATURE_COLUMNS]

    # Use samples to reduce computation time
    reference = reference.sample(
        n=min(50_000, len(reference)),
        random_state=42
    )

    current = current.sample(
        n=min(50_000, len(current)),
        random_state=42
    )

    print("\n========== DATA DRIFT DETECTION ==========")
    print(f"Comparing {reference_month} vs {current_month}...")

    report = Report([
        DataDriftPreset(
            columns=FEATURE_COLUMNS,
            drift_share=DRIFT_THRESHOLD
        )
    ])

    result = report.run(
        current_data=current,
        reference_data=reference
    )

    # Extract drift metrics
    results_dict = result.dict()

    drift_metric = next(
        metric for metric in results_dict["metrics"]
        if metric["config"]["type"].endswith(
            "DriftedColumnsCount"
        )
    )

    drift_count = int(drift_metric["value"]["count"])
    drift_share = drift_metric["value"]["share"]

    print("\n========== DRIFT DECISION ==========")
    print(f"Drifted columns: {drift_count}/{len(FEATURE_COLUMNS)}")
    print(f"Drift share: {drift_share:.2%}")
    print(f"Drift threshold: {DRIFT_THRESHOLD:.2%}")

    drift_detected = drift_share >= DRIFT_THRESHOLD

    if drift_detected:
        print("\nDRIFT DETECTED!")
        print("Retraining is recommended.")
    else:
        print("\nNO SIGNIFICANT DRIFT!")
        print("The current champion model can be retained.")

    # Save HTML report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    result.save_html(str(report_path))

    print("\n========== DRIFT REPORT ==========")
    print(f"Report saved to: {report_path}")
    print("Data drift analysis completed!")

    return drift_detected


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reference",
        default="2026-01"
    )

    parser.add_argument(
        "--current",
        default="2026-02"
    )

    args = parser.parse_args()

    detect_drift(
        reference_month=args.reference,
        current_month=args.current
    )
