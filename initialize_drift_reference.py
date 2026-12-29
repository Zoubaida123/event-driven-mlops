
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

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

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
REFERENCE_DIR = ROOT / "data" / "reference"


def initialize_reference():
    months = ["2026-01", "2026-02"]
    parts = []

    # February's last five days are excluded from training.
    cutoff = pd.Timestamp("2026-02-24")

    for month in months:
        path = DATA_DIR / f"features_{month}.parquet"

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_parquet(path)

        if month == "2026-02":
            df["pickup_datetime"] = pd.to_datetime(
                df["pickup_datetime"]
            )
            df = df[df["pickup_datetime"] < cutoff]

        parts.append(df[FEATURES])

    reference = pd.concat(parts, ignore_index=True)

    # Representative sample for drift analysis.
    reference = reference.sample(
        n=min(50_000, len(reference)),
        random_state=42,
    )

    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)

    reference_path = REFERENCE_DIR / "champion_v2.parquet"
    reference.to_parquet(reference_path, index=False)

    metadata = {
        "champion_version": "2",
        "reference_file": "data/reference/champion_v2.parquet",
        "reference_type": "initial_approximation",
        "training_months": months,
        "rows": len(reference),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Approximation based on January and February data "
            "before February 24. Exact historical training sample "
            "could not be reconstructed."
        ),
    }

    metadata_path = REFERENCE_DIR / "reference_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    print("Initial reference created.")
    print(f"Champion: v2")
    print(f"Rows: {len(reference):,}")
    print(f"Reference: {reference_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    initialize_reference()
