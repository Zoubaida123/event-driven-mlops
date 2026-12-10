
import pandas as pd

from preprocess_data import clean_taxi_data


def make_trip(pickup, dropoff, fare, distance):
    return {
        "tpep_pickup_datetime": pickup,
        "tpep_dropoff_datetime": dropoff,
        "fare_amount": fare,
        "trip_distance": distance,
    }


def test_cleaning_rules():
    data = [
        # Valid trip
        make_trip("2026-01-10 10:00:00", "2026-01-10 10:30:00", 50, 2),

        # Invalid fare: zero
        make_trip("2026-01-10 10:00:00", "2026-01-10 10:30:00", 0, 2),

        # Invalid fare: greater than 200
        make_trip("2026-01-10 10:00:00", "2026-01-10 10:30:00", 201, 2),

        # Invalid distance: zero
        make_trip("2026-01-10 10:00:00", "2026-01-10 10:30:00", 50, 0),

        # Invalid distance: greater than 100
        make_trip("2026-01-10 10:00:00", "2026-01-10 10:30:00", 50, 101),

        # Invalid duration: zero
        make_trip("2026-01-10 10:00:00", "2026-01-10 10:00:00", 50, 2),

        # Invalid duration: greater than 240 minutes
        make_trip("2026-01-10 10:00:00", "2026-01-10 14:01:00", 50, 2),

        # Outside January: December
        make_trip("2025-12-31 10:00:00", "2025-12-31 10:30:00", 50, 2),

        # Outside January: February
        make_trip("2026-02-01 10:00:00", "2026-02-01 10:30:00", 50, 2),

        # Valid boundary values: fare 200, distance 100, duration 240
        make_trip("2026-01-15 10:00:00", "2026-01-15 14:00:00", 200, 100),
    ]

    df = pd.DataFrame(data)

    cleaned_df = clean_taxi_data(df, year=2026, month=1)

    # Only the two valid trips should remain
    assert len(cleaned_df) == 2

    # Both retained fares must be valid
    assert (cleaned_df["fare_amount"] > 0).all()
    assert (cleaned_df["fare_amount"] <= 200).all()

    # Both retained distances must be valid
    assert (cleaned_df["trip_distance"] > 0).all()
    assert (cleaned_df["trip_distance"] <= 100).all()

    # Both retained durations must be valid
    assert (cleaned_df["duration_minutes"] > 0).all()
    assert (cleaned_df["duration_minutes"] <= 240).all()

    # All retained trips must be from January 2026
    assert (
        cleaned_df["tpep_pickup_datetime"].dt.month == 1
    ).all()

    assert (
        cleaned_df["tpep_pickup_datetime"].dt.year == 2026
    ).all()
