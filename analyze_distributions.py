
import pandas as pd

file_path = "data/raw/yellow_taxi/yellow_tripdata_2026-01.parquet"
df = pd.read_parquet(file_path)

# Calculate trip duration in minutes
df["duration_minutes"] = (
    df["tpep_dropoff_datetime"] -
    df["tpep_pickup_datetime"]
).dt.total_seconds() / 60

# 1. Distance distribution
print("\n========== DISTANCE DISTRIBUTION ==========")

print(df["trip_distance"].describe(
    percentiles=[0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
))

print("\nTrips above different distance thresholds:")

for threshold in [20, 50, 100, 200]:
    print(
        f"Distance > {threshold} miles:",
        (df["trip_distance"] > threshold).sum()
    )

# 2. Zero-distance trips
print("\n========== ZERO DISTANCE ANALYSIS ==========")

zero = df[df["trip_distance"] == 0]

print("Number:", len(zero))
print("Fare statistics:")
print(zero["fare_amount"].describe())

# 3. Duration distribution
print("\n========== DURATION DISTRIBUTION ==========")

print(df["duration_minutes"].describe(
    percentiles=[0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
))

for threshold in [60, 120, 240]:
    print(
        f"Duration > {threshold} minutes:",
        (df["duration_minutes"] > threshold).sum()
    )

# 4. Negative fares by vendor
print("\n========== NEGATIVE FARES BY VENDOR ==========")

print(
    df[df["fare_amount"] < 0]["VendorID"].value_counts()
)

print("\n========== ANALYSIS FINISHED ==========")
