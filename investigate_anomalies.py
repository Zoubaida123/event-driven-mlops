
import pandas as pd

file_path = "data/raw/yellow_taxi/yellow_tripdata_2026-01.parquet"
df = pd.read_parquet(file_path)

# 1. Check records outside January
print("\n========== DATES OUTSIDE JANUARY ==========")

outside_january = df[
    (df["tpep_pickup_datetime"] < "2026-01-01") |
    (df["tpep_pickup_datetime"] >= "2026-02-01")
]

print("Number of records:", len(outside_january))
print(outside_january[
    ["tpep_pickup_datetime", "tpep_dropoff_datetime"]
].head(10))

# 2. Investigate negative fares
print("\n========== NEGATIVE FARES ==========")

negative_fares = df[df["fare_amount"] < 0]

print("Number:", len(negative_fares))
print(negative_fares[
    ["VendorID", "trip_distance", "fare_amount", "total_amount"]
].head(10))

# 3. Investigate extreme distances
print("\n========== EXTREME DISTANCES ==========")

extreme_distances = df[df["trip_distance"] > 100]

print("Number:", len(extreme_distances))
print(extreme_distances[
    ["trip_distance", "fare_amount", "total_amount"]
].head(10))

# 4. Investigate zero distances
print("\n========== ZERO DISTANCES ==========")

zero_distances = df[df["trip_distance"] == 0]

print("Number:", len(zero_distances))
print(zero_distances[
    ["trip_distance", "fare_amount", "total_amount"]
].head(10))

# 5. Investigate missing passenger counts
print("\n========== MISSING PASSENGERS ==========")

missing_passengers = df[df["passenger_count"].isnull()]

print("Number:", len(missing_passengers))
print("Vendor distribution:")
print(missing_passengers["VendorID"].value_counts())

# 6. Investigate negative and zero durations
print("\n========== INVALID DURATIONS ==========")

duration = (
    df["tpep_dropoff_datetime"] -
    df["tpep_pickup_datetime"]
).dt.total_seconds() / 60

invalid_duration = df[duration <= 0]

print("Number:", len(invalid_duration))
print(invalid_duration[
    ["tpep_pickup_datetime", "tpep_dropoff_datetime",
     "trip_distance", "fare_amount"]
].head(10))

print("\n========== INVESTIGATION FINISHED ==========")
