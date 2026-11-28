
import pandas as pd

# Load January data
file_path = "data/raw/yellow_taxi/yellow_tripdata_2026-01.parquet"
df = pd.read_parquet(file_path)

print("\n========== 1. DATE RANGE ==========")

print("Earliest pickup:", df["tpep_pickup_datetime"].min())
print("Latest pickup:", df["tpep_pickup_datetime"].max())

print("\n========== 2. MISSING VALUES (%) ==========")

missing = df.isnull().sum()
missing_percentage = (missing / len(df)) * 100

print(pd.DataFrame({
    "Missing values": missing,
    "Percentage": missing_percentage.round(2)
}))

print("\n========== 3. FARE AMOUNT ==========")

print(df["fare_amount"].describe(
    percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
))

print("\nNegative fares:", (df["fare_amount"] < 0).sum())
print("Zero fares:", (df["fare_amount"] == 0).sum())

print("\n========== 4. TRIP DISTANCE ==========")

print(df["trip_distance"].describe())

print("Negative distances:", (df["trip_distance"] < 0).sum())
print("Zero distances:", (df["trip_distance"] == 0).sum())

print("\n========== 5. TRIP DURATION ==========")

duration = (
    df["tpep_dropoff_datetime"]
    - df["tpep_pickup_datetime"]
).dt.total_seconds() / 60

print(duration.describe())

print("Negative durations:", (duration < 0).sum())
print("Zero durations:", (duration == 0).sum())

print("\n========== 6. PASSENGER COUNT ==========")

print(df["passenger_count"].value_counts(dropna=False).sort_index())

print("\n========== INVESTIGATION COMPLETED ==========")
