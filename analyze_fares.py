
import pandas as pd

file_path = "data/raw/yellow_taxi/yellow_tripdata_2026-01.parquet"
df = pd.read_parquet(file_path)

# Keep positive fares only for this investigation
positive_fares = df[df["fare_amount"] > 0]

print("\n========== POSITIVE FARE DISTRIBUTION ==========")

print(
    positive_fares["fare_amount"].describe(
        percentiles=[0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
    )
)

# Count unusually high fares
print("\n========== HIGH FARES ==========")

for threshold in [100, 200, 500, 1000]:
    count = (positive_fares["fare_amount"] > threshold).sum()
    print(f"Fares above ${threshold}: {count}")

# Inspect the highest fares
print("\n========== TOP 15 HIGHEST FARES ==========")

print(
    positive_fares.nlargest(15, "fare_amount")[
        [
            "trip_distance",
            "fare_amount",
            "total_amount",
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime"
        ]
    ].to_string(index=False)
)

print("\n========== ANALYSIS FINISHED ==========")
