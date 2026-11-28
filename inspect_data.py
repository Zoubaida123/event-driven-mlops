
import pandas as pd

# 1. Load January dataset
file_path = "data/raw/yellow_taxi/yellow_tripdata_2026-01.parquet"

df = pd.read_parquet(file_path)

# 2. Display dataset dimensions
print("\n--- DATASET SHAPE ---")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 3. Display column names
print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

# 4. Display data types
print("\n--- DATA TYPES ---")
print(df.dtypes)

# 5. Display missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 6. Display first 5 rows
print("\n--- FIRST 5 ROWS ---")
print(df.head())

# 7. Display statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())
