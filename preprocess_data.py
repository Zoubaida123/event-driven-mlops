
import pandas as pd
from pathlib import Path

# 1. Chemins des fichiers
input_path = Path("data/raw/yellow_taxi/yellow_tripdata_2026-01.parquet")
output_path = Path("data/processed/yellow_taxi_2026-01_clean.parquet")

# 2. Chargement des données originales
print("Chargement des données...")
df = pd.read_parquet(input_path)

initial_rows = len(df)
print(f"Nombre initial de lignes : {initial_rows:,}")

# 3. Conversion des dates
df["tpep_pickup_datetime"] = pd.to_datetime(
    df["tpep_pickup_datetime"]
)
df["tpep_dropoff_datetime"] = pd.to_datetime(
    df["tpep_dropoff_datetime"]
)

# 4. Calcul de la durée de chaque course en minutes
df["duration_minutes"] = (
    df["tpep_dropoff_datetime"] -
    df["tpep_pickup_datetime"]
).dt.total_seconds() / 60

# 5. Application des règles de nettoyage
print("\nApplication des règles de nettoyage...")

# Garder uniquement les courses de janvier 2026
df = df[
    (df["tpep_pickup_datetime"] >= "2026-01-01") &
    (df["tpep_pickup_datetime"] < "2026-02-01")
]

# Garder les tarifs strictement positifs et inférieurs ou égaux à 200 $
df = df[
    (df["fare_amount"] > 0) &
    (df["fare_amount"] <= 200)
]

# Garder les distances entre 0 et 100 miles (0 exclu)
df = df[
    (df["trip_distance"] > 0) &
    (df["trip_distance"] <= 100)
]

# Garder les durées entre 0 et 240 minutes (0 exclu)
df = df[
    (df["duration_minutes"] > 0) &
    (df["duration_minutes"] <= 240)
]

# 6. Affichage du bilan
final_rows = len(df)
removed_rows = initial_rows - final_rows
removed_percentage = (removed_rows / initial_rows) * 100

print("\n========== CLEANING REPORT ==========")
print(f"Lignes initiales : {initial_rows:,}")
print(f"Lignes conservées : {final_rows:,}")
print(f"Lignes supprimées : {removed_rows:,}")
print(f"Pourcentage supprimé : {removed_percentage:.2f}%")

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 7. Sauvegarde du dataset nettoyé
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(output_path, index=False)

print(f"\nDataset nettoyé sauvegardé dans : {output_path}")
print("\n========== PREPROCESSING FINISHED ==========")
