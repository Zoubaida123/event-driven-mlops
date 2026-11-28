
import pandas as pd
from pathlib import Path

# 1. Chargement du dataset nettoyé
input_path = "data/processed/yellow_taxi_2026-01_clean.parquet"

print("Chargement des données...")
df = pd.read_parquet(input_path)

# 2. Création de nouvelles variables
df["pickup_hour"] = df["tpep_pickup_datetime"].dt.hour

df["pickup_day_of_week"] = (
    df["tpep_pickup_datetime"].dt.day_of_week
)

# 3. Sélection des variables utiles
features = [
    "trip_distance",
    "duration_minutes",
    "passenger_count",
    "pickup_hour",
    "pickup_day_of_week",
    "PULocationID",
    "DOLocationID",
    "VendorID"
]

target = "fare_amount"

# 4. Création du dataset final pour le modèle
model_df = df[features + [target]].copy()

# 5. Séparation chronologique
cutoff_date = pd.Timestamp("2026-01-26")

train_df = model_df[
    df["tpep_pickup_datetime"] < cutoff_date
]

test_df = model_df[
    df["tpep_pickup_datetime"] >= cutoff_date
]

# 6. Sauvegarde
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

train_df.to_parquet(
    output_dir / "train.parquet",
    index=False
)

test_df.to_parquet(
    output_dir / "test.parquet",
    index=False
)

# 7. Rapport
print("\n========== FEATURE ENGINEERING REPORT ==========")
print("Nombre de variables :", len(features))
print("Variable cible :", target)

print("\nNombre de lignes d'entraînement :", len(train_df))
print("Nombre de lignes de test :", len(test_df))

print("\nVariables utilisées :")
print(features)

print("\n========== FEATURE ENGINEERING FINISHED ==========")
