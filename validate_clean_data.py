
import pandas as pd

file_path = "data/processed/yellow_taxi_2026-01_clean.parquet"

print("Chargement du dataset nettoyé...")
df = pd.read_parquet(file_path)

print("\n========== DATASET INFORMATION ==========")
print(f"Nombre de lignes : {len(df):,}")
print(f"Nombre de colonnes : {len(df.columns)}")

print("\n========== DATE VERIFICATION ==========")
print("Date minimale :", df["tpep_pickup_datetime"].min())
print("Date maximale :", df["tpep_pickup_datetime"].max())

print("\n========== FARE VERIFICATION ==========")
print("Tarif minimum :", df["fare_amount"].min())
print("Tarif maximum :", df["fare_amount"].max())

print("\n========== DISTANCE VERIFICATION ==========")
print("Distance minimum :", df["trip_distance"].min())
print("Distance maximum :", df["trip_distance"].max())

print("\n========== DURATION VERIFICATION ==========")
print("Durée minimum :", df["duration_minutes"].min())
print("Durée maximum :", df["duration_minutes"].max())

print("\n========== DATA QUALITY ==========")
print("Nombre de doublons :", df.duplicated().sum())
print("Valeurs manquantes passenger_count :",
      df["passenger_count"].isnull().sum())

# Vérification automatique des règles
assert (df["fare_amount"] > 0).all()
assert (df["fare_amount"] <= 200).all()
assert (df["trip_distance"] > 0).all()
assert (df["trip_distance"] <= 100).all()
assert (df["duration_minutes"] > 0).all()
assert (df["duration_minutes"] <= 240).all()

assert (df["tpep_pickup_datetime"] >= "2026-01-01").all()
assert (df["tpep_pickup_datetime"] < "2026-02-01").all()

print("\nSUCCESS: Toutes les règles de nettoyage sont respectées !")
