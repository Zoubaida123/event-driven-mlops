
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# 1. Connexion à MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 2. Chargement du modèle Champion depuis MLflow
model_uri = "models:/NYC-Taxi-Fare-Predictor@champion"

print("Loading Champion model...")
model = mlflow.sklearn.load_model(model_uri)

print("Champion model loaded successfully!")

# 3. Chargement des données de test
test = pd.read_parquet("data/processed/test.parquet")

# Même échantillon que celui utilisé dans train_model.py
test = test.sample(n=100_000, random_state=42)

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

X_test = test[features]
y_test = test["fare_amount"]

# 4. Prédictions
print("\nGenerating predictions...")
predictions = model.predict(X_test)

# 5. Évaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n========== CHAMPION EVALUATION ==========")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2:   {r2:.4f}")
