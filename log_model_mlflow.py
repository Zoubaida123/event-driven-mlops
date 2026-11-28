
import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Configuration de MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("NYC-Taxi-Fare-Prediction")

# 2. Chargement du modèle sauvegardé
print("Chargement du modèle...")

model = joblib.load(
    "src/models/random_forest_baseline.joblib"
)

# 3. Chargement du jeu de test
test_df = pd.read_parquet("data/processed/test.parquet")

test_df = test_df.sample(
    n=min(100_000, len(test_df)),
    random_state=42
)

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

X_test = test_df[features]
y_test = test_df["fare_amount"]

# 4. Prédictions
print("Calcul des prédictions...")

predictions = model.predict(X_test)

# 5. Calcul des métriques
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

# 6. Enregistrement dans MLflow
with mlflow.start_run(run_name="random_forest_baseline"):

    # Paramètres
    mlflow.log_param("model_type", "RandomForestRegressor")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 20)
    mlflow.log_param("min_samples_leaf", 2)
    mlflow.log_param("train_sample_size", 200000)
    mlflow.log_param("test_sample_size", len(test_df))
    mlflow.log_param("random_state", 42)

    # Métriques
    mlflow.log_metric("MAE", mae)
    mlflow.log_metric("RMSE", rmse)
    mlflow.log_metric("R2", r2)

    # Modèle
    mlflow.sklearn.log_model(
        sk_model=model,
        name="random_forest_model",
        skops_trusted_types=[
            "numpy.dtype",
            "sklearn.tree._tree.Tree"
        ]
    )

    print("\nEnregistrement MLflow terminé !")

print("\n========== MLFLOW RESULTS ==========")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.4f}")
