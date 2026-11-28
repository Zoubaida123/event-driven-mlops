
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Chargement des données
print("Chargement des datasets...")

train_df = pd.read_parquet("data/processed/train.parquet")
test_df = pd.read_parquet("data/processed/test.parquet")

# 2. Échantillonnage pour limiter le temps d'entraînement
train_df = train_df.sample(
    n=min(200_000, len(train_df)),
    random_state=42
)

test_df = test_df.sample(
    n=min(100_000, len(test_df)),
    random_state=42
)

print(f"Nombre de lignes train : {len(train_df):,}")
print(f"Nombre de lignes test : {len(test_df):,}")

# 3. Séparation des variables explicatives et de la cible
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

X_train = train_df[features]
y_train = train_df[target]

X_test = test_df[features]
y_test = test_df[target]

# 4. Définition des variables numériques et catégorielles
numeric_features = [
    "trip_distance",
    "duration_minutes",
    "passenger_count",
    "pickup_hour",
    "pickup_day_of_week"
]

categorical_features = [
    "PULocationID",
    "DOLocationID",
    "VendorID"
]

# 5. Préparation des données numériques
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# 6. Préparation des données catégorielles
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# 7. Regroupement des transformations
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 8. Création du modèle
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

# 9. Entraînement
print("\n========== MODEL TRAINING ==========")

model.fit(X_train, y_train)

print("Entraînement terminé !")

# 10. Prédictions
print("\nCalcul des prédictions...")

predictions = model.predict(X_test)

# 11. Évaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n========== MODEL EVALUATION ==========")
print(f"MAE  : {mae:.2f} $")
print(f"RMSE : {rmse:.2f} $")
print(f"R2   : {r2:.4f}")

# 12. Sauvegarde du modèle
model_dir = Path("src/models")
model_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(model, model_dir / "random_forest_baseline.joblib")

print("\nModèle sauvegardé dans :")
print("src/models/random_forest_baseline.joblib")

print("\n========== TRAINING FINISHED ==========")
