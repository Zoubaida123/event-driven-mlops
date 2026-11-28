
import mlflow
from mlflow import MlflowClient

# 1. Connexion à MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

client = MlflowClient()

# 2. Nom du modèle et version
model_name = "NYC-Taxi-Fare-Predictor"
model_version = "1"

# 3. Attribution de l'alias champion
client.set_registered_model_alias(
    name=model_name,
    alias="champion",
    version=model_version
)

# 4. Vérification
champion = client.get_model_version_by_alias(
    name=model_name,
    alias="champion"
)

print("\n========== CHAMPION MODEL ==========")
print("Nom :", champion.name)
print("Version :", champion.version)
print("Alias :", "champion")

print("\nLe modèle Champion est configuré avec succès !")
