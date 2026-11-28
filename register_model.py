
import mlflow

# 1. Connexion à notre base MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# 2. Récupération de notre expérience
experiment = mlflow.get_experiment_by_name(
    "NYC-Taxi-Fare-Prediction"
)

if experiment is None:
    raise Exception("Expérience MLflow introuvable.")

# 3. Recherche du modèle déjà enregistré dans les artefacts
logged_models = mlflow.search_logged_models(
    experiment_ids=[experiment.experiment_id],
    filter_string="name = 'random_forest_model'",
    output_format="list"
)

if not logged_models:
    raise Exception("Modèle random_forest_model introuvable.")

# 4. Récupération de son identifiant
logged_model = logged_models[0]

print("Modèle trouvé :", logged_model.name)
print("Model ID :", logged_model.model_id)

# 5. Enregistrement dans le Model Registry
model_name = "NYC-Taxi-Fare-Predictor"

model_uri = f"models:/{logged_model.model_id}"

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=model_name
)

print("\n========== MODEL REGISTRY ==========")
print("Nom :", registered_model.name)
print("Version :", registered_model.version)
print("Statut :", registered_model.status)

print("\nEnregistrement dans le Model Registry terminé !")
