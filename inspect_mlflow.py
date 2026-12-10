
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

model_name = "NYC-Taxi-Fare-Predictor"

print("\n========== MODEL REGISTRY ==========")

try:
    versions = client.search_model_versions(
        f"name='{model_name}'"
    )

    for version in versions:
        print(f"\nModel version: {version.version}")
        print(f"Status: {version.status}")
        print(f"Run ID: {version.run_id}")
        print(f"Source: {version.source}")

        if version.run_id:
            run = client.get_run(version.run_id)
            print("Metrics:", run.data.metrics)

    print("\n========== CHAMPION ALIAS ==========")

    champion = client.get_model_version_by_alias(
        name=model_name,
        alias="champion"
    )

    print("Champion version:", champion.version)

except Exception as error:
    print("MLflow inspection error:", error)
