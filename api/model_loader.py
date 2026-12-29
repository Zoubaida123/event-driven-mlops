from pathlib import Path
from threading import RLock

import mlflow
import mlflow.pyfunc
from mlflow import MlflowClient


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_NAME = "NYC-Taxi-Fare-Predictor"
TRACKING_URI = f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"

FEATURES = [
    "trip_distance",
    "duration_minutes",
    "passenger_count",
    "pickup_hour",
    "pickup_day_of_week",
    "PULocationID",
    "DOLocationID",
    "VendorID",
]

mlflow.set_tracking_uri(TRACKING_URI)

client = MlflowClient()

_model = None
_model_version = None
_model_lock = RLock()


def get_champion_version():
    """Return the version currently assigned to the champion alias."""
    champion = client.get_model_version_by_alias(
        MODEL_NAME, "champion"
    )
    return str(champion.version)


def get_model():
    """
    Return the current champion model.
    Reload it automatically when the champion alias changes.
    """
    global _model, _model_version

    with _model_lock:
        current_version = get_champion_version()

        if _model is None or _model_version != current_version:
            model_uri = f"models:/{MODEL_NAME}/{current_version}"

            _model = mlflow.pyfunc.load_model(model_uri)
            _model_version = current_version

            print(
                f"[MODEL LOADER] Champion loaded: version {_model_version}"
            )

        return _model, _model_version


def get_model_info():
    """Return information about the current champion."""
    current_version = get_champion_version()

    return {
        "model_name": MODEL_NAME,
        "champion_version": current_version,
        "loaded_version": _model_version,
        "is_loaded": _model is not None,
    }