import logging

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.model_loader import (
    FEATURES,
    MODEL_NAME,
    get_champion_version,
    get_model,
    get_model_info,
)
from api.schemas import PredictionRequest, PredictionResponse


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="NYC Taxi Fare Prediction API",
    description="Prediction API connected to the MLflow Champion model.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "message": "NYC Taxi Fare Prediction API",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    try:
        version = get_champion_version()

        return {
            "status": "healthy",
            "model_name": MODEL_NAME,
            "champion_version": version,
        }

    except Exception as exc:
        logger.exception("Health check failed")
        raise HTTPException(
            status_code=503,
            detail=f"Model registry unavailable: {str(exc)}",
        )


@app.get("/model-info")
def model_info():
    try:
        return get_model_info()

    except Exception as exc:
        logger.exception("Could not retrieve model information")
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    try:
        model, version = get_model()

        input_data = pd.DataFrame(
            [request.model_dump()],
            columns=FEATURES,
        )

        prediction = model.predict(input_data)
        predicted_fare = float(prediction[0])

        return PredictionResponse(
            predicted_fare=round(predicted_fare, 2),
            model_name=MODEL_NAME,
            model_version=version,
        )

    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}",
        )