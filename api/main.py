"""FastAPI untuk pelayanan prediksi kegagalan mesin AI4I 2020."""

import logging
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request

from api.model_loader import load_champion
from api.prediction_logger import log_prediction
from api.schemas import PredictionRequest, PredictionResponse

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Memuat model champion ketika aplikasi dijalankan."""

    app.state.champion = load_champion()

    yield

    app.state.champion = None


app = FastAPI(
    title="Machine Failure Prediction API",
    description="MLOps Kelompok 9 - AI4I 2020",
    version="0.2.0",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request):
    """Memeriksa status aplikasi dan ketersediaan model."""

    champion = request.app.state.champion

    return {
        "status": "ok" if champion else "degraded",
        "model_loaded": champion is not None,
        "model_version": (
            champion.version if champion else None
        ),
        "decision_threshold": (
            champion.decision_threshold if champion else None
        ),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(data: PredictionRequest, request: Request):
    """Melakukan prediksi menggunakan threshold champion."""

    champion = request.app.state.champion

    if champion is None:
        raise HTTPException(
            status_code=503,
            detail="Model champion is not available yet.",
        )

    start_time = perf_counter()

    try:
        features = data.to_dataframe()

        model = champion.model

        classes = list(model.classes_)
        positive_index = classes.index(1)

        probability = float(
            model.predict_proba(features)[0][positive_index]
        )

        prediction = int(
            probability >= champion.decision_threshold
        )

        response = PredictionResponse(
            prediction=prediction,
            failure_probability=probability,
            model_version=champion.version,
        )

        latency_ms = (
            perf_counter() - start_time
        ) * 1000

        log_prediction(
            features=data.model_dump(),
            prediction=prediction,
            failure_probability=probability,
            model_version=champion.version,
            latency_ms=latency_ms,
        )

        return response

    except Exception as exc:
        logger.exception("Proses prediksi gagal.")

        raise HTTPException(
            status_code=500,
            detail="Prediction process failed.",
        ) from exc