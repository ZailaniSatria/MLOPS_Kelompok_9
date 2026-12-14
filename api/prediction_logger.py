"""Modul pencatatan aktivitas prediksi untuk monitoring K6."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4

LOG_PATH = Path(
    os.getenv(
        "PREDICTION_LOG_PATH",
        "logs/predictions.jsonl",
    )
)

LOG_LOCK = Lock()


def log_prediction(
    features: dict,
    prediction: int,
    failure_probability: float,
    model_version: str,
    latency_ms: float,
) -> str:
    """Menyimpan aktivitas prediksi dalam format JSON Lines."""

    prediction_id = str(uuid4())

    record = {
        "prediction_id": prediction_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "features": features,
        "prediction": prediction,
        "failure_probability": failure_probability,
        "model_version": model_version,
        "latency_ms": latency_ms,
        "actual_label": None,
    }

    LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with LOG_LOCK, LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(record, allow_nan=False) + "\n"
        )

    return prediction_id