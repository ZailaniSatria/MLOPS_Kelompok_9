"""Modul pemuatan model champion dari MLflow Model Registry."""

import logging
import math
from dataclasses import dataclass
from typing import Any

import mlflow.sklearn
from mlflow import MlflowClient

logger = logging.getLogger(__name__)

MODEL_NAME = "machine_failure_prediction"
MODEL_ALIAS = "champion"


@dataclass
class LoadedModel:
    """Menyimpan model dan metadata versi yang digunakan API."""

    model: Any
    version: str
    run_id: str
    decision_threshold: float = 0.50


def validate_threshold(value) -> float:
    """Memastikan decision threshold berada pada rentang valid."""

    threshold = float(value)

    if not math.isfinite(threshold):
        raise ValueError("Decision threshold harus bernilai finite.")

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Decision threshold harus berada pada rentang 0 sampai 1."
        )

    return threshold


def load_champion() -> LoadedModel | None:
    """Memuat model champion dan threshold dari MLflow Registry."""

    try:
        client = MlflowClient()

        model_version = client.get_model_version_by_alias(
            name=MODEL_NAME,
            alias=MODEL_ALIAS,
        )

        model_uri = (
            f"models:/{MODEL_NAME}/{model_version.version}"
        )

        model = mlflow.sklearn.load_model(model_uri)

        if not callable(getattr(model, "predict_proba", None)):
             raise TypeError(
        "Model tidak mendukung predict_proba."
            )

        if not hasattr(model, "classes_"):
            raise ValueError(
                "Model tidak memiliki informasi kelas."
            )

        if set(model.classes_) != {0, 1}:
            raise ValueError(
                "Model harus memiliki kelas 0 dan 1."
            )

        if not model_version.run_id:
            raise ValueError(
                "Run ID model champion tidak tersedia."
            )

        run = client.get_run(model_version.run_id)

        threshold_value = run.data.params.get(
            "decision_threshold"
        )

        if threshold_value is None:
            raise ValueError(
                "Decision threshold champion tidak tersedia."
            )

        decision_threshold = validate_threshold(
            threshold_value
        )

        logger.info(
            "Champion version=%s threshold=%s berhasil dimuat.",
            model_version.version,
            decision_threshold,
        )

        return LoadedModel(
            model=model,
            version=str(model_version.version),
            run_id=model_version.run_id,
            decision_threshold=decision_threshold,
        )

    except Exception:
        logger.exception("Model champion gagal dimuat.")
        return None