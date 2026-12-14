"""Modul pemuatan model champion dari MLflow Model Registry."""

import logging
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


def load_champion() -> LoadedModel | None:
    """Memuat model champion tanpa menggunakan model pengganti palsu."""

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

        if not hasattr(model, "predict_proba"):
            raise ValueError(
                "Model tidak mendukung predict_proba."
            )

        if not hasattr(model, "classes_"):
            raise ValueError(
                "Model tidak memiliki informasi kelas."
            )

        return LoadedModel(
            model=model,
            version=str(model_version.version),
            run_id=model_version.run_id,
        )

    except Exception:
        logger.exception("Model champion gagal dimuat.")
        return None