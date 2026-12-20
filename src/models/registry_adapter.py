"""Adapter MLflow Model Registry untuk automated retraining K7."""

import math
from dataclasses import dataclass
from typing import Any

import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


@dataclass
class ChampionModel:
    """Model champion beserta metadata registrasinya."""

    model: Any
    model_name: str
    version: str
    run_id: str
    algorithm: str | None
    decision_threshold: float | None = None


def validate_threshold(value) -> float:
    """Memastikan threshold berada pada rentang yang valid."""

    threshold = float(value)

    if not math.isfinite(threshold):
        raise ValueError(
            "Decision threshold harus bernilai finite."
        )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Decision threshold harus berada pada rentang 0 sampai 1."
        )

    return threshold


def load_champion_model(
    model_name,
    *,
    alias="champion",
    client=None,
):
    """Memuat champion dan threshold berdasarkan MLflow Registry."""

    if client is None:
        client = MlflowClient()

    try:
        registered_version = (
            client.get_model_version_by_alias(
                name=model_name,
                alias=alias,
            )
        )

    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None

        raise

    version = str(registered_version.version)

    model_uri = f"models:/{model_name}/{version}"

    model = mlflow.sklearn.load_model(model_uri)

    if not callable(getattr(model, "predict", None)):
        raise TypeError(
            "Champion tidak mendukung predict."
        )

    if not callable(getattr(model, "predict_proba", None)):
        raise TypeError(
            "Champion tidak mendukung predict_proba."
        )

    if not hasattr(model, "classes_"):
        raise ValueError(
            "Champion tidak memiliki informasi kelas."
        )

    algorithm = registered_version.tags.get(
        "algorithm"
    )

    run_id = registered_version.run_id

    decision_threshold = None

    if run_id:
        run = client.get_run(run_id)

        threshold_value = run.data.params.get(
            "decision_threshold"
        )

        if threshold_value is not None:
            decision_threshold = validate_threshold(
                threshold_value
            )

    return ChampionModel(
        model=model,
        model_name=model_name,
        version=version,
        run_id=run_id,
        algorithm=algorithm,
        decision_threshold=decision_threshold,
    )