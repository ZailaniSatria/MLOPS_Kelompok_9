"""Pengujian adapter MLflow Registry untuk K7."""

from unittest.mock import Mock

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INTERNAL_ERROR,
    RESOURCE_DOES_NOT_EXIST,
)

from src.models.registry_adapter import load_champion_model


@pytest.fixture
def registry_client():
    client = Mock()

    registered_version = Mock()
    registered_version.version = "3"
    registered_version.run_id = "test-run-001"
    registered_version.tags = {
        "algorithm": "random_forest",
    }

    client.get_model_version_by_alias.return_value = (
        registered_version
    )

    client.get_run.return_value.data.params = {
        "decision_threshold": "0.65",
    }

    return client


def test_load_champion(
    monkeypatch,
    registry_client,
):
    model = Mock()
    model.classes_ = [0, 1]

    loader = Mock(return_value=model)

    monkeypatch.setattr(
        "src.models.registry_adapter.mlflow.sklearn.load_model",
        loader,
    )

    result = load_champion_model(
        "machine_failure_prediction",
        client=registry_client,
    )

    assert result.model is model
    assert result.version == "3"
    assert result.run_id == "test-run-001"
    assert result.algorithm == "random_forest"
    assert result.decision_threshold == 0.65

    registry_client.get_run.assert_called_once_with(
        "test-run-001"
    )

    registry_client.get_model_version_by_alias.assert_called_once_with(
        name="machine_failure_prediction",
        alias="champion",
    )

    loader.assert_called_once_with(
        "models:/machine_failure_prediction/3"
    )


def test_champion_unavailable(registry_client):
    registry_client.get_model_version_by_alias.side_effect = (
        MlflowException(
            "Champion belum tersedia.",
            error_code=RESOURCE_DOES_NOT_EXIST,
        )
    )

    result = load_champion_model(
        "machine_failure_prediction",
        client=registry_client,
    )

    assert result is None


def test_registry_error(registry_client):
    registry_client.get_model_version_by_alias.side_effect = (
        MlflowException(
            "Registry mengalami gangguan.",
            error_code=INTERNAL_ERROR,
        )
    )

    with pytest.raises(MlflowException):
        load_champion_model(
            "machine_failure_prediction",
            client=registry_client,
        )


def test_invalid_champion_model(
    monkeypatch,
    registry_client,
):
    monkeypatch.setattr(
        "src.models.registry_adapter.mlflow.sklearn.load_model",
        Mock(return_value=object()),
    )

    with pytest.raises(
        TypeError,
        match="predict",
    ):
        load_champion_model(
            "machine_failure_prediction",
            client=registry_client,
        )


def test_champion_without_algorithm(
    monkeypatch,
    registry_client,
):
    registry_client.get_model_version_by_alias.return_value.tags = {}

    model = Mock()
    model.classes_ = [0, 1]

    monkeypatch.setattr(
        "src.models.registry_adapter.mlflow.sklearn.load_model",
        Mock(return_value=model),
    )

    result = load_champion_model(
        "machine_failure_prediction",
        client=registry_client,
    )

    assert result.algorithm is None


def test_champion_without_predict_proba(
    monkeypatch,
    registry_client,
):
    model = Mock(
        spec=["predict", "classes_"]
    )

    model.classes_ = [0, 1]

    monkeypatch.setattr(
        "src.models.registry_adapter.mlflow.sklearn.load_model",
        Mock(return_value=model),
    )

    with pytest.raises(
        TypeError,
        match="predict_proba",
    ):
        load_champion_model(
            "machine_failure_prediction",
            client=registry_client,
        )


@pytest.mark.parametrize(
    "threshold",
    ["-0.1", "1.1", "nan", "inf", "invalid"],
)
def test_invalid_decision_threshold(
    monkeypatch,
    registry_client,
    threshold,
):
    model = Mock()
    model.classes_ = [0, 1]

    registry_client.get_run.return_value.data.params = {
        "decision_threshold": threshold,
    }

    monkeypatch.setattr(
        "src.models.registry_adapter.mlflow.sklearn.load_model",
        Mock(return_value=model),
    )

    with pytest.raises(ValueError):
        load_champion_model(
            "machine_failure_prediction",
            client=registry_client,
        )


def test_missing_decision_threshold(
    monkeypatch,
    registry_client,
):
    model = Mock()
    model.classes_ = [0, 1]

    registry_client.get_run.return_value.data.params = {}

    monkeypatch.setattr(
        "src.models.registry_adapter.mlflow.sklearn.load_model",
        Mock(return_value=model),
    )

    result = load_champion_model(
        "machine_failure_prediction",
        client=registry_client,
    )

    assert result.decision_threshold is None
