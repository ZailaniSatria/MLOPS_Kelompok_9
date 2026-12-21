"""Pengujian pemuatan champion dan decision threshold dari MLflow."""

from unittest.mock import Mock

import numpy as np
import pytest

from api.model_loader import load_champion, validate_threshold


@pytest.fixture
def registry_mock(monkeypatch):
    """Menyiapkan simulasi MLflow Registry."""

    client = Mock()

    version = Mock()
    version.version = "3"
    version.run_id = "test-run-123"

    client.get_model_version_by_alias.return_value = version

    run = Mock()
    run.data.params = {
        "decision_threshold": "0.65"
    }

    client.get_run.return_value = run

    model = Mock()
    model.classes_ = np.array([0, 1])
    model.predict_proba.return_value = np.array(
        [[0.40, 0.60]]
    )

    loader = Mock(return_value=model)

    monkeypatch.setattr(
        "api.model_loader.MlflowClient",
        lambda: client,
    )

    monkeypatch.setattr(
        "api.model_loader.mlflow.sklearn.load_model",
        loader,
    )

    return client, version, run, model, loader


@pytest.mark.parametrize(
    "value, expected",
    [
        ("0.65", 0.65),
        (0.50, 0.50),
        (0, 0.0),
        (1, 1.0),
    ],
)
def test_valid_threshold(value, expected):
    assert validate_threshold(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        -0.1,
        1.1,
        "invalid",
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_threshold(value):
    with pytest.raises(ValueError):
        validate_threshold(value)


def test_load_champion_success(registry_mock):
    client, _, _, model, loader = registry_mock

    champion = load_champion()

    assert champion is not None
    assert champion.model is model
    assert champion.version == "3"
    assert champion.run_id == "test-run-123"
    assert champion.decision_threshold == 0.65

    client.get_model_version_by_alias.assert_called_once_with(
        name="machine_failure_prediction",
        alias="champion",
    )

    client.get_run.assert_called_once_with(
        "test-run-123"
    )

    loader.assert_called_once_with(
        "models:/machine_failure_prediction/3"
    )


def test_missing_threshold(registry_mock):
    _, _, run, _, _ = registry_mock

    run.data.params = {}

    assert load_champion() is None


def test_invalid_registry_threshold(registry_mock):
    _, _, run, _, _ = registry_mock

    run.data.params = {
        "decision_threshold": "1.5"
    }

    assert load_champion() is None


def test_missing_run_id(registry_mock):
    _, version, _, _, _ = registry_mock

    version.run_id = None

    assert load_champion() is None


def test_champion_unavailable(registry_mock):
    client, _, _, _, _ = registry_mock

    client.get_model_version_by_alias.side_effect = RuntimeError(
        "Champion belum tersedia."
    )

    assert load_champion() is None


def test_invalid_model_classes(registry_mock):
    _, _, _, model, _ = registry_mock

    model.classes_ = np.array([0, 1, 2])

    assert load_champion() is None


def test_model_without_predict_proba(registry_mock):
    _, _, _, model, _ = registry_mock

    model.predict_proba = None

    assert load_champion() is None