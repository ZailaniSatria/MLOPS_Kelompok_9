"""Pengujian endpoint dan integrasi API prediksi AI4I 2020."""

import json
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.model_loader import LoadedModel

VALID_PAYLOAD = {
    "type": "L",
    "air_temperature_k": 300.0,
    "process_temperature_k": 310.0,
    "rotational_speed_rpm": 1500,
    "torque_nm": 40.0,
    "tool_wear_min": 100,
}


@pytest.fixture
def mock_champion():
    """Menyediakan model simulasi khusus pengujian."""

    model = Mock()
    model.classes_ = np.array([0, 1])
    model.predict.return_value = np.array([1])
    model.predict_proba.return_value = np.array([[0.15, 0.85]])

    return LoadedModel(
        model=model,
        version="test-1",
        run_id="fixture-run",
    )


@pytest.fixture
def client(monkeypatch, mock_champion, tmp_path):
    """Menjalankan API dengan model dan lokasi log sementara."""

    monkeypatch.setattr(
        "api.main.load_champion",
        lambda: mock_champion,
    )

    monkeypatch.setattr(
        "api.prediction_logger.LOG_PATH",
        tmp_path / "predictions.jsonl",
    )

    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True
    assert response.json()["model_version"] == "test-1"


def test_prediction(client):
    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    assert response.json()["prediction"] == 1
    assert response.json()["failure_probability"] == 0.85
    assert response.json()["model_version"] == "test-1"


def test_invalid_machine_type(client):
    payload = {**VALID_PAYLOAD, "type": "X"}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_invalid_temperature(client):
    payload = {
        **VALID_PAYLOAD,
        "air_temperature_k": 500,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_missing_feature(client):
    payload = VALID_PAYLOAD.copy()
    payload.pop("torque_nm")

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_extra_feature(client):
    payload = {**VALID_PAYLOAD, "UDI": 100}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_no_champion(monkeypatch):
    monkeypatch.setattr(
        "api.main.load_champion",
        lambda: None,
    )

    with TestClient(app) as test_client:
        health = test_client.get("/health")

        assert health.json()["model_loaded"] is False
        assert health.json()["status"] == "degraded"

        response = test_client.post(
            "/predict",
            json=VALID_PAYLOAD,
        )

        assert response.status_code == 503


def test_prediction_log(client, tmp_path):
    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200

    log_path = tmp_path / "predictions.jsonl"

    assert log_path.exists()

    record = json.loads(
        log_path.read_text(encoding="utf-8")
    )

    assert record["prediction"] == 1
    assert record["failure_probability"] == 0.85
    assert record["model_version"] == "test-1"
    assert record["features"] == VALID_PAYLOAD
    assert record["actual_label"] is None
    assert record["latency_ms"] >= 0
    assert record["prediction_id"]
    assert record["timestamp"]


def test_positive_class_mapping(client, mock_champion):
    mock_champion.model.classes_ = np.array([1, 0])
    mock_champion.model.predict_proba.return_value = np.array(
        [[0.85, 0.15]]
    )

    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    assert response.json()["failure_probability"] == 0.85