"""Pengujian adapter integrasi K4 dan K6."""

import json

import pytest

from api.monitoring_adapter import (
    load_prediction_logs,
    prepare_drift_data,
    prepare_performance_data,
)
from src.features.preprocess import RAW_FEATURE_COLUMNS


@pytest.fixture
def sample_record():
    return {
        "prediction_id": "test-001",
        "timestamp": "2026-12-14T12:00:00+00:00",
        "features": {
            "type": "M",
            "air_temperature_k": 298.1,
            "process_temperature_k": 308.6,
            "rotational_speed_rpm": 1551,
            "torque_nm": 42.8,
            "tool_wear_min": 100,
        },
        "prediction": 1,
        "failure_probability": 0.85,
        "model_version": "1",
        "latency_ms": 12.5,
        "actual_label": None,
    }


def test_load_prediction_logs(tmp_path, sample_record):
    path = tmp_path / "predictions.jsonl"

    path.write_text(
        json.dumps(sample_record) + "\n",
        encoding="utf-8",
    )

    logs = load_prediction_logs(path)

    assert len(logs) == 1
    assert logs.loc[0, "Type"] == "M"
    assert logs.loc[0, "Torque [Nm]"] == 42.8
    assert logs.loc[0, "prediction"] == 1


def test_missing_log_file(tmp_path):
    logs = load_prediction_logs(
        tmp_path / "missing.jsonl"
    )

    assert logs.empty


def test_prepare_drift_data(tmp_path, sample_record):
    path = tmp_path / "predictions.jsonl"

    path.write_text(
        json.dumps(sample_record),
        encoding="utf-8",
    )

    logs = load_prediction_logs(path)
    drift = prepare_drift_data(logs)

    assert list(drift.columns) == list(
        RAW_FEATURE_COLUMNS
    )
    assert drift.shape == (1, 6)


def test_performance_without_labels(
    tmp_path,
    sample_record,
):
    path = tmp_path / "predictions.jsonl"

    path.write_text(
        json.dumps(sample_record),
        encoding="utf-8",
    )

    logs = load_prediction_logs(path)

    assert prepare_performance_data(logs) == (
        None,
        None,
        None,
    )


def test_performance_with_labels(
    tmp_path,
    sample_record,
):
    sample_record["actual_label"] = 1

    path = tmp_path / "predictions.jsonl"

    path.write_text(
        json.dumps(sample_record),
        encoding="utf-8",
    )

    logs = load_prediction_logs(path)

    y_true, y_pred, probabilities = (
        prepare_performance_data(logs)
    )

    assert y_true.tolist() == [1]
    assert y_pred.tolist() == [1]
    assert probabilities.tolist() == [0.85]


def test_invalid_log(tmp_path):
    path = tmp_path / "predictions.jsonl"

    path.write_text(
        "invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="baris 1"):
        load_prediction_logs(path)
def test_integration_k4_k6(tmp_path, sample_record):
    from src.monitoring.drift_report import feature_psi
    from src.monitoring.performance import evaluate_performance

    first = {
        **sample_record,
        "actual_label": 1,
    }

    second = {
        **sample_record,
        "prediction_id": "test-002",
        "prediction": 0,
        "failure_probability": 0.15,
        "actual_label": 0,
    }

    path = tmp_path / "predictions.jsonl"

    path.write_text(
        json.dumps(first) + "\n"
        + json.dumps(second) + "\n",
        encoding="utf-8",
    )

    logs = load_prediction_logs(path)
    current = prepare_drift_data(logs)

    # Menguji kompatibilitas dengan fungsi PSI K6.
    psi = feature_psi(current, current)

    assert len(psi) == 6
    assert all(value == 0.0 for value in psi.values())

    # Menguji kompatibilitas evaluasi performa K6.
    y_true, y_pred, probabilities = (
        prepare_performance_data(logs)
    )

    metrics = evaluate_performance(
        y_true,
        y_pred,
        probabilities,
        min_failures=1,
    )

    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert metrics["reason"] is None
