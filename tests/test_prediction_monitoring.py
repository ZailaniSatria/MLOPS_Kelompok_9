"""Pengujian integrasi prediction monitoring K4-K6."""

import json

import pandas as pd
import pytest

from api.monitoring_adapter import prepare_drift_data
from src.features.preprocess import API_TO_CSV_COLUMN_MAP
from src.monitoring.prediction_monitoring import (
    run_prediction_monitoring,
)


@pytest.fixture
def sample_record():
    return {
        "prediction_id": "test-001",
        "timestamp": "2026-12-15T08:00:00+00:00",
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


@pytest.fixture
def monitoring_config(tmp_path, sample_record):
    mapped = {
        csv_name: sample_record["features"][api_name]
        for api_name, csv_name
        in API_TO_CSV_COLUMN_MAP.items()
    }

    reference = prepare_drift_data(
        pd.DataFrame([mapped] * 60)
    )

    reference_path = tmp_path / "train.csv"
    reference.to_csv(reference_path, index=False)

    return {
        "reference_path": reference_path,
        "log_path": tmp_path / "predictions.jsonl",
        "output_dir": tmp_path / "reports",
        "model_version": "1",
        "start_time": "2026-12-15T00:00:00Z",
        "end_time": "2026-12-16T00:00:00Z",
        "psi_threshold": 0.2,
        "recall_drop_threshold": 0.05,
        "min_failures": 1,
    }


@pytest.fixture
def mock_html_report(monkeypatch):
    def fake_report(reference, current, output_path):
        output_path.write_text(
            "<html>Test report</html>",
            encoding="utf-8",
        )
        return output_path

    monkeypatch.setattr(
        "src.monitoring.prediction_monitoring.generate_drift_report",
        fake_report,
    )


def write_logs(path, records):
    path.write_text(
        "\n".join(json.dumps(record) for record in records),
        encoding="utf-8",
    )


def test_missing_prediction_log(monitoring_config):
    result = run_prediction_monitoring(
        **monitoring_config
    )

    assert result["status"] == "NO_PREDICTION_DATA"
    assert result["prediction_rows"] == 0
    assert result["decision"] is None


def test_prediction_without_labels(
    monitoring_config,
    sample_record,
    mock_html_report,
):
    write_logs(
        monitoring_config["log_path"],
        [sample_record],
    )

    result = run_prediction_monitoring(
        **monitoring_config
    )

    assert result["status"] == "PARTIAL_MONITORING"
    assert result["prediction_rows"] == 1
    assert result["labeled_rows"] == 0
    assert result["performance"]["recall"] is None
    assert result["decision"]["trigger"] is False


def test_prediction_with_labels(
    monitoring_config,
    sample_record,
    mock_html_report,
):
    records = [
        {
            **sample_record,
            "actual_label": 1,
        },
        {
            **sample_record,
            "prediction_id": "test-002",
            "prediction": 0,
            "failure_probability": 0.15,
            "actual_label": 0,
        },
    ]

    write_logs(
        monitoring_config["log_path"],
        records,
    )

    result = run_prediction_monitoring(
        **monitoring_config,
        reference_recall=1.0,
    )

    assert result["status"] == "COMPLETE_MONITORING"
    assert result["performance"]["recall"] == 1.0
    assert result["performance"]["f1"] == 1.0
    assert result["performance"]["pr_auc"] == 1.0
    assert result["decision"]["trigger"] is False


def test_filter_model_version_and_period(
    monitoring_config,
    sample_record,
    mock_html_report,
):
    records = [
        sample_record,
        {
            **sample_record,
            "prediction_id": "test-002",
            "model_version": "2",
        },
        {
            **sample_record,
            "prediction_id": "test-003",
            "timestamp": "2026-12-14T08:00:00Z",
        },
    ]

    write_logs(
        monitoring_config["log_path"],
        records,
    )

    result = run_prediction_monitoring(
        **monitoring_config
    )

    assert result["prediction_rows"] == 1
    assert result["model_version"] == "1"


def test_recall_drop_trigger(
    monitoring_config,
    sample_record,
    mock_html_report,
):
    records = [
        {
            **sample_record,
            "prediction": 0,
            "failure_probability": 0.1,
            "actual_label": 1,
        },
        {
            **sample_record,
            "prediction_id": "test-002",
            "prediction": 0,
            "failure_probability": 0.05,
            "actual_label": 0,
        },
    ]

    write_logs(
        monitoring_config["log_path"],
        records,
    )

    result = run_prediction_monitoring(
        **monitoring_config,
        reference_recall=0.85,
    )

    assert result["performance"]["recall"] == 0.0
    assert result["decision"]["recall_drop"] == 0.85
    assert result["decision"]["trigger"] is True


def test_prediction_monitoring_output(
    monitoring_config,
    sample_record,
    mock_html_report,
):
    write_logs(
        monitoring_config["log_path"],
        [sample_record],
    )

    result = run_prediction_monitoring(
        **monitoring_config
    )

    output_dir = monitoring_config["output_dir"]

    assert (
        output_dir / "prediction_drift_report.html"
    ).exists()

    report = (
        output_dir / "prediction_monitoring_results.json"
    )

    assert report.exists()

    saved = json.loads(
        report.read_text(encoding="utf-8")
    )

    assert saved == result
