"""Pengujian orkestrasi monitoring K6."""

import json

import pandas as pd
import pytest

from src.monitoring.run_monitoring import run_monitoring


@pytest.fixture
def reference_data():
    return pd.DataFrame({
        "Type": ["L", "M", "H"] * 20,
        "Air temperature [K]": [298.0] * 60,
        "Process temperature [K]": [308.0] * 60,
        "Rotational speed [rpm]": [1500] * 60,
        "Torque [Nm]": [40.0] * 60,
        "Tool wear [min]": [100] * 60,
    })


@pytest.fixture
def mock_html_report(monkeypatch):
    def fake_report(reference, current, output_path):
        output_path.write_text(
            "<html>Test report</html>",
            encoding="utf-8",
        )
        return output_path

    monkeypatch.setattr(
        "src.monitoring.run_monitoring.generate_drift_report",
        fake_report,
    )


def test_monitoring_without_drift(
    tmp_path,
    reference_data,
    mock_html_report,
):
    reference_path = tmp_path / "train.csv"
    current_path = tmp_path / "new_batch.csv"
    output_dir = tmp_path / "reports"

    reference_data.to_csv(reference_path, index=False)
    reference_data.to_csv(current_path, index=False)

    result = run_monitoring(
        reference_path,
        current_path,
        output_dir,
        psi_threshold=0.2,
        recall_drop_threshold=0.05,
    )

    assert result["decision"]["trigger"] is False
    assert result["status"] == "PARTIAL_MONITORING"
    assert result["reference_rows"] == 60
    assert result["current_rows"] == 60


def test_monitoring_with_drift(
    tmp_path,
    reference_data,
    mock_html_report,
):
    reference_path = tmp_path / "train.csv"
    current_path = tmp_path / "new_batch.csv"

    current = reference_data.copy()
    current["Tool wear [min]"] = 250

    reference_data.to_csv(reference_path, index=False)
    current.to_csv(current_path, index=False)

    result = run_monitoring(
        reference_path,
        current_path,
        tmp_path / "reports",
        psi_threshold=0.2,
        recall_drop_threshold=0.05,
    )

    assert result["decision"]["trigger"] is True
    assert result["psi"]["Tool wear [min]"] > 0.2


def test_monitoring_output_files(
    tmp_path,
    reference_data,
    mock_html_report,
):
    reference_path = tmp_path / "train.csv"
    current_path = tmp_path / "new_batch.csv"
    output_dir = tmp_path / "reports"

    reference_data.to_csv(reference_path, index=False)
    reference_data.to_csv(current_path, index=False)

    result = run_monitoring(
        reference_path,
        current_path,
        output_dir,
        psi_threshold=0.2,
        recall_drop_threshold=0.05,
    )

    assert (output_dir / "drift_report.html").exists()

    report_path = output_dir / "monitoring_results.json"

    assert report_path.exists()

    saved = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    assert saved == result


def test_monitoring_without_performance(
    tmp_path,
    reference_data,
    mock_html_report,
):
    reference_path = tmp_path / "train.csv"
    current_path = tmp_path / "new_batch.csv"

    reference_data.to_csv(reference_path, index=False)
    reference_data.to_csv(current_path, index=False)

    result = run_monitoring(
        reference_path,
        current_path,
        tmp_path / "reports",
        psi_threshold=0.2,
        recall_drop_threshold=0.05,
    )

    assert result["decision"]["recall_drop"] is None
    assert result["decision"]["performance_available"] is False


def test_monitoring_missing_dataset(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_monitoring(
            tmp_path / "missing_train.csv",
            tmp_path / "missing_batch.csv",
            tmp_path / "reports",
            psi_threshold=0.2,
            recall_drop_threshold=0.05,
        )
