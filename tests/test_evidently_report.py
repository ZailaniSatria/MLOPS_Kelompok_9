"""Pengujian pembuatan laporan data drift."""

import pandas as pd

from src.monitoring.evidently_report import generate_drift_report


def test_generate_drift_report(tmp_path):
    reference = pd.DataFrame({
        "Type": ["L", "M", "H"] * 40,
        "Air temperature [K]": [298, 299, 300] * 40,
        "Process temperature [K]": [308, 309, 310] * 40,
        "Rotational speed [rpm]": [1400, 1500, 1600] * 40,
        "Torque [Nm]": [35, 40, 45] * 40,
        "Tool wear [min]": [10, 20, 30] * 40,
    })

    current = reference.copy()

    current["Air temperature [K]"] += 5
    current["Torque [Nm]"] += 10

    output_path = tmp_path / "drift_report.html"

    result = generate_drift_report(
        reference,
        current,
        output_path,
    )

    assert result.exists()
    assert result.suffix == ".html"
    assert result.stat().st_size > 0