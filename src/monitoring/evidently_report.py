"""Modul pembuatan laporan data drift menggunakan Evidently."""

from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.features.preprocess import RAW_FEATURE_COLUMNS


def generate_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Menghasilkan laporan perubahan distribusi fitur dalam format HTML."""

    if reference.empty or current.empty:
        raise ValueError("Data referensi dan aktual tidak boleh kosong.")

    reference_data = reference[RAW_FEATURE_COLUMNS].copy()
    current_data = current[RAW_FEATURE_COLUMNS].copy()

    report = Report([
        DataDriftPreset()
    ])

    result = report.run(
        current_data=current_data,
        reference_data=reference_data,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    result.save_html(str(output_path))

    return output_path