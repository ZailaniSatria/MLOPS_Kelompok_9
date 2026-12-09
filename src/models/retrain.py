"""Modul persiapan data untuk proses retraining model."""

import pandas as pd

from src.monitoring.drift_report import FEATURES

TARGET = "Machine failure"


def prepare_adaptation(
    train: pd.DataFrame,
    adaptation: pd.DataFrame
) -> pd.DataFrame:
    """Menggabungkan data latih dan data adaptasi berlabel.

    Data adaptasi harus terpisah dari data evaluasi
    dan data pengujian akhir untuk mencegah data leakage.
    """
    columns = [*FEATURES, TARGET]

    return pd.concat(
        [train[columns], adaptation[columns]],
        ignore_index=True
    )