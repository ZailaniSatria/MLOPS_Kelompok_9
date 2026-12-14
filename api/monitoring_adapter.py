"""Adapter prediction log K4 untuk kebutuhan monitoring K6."""

import json
from pathlib import Path

import pandas as pd

from src.features.preprocess import (
    API_TO_CSV_COLUMN_MAP,
    RAW_FEATURE_COLUMNS,
)

METADATA_COLUMNS = (
    "prediction_id",
    "timestamp",
    "prediction",
    "failure_probability",
    "model_version",
    "latency_ms",
    "actual_label",
)


def load_prediction_logs(
    path="logs/predictions.jsonl",
):
    """Membaca JSONL dan memetakan fitur ke format monitoring."""

    path = Path(path)
    columns = [
        *RAW_FEATURE_COLUMNS,
        *METADATA_COLUMNS,
    ]

    if not path.exists():
        return pd.DataFrame(columns=columns)

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)

                mapped = {
                    csv_name: record["features"][api_name]
                    for api_name, csv_name
                    in API_TO_CSV_COLUMN_MAP.items()
                }

                mapped.update({
                    key: record[key]
                    for key in METADATA_COLUMNS
                })

            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(
                    f"Prediction log tidak valid pada baris "
                    f"{line_number}."
                ) from exc

            records.append(mapped)

    return pd.DataFrame(records, columns=columns)


def prepare_drift_data(logs):
    """Mengambil enam fitur mentah untuk data drift."""

    return logs.loc[:, list(RAW_FEATURE_COLUMNS)].copy()


def prepare_performance_data(logs):
    """Mengambil prediksi yang sudah memiliki label aktual."""

    labeled = logs.loc[
        logs["actual_label"].notna()
    ].copy()

    if labeled.empty:
        return None, None, None

    return (
        labeled["actual_label"].to_numpy(),
        labeled["prediction"].to_numpy(),
        labeled["failure_probability"].to_numpy(),
    )
