"""Definisi skema fitur mentah dan preprocessor sklearn (belum di-fit)."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_FEATURE_COLUMNS: list[str] = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

CATEGORICAL_FEATURES: list[str] = ["Type"]

NUMERIC_FEATURES: list[str] = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

TARGET_COLUMN: str = "Machine failure"

LEAKAGE_AND_ID_COLUMNS: list[str] = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

API_TO_CSV_COLUMN_MAP: dict[str, str] = {
    "type": "Type",
    "air_temperature_k": "Air temperature [K]",
    "process_temperature_k": "Process temperature [K]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
}


def build_preprocessor() -> ColumnTransformer:
    """Membangun ColumnTransformer belum di-fit untuk 6 fitur mentah AI4I 2020.

    Fit hanya boleh dilakukan di dalam pipeline pelatihan pada data train.
    """
    categorical_transformer = OneHotEncoder(
        categories=[["L", "M", "H"]],
        handle_unknown="ignore",
        sparse_output=False,
    )
    numeric_transformer = StandardScaler()

    return ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
            ("num", numeric_transformer, NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def get_feature_schema() -> dict:
    """Mengembalikan kontrak skema 6 fitur mentah dan pemetaan field API."""
    return {
        "raw_feature_columns": RAW_FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "target_column": TARGET_COLUMN,
        "excluded_columns": LEAKAGE_AND_ID_COLUMNS,
        "api_to_csv_map": API_TO_CSV_COLUMN_MAP,
    }
