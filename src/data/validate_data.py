"""Modul validasi skema, kualitas, dan batasan fisik dataset AI4I 2020."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_RAW_COLUMNS = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

ALLOWED_TYPES = {"L", "M", "H"}

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "Air temperature [K]": (250.0, 350.0),
    "Process temperature [K]": (250.0, 400.0),
    "Rotational speed [rpm]": (0.0, 10000.0),
    "Torque [Nm]": (0.0, 200.0),
    "Tool wear [min]": (0.0, 500.0),
}


def validate_raw_dataframe(df: pd.DataFrame) -> dict:
    """Memvalidasi struktur dan nilai dataset mentah AI4I 2020.

    Mengembalikan ringkasan hasil validasi atau mengangkat ValueError jika gagal.
    """
    if df.empty:
        raise ValueError("DataFrame kosong.")

    if list(df.columns) != EXPECTED_RAW_COLUMNS:
        raise ValueError(
            f"Skema kolom tidak sesuai. Diharapkan {EXPECTED_RAW_COLUMNS}, "
            f"ditemukan {list(df.columns)}"
        )

    missing_counts = df.isna().sum().to_dict()
    if any(count > 0 for count in missing_counts.values()):
        raise ValueError(f"Ditemukan nilai hilang (missing values): {missing_counts}")

    duplicate_rows = int(df.duplicated().sum())
    duplicate_udi = int(df["UDI"].duplicated().sum())
    if duplicate_rows > 0 or duplicate_udi > 0:
        raise ValueError(
            f"Ditemukan duplikasi data (baris={duplicate_rows}, UDI={duplicate_udi})."
        )

    invalid_types = set(df["Type"].unique()) - ALLOWED_TYPES
    if invalid_types:
        raise ValueError(f"Kategori kolom Type tidak sah: {invalid_types}")

    for col, (low, high) in NUMERIC_BOUNDS.items():
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Kolom {col} harus bertipe numerik.")
        values = df[col].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Kolom {col} mengandung nilai non-finite (NaN/Inf).")
        if (values < low).any() or (values > high).any():
            raise ValueError(
                f"Kolom {col} memiliki nilai di luar batas fisik [{low}, {high}]."
            )

    binary_cols = ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]
    for col in binary_cols:
        invalid_vals = set(df[col].unique()) - {0, 1}
        if invalid_vals:
            raise ValueError(f"Kolom biner {col} mengandung nilai tidak sah: {invalid_vals}")

    target_counts = df["Machine failure"].value_counts().to_dict()
    return {
        "status": "PASSED",
        "num_rows": len(df),
        "num_columns": int(df.shape[1]),
        "missing_values": 0,
        "duplicate_rows": duplicate_rows,
        "target_distribution": {str(k): int(v) for k, v in target_counts.items()},
        "failure_rate": round(float(df["Machine failure"].mean()), 6),
    }


def save_validation_report(
    report: dict, output_path: str | Path = "reports/data_validation_summary.json"
) -> Path:
    """Menyimpan laporan ringkasan validasi data dalam format JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return out


if __name__ == "__main__":
    from src.data.load_data import load_params, load_raw_dataframe

    params = load_params()
    df_raw = load_raw_dataframe(params["data"]["raw_path"])
    summary = validate_raw_dataframe(df_raw)
    report_path = save_validation_report(summary)
    print(f"Validasi data BERHASIL. Ringkasan disimpan di: {report_path}")
    print(json.dumps(summary, indent=2))
