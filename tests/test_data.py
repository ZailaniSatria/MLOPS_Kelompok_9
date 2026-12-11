"""Unit test untuk validasi skema, integritas split, dan pencegahan leakage (K1)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.split_data import split_dataset
from src.data.validate_data import EXPECTED_RAW_COLUMNS, validate_raw_dataframe
from src.features.preprocess import (
    LEAKAGE_AND_ID_COLUMNS,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
)


def _make_sample_raw_df(n_rows: int = 100) -> pd.DataFrame:
    """Membuat dataset sintetis kecil sesuai skema 14 kolom AI4I 2020."""
    types = ["L", "M", "H"]
    rows = []
    for i in range(1, n_rows + 1):
        failure = 1 if i % 10 == 0 else 0
        rows.append(
            {
                "UDI": i,
                "Product ID": f"{types[i % 3]}{47000 + i}",
                "Type": types[i % 3],
                "Air temperature [K]": 298.0 + (i % 5) * 0.4,
                "Process temperature [K]": 308.5 + (i % 5) * 0.3,
                "Rotational speed [rpm]": 1400 + (i % 15) * 20,
                "Torque [Nm]": 35.0 + (i % 10) * 1.5,
                "Tool wear [min]": (i * 2) % 240,
                "Machine failure": failure,
                "TWF": failure,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            }
        )
    return pd.DataFrame(rows, columns=EXPECTED_RAW_COLUMNS)


def test_validate_raw_dataframe_valid():
    df = _make_sample_raw_df(50)
    summary = validate_raw_dataframe(df)
    assert summary["status"] == "PASSED"
    assert summary["num_rows"] == 50
    assert summary["num_columns"] == 14
    assert summary["missing_values"] == 0


def test_validate_raw_dataframe_rejects_missing_and_invalid_type():
    df = _make_sample_raw_df(30)
    df.loc[0, "Torque [Nm]"] = None
    with pytest.raises(ValueError, match="missing values"):
        validate_raw_dataframe(df)

    df_bad_type = _make_sample_raw_df(30)
    df_bad_type.loc[0, "Type"] = "X"
    with pytest.raises(ValueError, match="Kategori kolom Type"):
        validate_raw_dataframe(df_bad_type)


def test_split_dataset_non_overlap_and_no_leakage():
    df = _make_sample_raw_df(100)
    splits, manifest = split_dataset(df, random_state=42)

    assert manifest["overlap_udi_count"] == 0
    assert sum(len(part) for part in splits.values()) == 100

    expected_cols = RAW_FEATURE_COLUMNS + [TARGET_COLUMN]
    for name, part in splits.items():
        assert list(part.columns) == expected_cols, f"Kolom {name} tidak sesuai kontrak"
        for forbidden in LEAKAGE_AND_ID_COLUMNS:
            assert forbidden not in part.columns


def test_generated_processed_splits_if_present():
    processed_dir = Path("data/processed")
    manifest_path = Path("reports/split_manifest.json")
    if not manifest_path.exists() or not (processed_dir / 'train.csv').exists():
        pytest.skip('Artefak data DVC belum di-generate/di-pull di environment ini.')

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["overlap_udi_count"] == 0

    expected_cols = RAW_FEATURE_COLUMNS + [TARGET_COLUMN]
    for split_name in ["train", "validation", "test", "new_batch"]:
        csv_path = processed_dir / f"{split_name}.csv"
        assert csv_path.exists(), f"File {csv_path} tidak ditemukan"
        df_split = pd.read_csv(csv_path)
        assert list(df_split.columns) == expected_cols
        assert df_split.isna().sum().sum() == 0
