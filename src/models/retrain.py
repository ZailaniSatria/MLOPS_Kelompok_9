"""Modul persiapan dan pemisahan data untuk retraining model."""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.monitoring.drift_report import FEATURES

TARGET = "Machine failure"


def split_adaptation_evaluation(
    new_batch: pd.DataFrame,
    *,
    evaluation_ratio: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Memisahkan batch berlabel menjadi data adaptasi dan evaluasi."""

    if new_batch.empty:
        raise ValueError("Data new batch tidak boleh kosong.")

    if not 0 < evaluation_ratio < 1:
        raise ValueError("Proporsi evaluasi tidak valid.")

    columns = [*FEATURES, TARGET]

    missing = set(columns) - set(new_batch.columns)

    if missing:
        raise ValueError(f"Kolom tidak lengkap: {sorted(missing)}")

    data = new_batch[columns].reset_index(drop=True)

    if not data[TARGET].isin([0, 1]).all():
        raise ValueError("Label target tidak valid.")

    class_counts = data[TARGET].value_counts()

    if len(class_counts) != 2 or class_counts.min() < 2:
        raise ValueError(
            "Jumlah sampel setiap kelas belum memadai."
        )

    adaptation, evaluation = train_test_split(
        data,
        test_size=evaluation_ratio,
        random_state=random_state,
        stratify=data[TARGET],
    )

    if not adaptation.index.intersection(evaluation.index).empty:
        raise ValueError("Terdeteksi overlap data.")

    if (
        adaptation[TARGET].nunique() != 2
        or evaluation[TARGET].nunique() != 2
    ):
        raise ValueError(
            "Kedua subset harus memiliki kelas 0 dan 1."
        )

    return adaptation, evaluation


def split_adaptation_validation(
    adaptation: pd.DataFrame,
    *,
    validation_ratio: float = 0.20,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Memisahkan data training adaptasi dan validasi threshold."""

    if adaptation.empty:
        raise ValueError("Data adaptasi tidak boleh kosong.")

    if not 0 < validation_ratio < 1:
        raise ValueError("Proporsi validasi tidak valid.")

    if not adaptation.index.is_unique:
        raise ValueError("Indeks data adaptasi harus unik.")

    columns = [*FEATURES, TARGET]

    missing = set(columns) - set(adaptation.columns)

    if missing:
        raise ValueError(f"Kolom tidak lengkap: {sorted(missing)}")

    data = adaptation[columns].copy()

    if not data[TARGET].isin([0, 1]).all():
        raise ValueError("Label target tidak valid.")

    class_counts = data[TARGET].value_counts()

    if len(class_counts) != 2 or class_counts.min() < 2:
        raise ValueError(
            "Jumlah sampel setiap kelas belum memadai."
        )

    adaptation_train, validation = train_test_split(
        data,
        test_size=validation_ratio,
        random_state=random_state,
        stratify=data[TARGET],
    )

    if not adaptation_train.index.intersection(
        validation.index
    ).empty:
        raise ValueError("Terdeteksi overlap data.")

    if (
        adaptation_train[TARGET].nunique() != 2
        or validation[TARGET].nunique() != 2
    ):
        raise ValueError(
            "Kedua subset harus memiliki kelas 0 dan 1."
        )

    return adaptation_train, validation


def prepare_adaptation(
    train: pd.DataFrame,
    adaptation: pd.DataFrame,
) -> pd.DataFrame:
    """Menggabungkan data latih dan data adaptasi berlabel.

    Data adaptasi harus terpisah dari data evaluasi,
    validasi threshold, dan data pengujian akhir.
    """

    columns = [*FEATURES, TARGET]

    return pd.concat(
        [train[columns], adaptation[columns]],
        ignore_index=True,
    )