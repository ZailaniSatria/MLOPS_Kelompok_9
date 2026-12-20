"""Pengujian pembagian data untuk validasi threshold K7."""

import pandas as pd
import pytest

from src.models.retrain import (
    split_adaptation_evaluation,
    split_adaptation_validation,
)


@pytest.fixture
def dataset():
    return pd.DataFrame({
        "Type": ["L", "M", "H"] * 40,
        "Air temperature [K]": [298.0] * 120,
        "Process temperature [K]": [308.0] * 120,
        "Rotational speed [rpm]": [1500] * 120,
        "Torque [Nm]": [40.0] * 120,
        "Tool wear [min]": [100] * 120,
        "Machine failure": [0, 1] * 60,
    })


def test_validation_split(dataset):
    train, validation = split_adaptation_validation(
        dataset,
        validation_ratio=0.20,
        random_state=42,
    )

    assert len(train) == 96
    assert len(validation) == 24
    assert train["Machine failure"].nunique() == 2
    assert validation["Machine failure"].nunique() == 2


def test_no_data_leakage(dataset):
    adaptation, evaluation = split_adaptation_evaluation(
        dataset,
        evaluation_ratio=0.30,
        random_state=42,
    )

    train, validation = split_adaptation_validation(
        adaptation,
        validation_ratio=0.20,
        random_state=42,
    )

    assert set(train.index).isdisjoint(validation.index)
    assert set(train.index).isdisjoint(evaluation.index)
    assert set(validation.index).isdisjoint(evaluation.index)

    assert len(train) + len(validation) + len(evaluation) == 120


def test_reproducible_split(dataset):
    first_train, first_validation = split_adaptation_validation(
        dataset,
        random_state=42,
    )

    second_train, second_validation = split_adaptation_validation(
        dataset,
        random_state=42,
    )

    pd.testing.assert_frame_equal(first_train, second_train)
    pd.testing.assert_frame_equal(first_validation, second_validation)


@pytest.mark.parametrize("ratio", [0, 1, -0.2, 1.2])
def test_invalid_validation_ratio(dataset, ratio):
    with pytest.raises(ValueError, match="Proporsi validasi"):
        split_adaptation_validation(
            dataset,
            validation_ratio=ratio,
            random_state=42,
        )


def test_single_class_rejected(dataset):
    dataset["Machine failure"] = 0

    with pytest.raises(ValueError, match="Jumlah sampel"):
        split_adaptation_validation(
            dataset,
            random_state=42,
        )


def test_empty_data_rejected(dataset):
    with pytest.raises(ValueError, match="tidak boleh kosong"):
        split_adaptation_validation(
            dataset.iloc[:0],
            random_state=42,
        )