"""Pengujian pemisahan dan persiapan data retraining."""

import pandas as pd
import pytest

from src.models.retrain import (
    prepare_adaptation,
    split_adaptation_evaluation,
)


@pytest.fixture
def new_batch():
    """Membuat data simulasi untuk pengujian retraining."""
    return pd.DataFrame({
        "Type": ["L", "M", "H", "L"] * 25,
        "Air temperature [K]": [298, 299, 300, 301] * 25,
        "Process temperature [K]": [308, 309, 310, 311] * 25,
        "Rotational speed [rpm]": [1400, 1500, 1600, 1700] * 25,
        "Torque [Nm]": [35, 40, 45, 50] * 25,
        "Tool wear [min]": list(range(100)),
        "Machine failure": [0, 0, 0, 1] * 25,
    })


def test_split_size(new_batch):
    adaptation, evaluation = split_adaptation_evaluation(
        new_batch,
        evaluation_ratio=0.30,
        random_state=42,
    )

    assert len(adaptation) == 70
    assert len(evaluation) == 30


def test_no_overlap(new_batch):
    adaptation, evaluation = split_adaptation_evaluation(
        new_batch,
        evaluation_ratio=0.30,
        random_state=42,
    )

    assert adaptation.index.intersection(evaluation.index).empty

    assert set(adaptation.index) | set(evaluation.index) == set(
        new_batch.index
    )


def test_stratified_split(new_batch):
    adaptation, evaluation = split_adaptation_evaluation(
        new_batch,
        evaluation_ratio=0.30,
        random_state=42,
    )

    assert set(adaptation["Machine failure"]) == {0, 1}
    assert set(evaluation["Machine failure"]) == {0, 1}

    original_rate = new_batch["Machine failure"].mean()

    assert abs(
        adaptation["Machine failure"].mean() - original_rate
    ) < 0.05

    assert abs(
        evaluation["Machine failure"].mean() - original_rate
    ) < 0.05


def test_reproducible_split(new_batch):
    first_adaptation, first_evaluation = (
        split_adaptation_evaluation(
            new_batch,
            evaluation_ratio=0.30,
            random_state=42,
        )
    )

    second_adaptation, second_evaluation = (
        split_adaptation_evaluation(
            new_batch,
            evaluation_ratio=0.30,
            random_state=42,
        )
    )

    pd.testing.assert_frame_equal(
        first_adaptation, second_adaptation
    )
    pd.testing.assert_frame_equal(
        first_evaluation, second_evaluation
    )


def test_prepare_adaptation(new_batch):
    train = new_batch.iloc[:50].copy()

    adaptation = new_batch.iloc[50:80].copy()
    evaluation = new_batch.iloc[80:].copy()

    result = prepare_adaptation(train, adaptation)

    assert len(result) == 80
    assert list(result.columns) == list(train.columns)
    assert result["Machine failure"].sum() == (
        train["Machine failure"].sum()
        + adaptation["Machine failure"].sum()
    )

    assert not set(result["Tool wear [min]"]).intersection(
        evaluation["Tool wear [min]"]
    )


def test_empty_batch(new_batch):
    with pytest.raises(ValueError):
        split_adaptation_evaluation(
            new_batch.iloc[:0],
            evaluation_ratio=0.30,
            random_state=42,
        )


def test_insufficient_classes(new_batch):
    new_batch["Machine failure"] = 0

    with pytest.raises(ValueError):
        split_adaptation_evaluation(
            new_batch,
            evaluation_ratio=0.30,
            random_state=42,
        )


@pytest.mark.parametrize("ratio", [0, 1, -0.1])
def test_invalid_ratio(new_batch, ratio):
    with pytest.raises(ValueError):
        split_adaptation_evaluation(
            new_batch,
            evaluation_ratio=ratio,
            random_state=42,
        )


def test_missing_column(new_batch):
    new_batch = new_batch.drop(columns=["Torque [Nm]"])

    with pytest.raises(ValueError):
        split_adaptation_evaluation(
            new_batch,
            evaluation_ratio=0.30,
            random_state=42,
        )


def test_invalid_target(new_batch):
    new_batch.loc[0, "Machine failure"] = 2

    with pytest.raises(ValueError):
        split_adaptation_evaluation(
            new_batch,
            evaluation_ratio=0.30,
            random_state=42,
        )