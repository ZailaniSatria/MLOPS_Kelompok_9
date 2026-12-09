"""Unit testing untuk modul monitoring model."""

import pandas as pd
import pytest

from src.monitoring.drift_report import (
    FEATURES,
    calculate_psi,
    feature_psi,
)
from src.monitoring.performance import evaluate_performance
from src.monitoring.trigger import check_trigger


def test_identical_distribution():
    assert calculate_psi(
        [1, 2, 3], [1, 2, 3]
    ) == pytest.approx(0)


def test_data_drift():
    assert calculate_psi(
        range(100), range(100, 200)
    ) > 0.2


def test_constant_reference():
    assert calculate_psi([1, 1], [2, 2]) > 0.2


def test_category_missing():
    assert calculate_psi(
        ["L", None],
        ["H", "X"],
        categorical=True,
    ) > 0.2


def test_all_features():
    data = pd.DataFrame({
        name: ["L", "M"] if name == "Type" else [1, 2]
        for name in FEATURES
    })

    assert feature_psi(data, data) == dict.fromkeys(
        FEATURES, 0.0
    )


@pytest.mark.parametrize(
    "psi, recall, expected",
    [
        (0.20, 0.81, False),
        (0.21, 0.81, True),
        (0.20, 0.80, True),
    ],
)
def test_trigger_boundary(psi, recall, expected):
    result = check_trigger(
        {"Type": psi},
        0.86,
        recall,
        psi_threshold=0.20,
        recall_drop_threshold=0.05,
        reference_id="fixture",
    )

    assert result["trigger"] is expected


def test_no_labels():
    result = evaluate_performance(
        None, None, None,
        min_failures=2,
    )

    assert result["recall"] is None
    assert result["reason"] == "label_unavailable"


def test_insufficient_failures():
    result = evaluate_performance(
        [0, 1], None, None,
        min_failures=2,
    )

    assert result["f1"] is None


def test_metrics():
    result = evaluate_performance(
        [0, 1, 1, 0],
        [0, 1, 1, 0],
        [0.1, 0.9, 0.8, 0.2],
        min_failures=2,
    )

    assert result["recall"] == 1.0
    assert result["f1"] == 1.0
    assert result["pr_auc"] == 1.0


def test_missing_recall_drift_trigger():
    result = check_trigger(
        {"Type": 0.30},
        None,
        None,
        psi_threshold=0.20,
        recall_drop_threshold=0.05,
        reference_id="fixture",
    )

    assert result["trigger"]
    assert not result["performance_available"]