"""Pengujian keputusan promosi model hasil retraining."""

import pytest

from src.models.promotion import evaluate_promotion

THRESHOLDS = {
    "min_recall": 0.80,
    "min_f1": 0.70,
    "min_pr_auc": 0.60,
}

CHAMPION = {
    "recall": 0.81,
    "f1": 0.71,
    "pr_auc": 0.65,
}

CHALLENGER = {
    "recall": 0.85,
    "f1": 0.75,
    "pr_auc": 0.70,
}


def test_successful_promotion():
    result = evaluate_promotion(
        CHAMPION,
        CHALLENGER,
        THRESHOLDS,
        tests_passed=True,
    )

    assert result["promote"] is True
    assert result["status"] == "PROMOTE"


@pytest.mark.parametrize(
    "metric, value",
    [
        ("recall", 0.79),
        ("f1", 0.69),
        ("pr_auc", 0.59),
    ],
)
def test_below_threshold(metric, value):
    challenger = {**CHALLENGER, metric: value}

    result = evaluate_promotion(
        CHAMPION,
        challenger,
        THRESHOLDS,
        tests_passed=True,
    )

    assert result["promote"] is False
    assert result["status"] == "RETAIN"


def test_recall_not_improved():
    challenger = {**CHALLENGER, "recall": 0.81}

    result = evaluate_promotion(
        CHAMPION,
        challenger,
        THRESHOLDS,
        tests_passed=True,
    )

    assert result["promote"] is False
    assert result["status"] == "RETAIN"


def test_pipeline_failed():
    result = evaluate_promotion(
        CHAMPION,
        CHALLENGER,
        THRESHOLDS,
        tests_passed=False,
    )

    assert result["promote"] is False
    assert result["status"] == "RETAIN"


def test_no_champion():
    result = evaluate_promotion(
        None,
        CHALLENGER,
        THRESHOLDS,
        tests_passed=True,
    )

    assert result["promote"] is False
    assert result["status"] == "NO_CHAMPION"


def test_invalid_metrics():
    challenger = {**CHALLENGER, "recall": 1.5}

    with pytest.raises(ValueError):
        evaluate_promotion(
            CHAMPION,
            challenger,
            THRESHOLDS,
            tests_passed=True,
        )