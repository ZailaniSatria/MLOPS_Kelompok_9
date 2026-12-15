"""Pengujian integrasi training challenger tanpa mock model."""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.features.preprocess import (
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_preprocessor,
)
from src.models.evaluate import build_estimator
from src.models.run_retraining import run_retraining


@pytest.fixture
def params():
    return {
        "project": {
            "random_state": 42,
        },
        "promotion": {
            "min_recall": 0.80,
            "min_f1": 0.70,
            "min_pr_auc": 0.60,
        },
    }


@pytest.fixture
def synthetic_dataset():
    """Membuat dataset sintetis dengan dua kelas."""

    rng = np.random.default_rng(42)

    n_samples = 300

    torque = rng.uniform(
        20,
        70,
        n_samples,
    )

    tool_wear = rng.integers(
        0,
        250,
        n_samples,
    )

    failure = (
        (torque > 45)
        & (tool_wear > 100)
    ).astype(int)

    return pd.DataFrame({
        "Type": rng.choice(
            ["L", "M", "H"],
            n_samples,
        ),
        "Air temperature [K]": rng.normal(
            298,
            2,
            n_samples,
        ),
        "Process temperature [K]": rng.normal(
            308,
            2,
            n_samples,
        ),
        "Rotational speed [rpm]": rng.integers(
            1200,
            2000,
            n_samples,
        ),
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Machine failure": failure,
    })


@pytest.fixture
def trained_champion(synthetic_dataset):
    """Melatih champion khusus lingkungan pengujian."""

    train = synthetic_dataset.iloc[:180].copy()

    X_train = train[RAW_FEATURE_COLUMNS]
    y_train = train[TARGET_COLUMN]

    estimator = build_estimator(
        "random_forest",
        {
            "n_estimators": 10,
            "max_depth": 3,
        },
        42,
        y_train,
    )

    champion = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", estimator),
    ])

    champion.fit(X_train, y_train)

    return champion


def test_real_challenger_training(
    params,
    synthetic_dataset,
    trained_champion,
):
    train = synthetic_dataset.iloc[:180].copy()
    new_batch = synthetic_dataset.iloc[180:].copy()

    result = run_retraining(
        monitoring_results={
            "decision": {
                "trigger": True,
            },
        },
        train=train,
        new_batch=new_batch,
        params=params,
        champion=trained_champion,
        algorithm="random_forest",
        best_params={
            "n_estimators": 30,
            "max_depth": 5,
        },
        evaluation_ratio=0.3,
        tests_passed=False,
    )

    assert result["status"] == "RETAIN"
    assert result["trigger"] is True
    assert result["promote"] is False
    assert result["registry_updated"] is False

    assert result["original_train_rows"] == 180
    assert result["adaptation_rows"] == 84
    assert result["evaluation_rows"] == 36
    assert result["retraining_rows"] == 264

    for metric in ("recall", "f1", "pr_auc"):
        assert 0 <= result["champion_metrics"][metric] <= 1
        assert 0 <= result["challenger_metrics"][metric] <= 1


def test_champion_unchanged_after_retraining(
    params,
    synthetic_dataset,
    trained_champion,
):
    train = synthetic_dataset.iloc[:180].copy()
    new_batch = synthetic_dataset.iloc[180:].copy()

    X_batch = new_batch[RAW_FEATURE_COLUMNS]

    predictions_before = trained_champion.predict(
        X_batch
    )

    probabilities_before = (
        trained_champion.predict_proba(X_batch)
    )

    result = run_retraining(
        monitoring_results={
            "decision": {
                "trigger": True,
            },
        },
        train=train,
        new_batch=new_batch,
        params=params,
        champion=trained_champion,
        algorithm="random_forest",
        best_params={
            "n_estimators": 30,
            "max_depth": 5,
        },
        tests_passed=False,
    )

    predictions_after = trained_champion.predict(
        X_batch
    )

    probabilities_after = (
        trained_champion.predict_proba(X_batch)
    )

    np.testing.assert_array_equal(
        predictions_before,
        predictions_after,
    )

    np.testing.assert_allclose(
        probabilities_before,
        probabilities_after,
    )

    assert result["registry_updated"] is False
