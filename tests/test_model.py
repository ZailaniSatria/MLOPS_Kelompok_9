import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.preprocess import (
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_preprocessor,
)
from src.models.evaluate import calculate_metrics
from src.models.tune import find_best_threshold


@pytest.fixture
def sample_data():
    """Membuat data contoh dengan skema fitur AI4I 2020."""
    X = pd.DataFrame({
        "Type": ["L", "M", "H"] * 4,
        "Air temperature [K]": [
            298.1, 298.2, 298.3, 298.4,
            298.5, 298.6, 298.7, 298.8,
            298.9, 299.0, 299.1, 299.2,
        ],
        "Process temperature [K]": [
            308.1, 308.2, 308.3, 308.4,
            308.5, 308.6, 308.7, 308.8,
            308.9, 309.0, 309.1, 309.2,
        ],
        "Rotational speed [rpm]": [
            1500, 1600, 1700, 1800,
            1500, 1600, 1700, 1800,
            1500, 1600, 1700, 1800,
        ],
        "Torque [Nm]": [
            40, 45, 50, 55, 40, 45,
            50, 55, 40, 45, 50, 55,
        ],
        "Tool wear [min]": [
            10, 20, 30, 40, 50, 60,
            70, 80, 90, 100, 110, 120,
        ],
    })

    y = pd.Series(
        [0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1],
        name=TARGET_COLUMN,
    )

    return X, y


def test_feature_schema(sample_data):
    """Memastikan fitur input sesuai skema yang ditentukan."""
    X, _ = sample_data

    assert list(X.columns) == RAW_FEATURE_COLUMNS
    assert X.shape[1] == 6


def test_preprocessor_output_shape(sample_data):
    """Memastikan preprocessing menghasilkan 8 fitur."""
    X, _ = sample_data

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X)

    assert transformed.shape == (len(X), 8)
    assert np.isfinite(transformed).all()


def test_model_pipeline_fit_and_predict(sample_data):
    """Memastikan pipeline dapat dilatih dan menghasilkan prediksi."""
    X, y = sample_data

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000)),
    ])

    pipeline.fit(X, y)
    predictions = pipeline.predict(X)

    assert len(predictions) == len(y)
    assert set(predictions).issubset({0, 1})


def test_model_prediction_probability(sample_data):
    """Memastikan probabilitas prediksi berada pada rentang 0 sampai 1."""
    X, y = sample_data

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000)),
    ])

    pipeline.fit(X, y)
    probabilities = pipeline.predict_proba(X)

    assert probabilities.shape == (len(X), 2)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_missing_feature_raises_error(sample_data):
    """Memastikan pipeline menolak input dengan fitur yang tidak lengkap."""
    X, y = sample_data

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000)),
    ])

    pipeline.fit(X, y)

    X_missing = X.drop(columns=["Torque [Nm]"])

    with pytest.raises((ValueError, KeyError)):
        pipeline.predict(X_missing)


def test_find_best_threshold_meets_min_recall():
    """Memastikan pencarian threshold memenuhi syarat recall minimum."""
    y_true = pd.Series([0, 0, 0, 1, 1, 1])
    probabilities = np.array([0.10, 0.20, 0.35, 0.40, 0.70, 0.90])

    threshold, best_f1, best_recall = find_best_threshold(
        probabilities,
        y_true,
        min_recall=0.80,
    )

    assert 0.15 <= threshold <= 0.85
    assert best_recall >= 0.80
    assert best_f1 > 0.0


def test_calculate_metrics_custom_threshold(sample_data):
    """Memastikan evaluasi metrik mendukung threshold kustom."""
    X, y = sample_data

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    pipeline.fit(X, y)

    metrics = calculate_metrics(pipeline, X, y, threshold=0.45)

    assert set(metrics.keys()) == {"recall", "f1", "pr_auc"}
    assert all(0.0 <= val <= 1.0 for val in metrics.values())
