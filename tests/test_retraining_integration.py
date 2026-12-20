"""Pengujian integrasi training challenger dan MLflow K7."""

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.features.preprocess import (
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_preprocessor,
)
from src.models.evaluate import build_estimator
from src.models.registry_adapter import load_champion_model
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
        "mlflow": {
            "experiment_name": "K7-Isolated-Test",
            "registered_model": "k7_test_machine_failure",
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


@pytest.fixture
def isolated_registry(tmp_path, monkeypatch, params):
    """Membuat database MLflow terisolasi."""

    previous_tracking_uri = mlflow.get_tracking_uri()
    previous_registry_uri = mlflow.get_registry_uri()

    database = tmp_path / "test_mlflow.db"
    uri = f"sqlite:///{database.as_posix()}"

    monkeypatch.chdir(tmp_path)

    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_registry_uri(uri)

        client = MlflowClient()

        experiment_name = params["mlflow"]["experiment_name"]

        artifact_path = tmp_path / "artifacts"

        artifact_path.mkdir(exist_ok=True)

        client.create_experiment(
            name=experiment_name,
            artifact_location=artifact_path.as_uri(),
        )

        mlflow.set_experiment(experiment_name)

        yield client

    finally:
        mlflow.end_run()
        mlflow.set_tracking_uri(previous_tracking_uri)
        mlflow.set_registry_uri(previous_registry_uri)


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
    assert result["adaptation_train_rows"] == 67
    assert result["validation_rows"] == 17
    assert result["retraining_rows"] == 247

    assert result["champion_threshold"] == 0.50
    assert 0.15 <= result["challenger_threshold"] <= 0.85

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


@pytest.fixture
def registry_champion(
    isolated_registry,
    params,
    synthetic_dataset,
):
    """Mendaftarkan champion sintetis khusus pengujian."""

    train = synthetic_dataset.iloc[:180].copy()

    champion = Pipeline([
        ("preprocessor", build_preprocessor()),
        (
            "classifier",
            DummyClassifier(
                strategy="constant",
                constant=0,
            ),
        ),
    ])

    champion.fit(
        train[RAW_FEATURE_COLUMNS],
        train[TARGET_COLUMN],
    )

    model_name = params["mlflow"]["registered_model"]

    with mlflow.start_run(
        run_name="isolated_champion"
    ):
        mlflow.log_param("decision_threshold", 0.65)

        model_info = mlflow.sklearn.log_model(
            sk_model=champion,
            name="champion_model",
            serialization_format="cloudpickle",
        )

    registered = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=model_name,
    )

    isolated_registry.set_registered_model_alias(
        name=model_name,
        alias="champion",
        version=registered.version,
    )

    isolated_registry.set_model_version_tag(
        name=model_name,
        version=registered.version,
        key="algorithm",
        value="dummy",
    )

    loaded = load_champion_model(
        model_name,
        client=isolated_registry,
    )

    assert loaded is not None
    assert loaded.decision_threshold == 0.65

    return loaded


@pytest.mark.parametrize(
    "tests_passed,allow_promotion,expected_status",
    [
        (False, True, "RETAIN"),
        (True, False, "PROMOTION_DISABLED"),
        (True, True, "PROMOTED"),
    ],
)
def test_mlflow_registry_integration(
    isolated_registry,
    registry_champion,
    params,
    synthetic_dataset,
    tests_passed,
    allow_promotion,
    expected_status,
):
    train = synthetic_dataset.iloc[:180].copy()
    new_batch = synthetic_dataset.iloc[180:].copy()

    model_name = params["mlflow"]["registered_model"]

    old_version = registry_champion.version

    result = run_retraining(
        monitoring_results={
            "decision": {
                "trigger": True,
            },
        },
        train=train,
        new_batch=new_batch,
        params=params,
        champion=registry_champion.model,
        champion_metadata=registry_champion,
        algorithm="random_forest",
        best_params={
            "n_estimators": 100,
            "max_depth": 10,
        },
        tests_passed=tests_passed,
        persist_challenger=True,
        allow_promotion=allow_promotion,
    )

    assert result["status"] == expected_status

    assert result["challenger_run_id"] is not None
    assert result["champion_threshold"] == 0.65
    assert 0.15 <= result["challenger_threshold"] <= 0.85

    challenger_run = isolated_registry.get_run(
        result["challenger_run_id"]
    )

    assert (
        challenger_run.data.tags["stage"]
        == "automated_retraining"
    )

    assert float(
        challenger_run.data.params["decision_threshold"]
    ) == result["challenger_threshold"]

    for metric in ("recall", "f1", "pr_auc"):
        assert (
            challenger_run.data.metrics[f"challenger_{metric}"]
            == result["challenger_metrics"][metric]
        )

    current = isolated_registry.get_model_version_by_alias(
        name=model_name,
        alias="champion",
    )

    if expected_status == "PROMOTED":
        assert result["registry_updated"] is True
        assert result["alias_updated"] is True
        assert str(current.version) != old_version

        loaded_champion = load_champion_model(
            model_name,
            client=isolated_registry,
        )

        assert loaded_champion is not None

        assert loaded_champion.decision_threshold == (
            result["challenger_threshold"]
        )

        assert (
            loaded_champion.version
            == result["challenger_version"]
        )

        predictions = loaded_champion.model.predict(
            new_batch[RAW_FEATURE_COLUMNS]
        )

        assert len(predictions) == len(new_batch)

    else:
        assert result["registry_updated"] is False
        assert result["alias_updated"] is False
        assert str(current.version) == old_version
