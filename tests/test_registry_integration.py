"""Pengujian integrasi K4 dengan MLflow Registry terisolasi."""

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression

from api.model_loader import MODEL_ALIAS, MODEL_NAME, load_champion


def test_real_registry_integration(tmp_path):
    """Memastikan champion dan threshold dimuat dari registry."""

    old_tracking_uri = mlflow.get_tracking_uri()
    old_registry_uri = mlflow.get_registry_uri()

    database_uri = f"sqlite:///{tmp_path / 'test_mlflow.db'}"
    artifact_path = tmp_path / "artifacts"

    try:
        mlflow.set_tracking_uri(database_uri)
        mlflow.set_registry_uri(database_uri)

        client = MlflowClient()

        experiment_id = client.create_experiment(
            name="k4_integration_test",
            artifact_location=artifact_path.as_uri(),
        )

        X = np.array([[0], [1], [2], [3]])
        y = np.array([0, 0, 1, 1])

        model = LogisticRegression()
        model.fit(X, y)

        with mlflow.start_run(experiment_id=experiment_id) as run:
            mlflow.log_param("decision_threshold", 0.65)

            model_info = mlflow.sklearn.log_model(
                model,
                name="test_model",
            )

            run_id = run.info.run_id

        registered_model = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=MODEL_NAME,
        )

        client.set_registered_model_alias(
            name=MODEL_NAME,
            alias=MODEL_ALIAS,
            version=registered_model.version,
        )

        champion = load_champion()

        assert champion is not None
        assert champion.version == str(registered_model.version)
        assert champion.run_id == run_id
        assert champion.decision_threshold == 0.65

        np.testing.assert_allclose(
            champion.model.predict_proba(X),
            model.predict_proba(X),
        )

    finally:
        mlflow.set_tracking_uri(old_tracking_uri)
        mlflow.set_registry_uri(old_registry_uri)