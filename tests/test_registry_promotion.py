"""Pengujian registrasi dan promosi challenger K7."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from src.models.registry_promotion import register_challenger


@pytest.fixture
def promotion_config():
    champion = SimpleNamespace(
        model=Mock(),
        model_name="machine_failure_prediction",
        version="3",
        run_id="champion-run-001",
        algorithm="random_forest",
    )

    return {
        "challenger": Mock(),
        "champion": champion,
        "champion_metrics": {
            "recall": 0.80,
            "f1": 0.70,
            "pr_auc": 0.65,
        },
        "challenger_metrics": {
            "recall": 0.90,
            "f1": 0.80,
            "pr_auc": 0.75,
        },
        "params": {
            "mlflow": {
                "experiment_name": "AI4I-Test",
                "registered_model": (
                    "machine_failure_prediction"
                ),
            },
            "promotion": {
                "min_recall": 0.80,
                "min_f1": 0.70,
                "min_pr_auc": 0.60,
            },
        },
        "algorithm": "random_forest",
        "best_params": {
            "n_estimators": 30,
        },
        "decision_threshold": 0.35,
        "tests_passed": True,
        "allow_promotion": True,
    }


@pytest.fixture
def mock_mlflow(monkeypatch):
    module = Mock()

    model_info = SimpleNamespace(
        model_uri="models:/test-logged-model"
    )

    module.sklearn.log_model.return_value = model_info

    module.register_model.return_value = SimpleNamespace(
        version="4",
        status="READY",
    )

    run = SimpleNamespace(
        info=SimpleNamespace(
            run_id="challenger-run-001",
        ),
    )

    context = MagicMock()
    context.__enter__.return_value = run
    context.__exit__.return_value = False

    module.start_run.return_value = context

    client = Mock()

    client.get_model_version_by_alias.return_value = (
        SimpleNamespace(version="3")
    )

    monkeypatch.setattr(
        "src.models.registry_promotion.mlflow",
        module,
    )

    monkeypatch.setattr(
        "src.models.registry_promotion.MlflowClient",
        Mock(return_value=client),
    )

    return module, client


def test_register_and_promote(
    promotion_config,
    mock_mlflow,
):
    module, client = mock_mlflow

    result = register_challenger(
        **promotion_config
    )

    assert result["status"] == "PROMOTED"

    module.log_param.assert_called_once_with(
        "decision_threshold",
        0.35,
    )
    assert result["champion_version"] == "3"
    assert result["challenger_version"] == "4"
    assert result["registry_updated"] is True
    assert result["alias_updated"] is True

    module.register_model.assert_called_once_with(
        model_uri="models:/test-logged-model",
        name="machine_failure_prediction",
    )

    client.set_registered_model_alias.assert_called_once_with(
        name="machine_failure_prediction",
        alias="champion",
        version="4",
    )


def test_retain_champion(
    promotion_config,
    mock_mlflow,
):
    module, client = mock_mlflow

    promotion_config["challenger_metrics"] = {
        "recall": 0.60,
        "f1": 0.50,
        "pr_auc": 0.40,
    }

    result = register_challenger(
        **promotion_config
    )

    assert result["status"] == "RETAIN"
    assert result["registry_updated"] is False
    assert result["alias_updated"] is False

    module.sklearn.log_model.assert_called_once()
    module.register_model.assert_not_called()
    client.set_registered_model_alias.assert_not_called()


def test_pipeline_testing_required(
    promotion_config,
    mock_mlflow,
):
    module, client = mock_mlflow

    promotion_config["tests_passed"] = False

    result = register_challenger(
        **promotion_config
    )

    assert result["status"] == "RETAIN"
    assert result["promote"] is False

    module.register_model.assert_not_called()
    client.set_registered_model_alias.assert_not_called()


def test_promotion_disabled(
    promotion_config,
    mock_mlflow,
):
    module, client = mock_mlflow

    promotion_config["allow_promotion"] = False

    result = register_challenger(
        **promotion_config
    )

    assert result["status"] == "PROMOTION_DISABLED"
    assert result["registry_updated"] is False
    assert result["alias_updated"] is False

    module.register_model.assert_not_called()
    client.set_registered_model_alias.assert_not_called()


def test_champion_changed(
    promotion_config,
    mock_mlflow,
):
    module, client = mock_mlflow

    client.get_model_version_by_alias.return_value = (
        SimpleNamespace(version="5")
    )

    result = register_challenger(
        **promotion_config
    )

    assert result["status"] == "CHAMPION_CHANGED"
    assert result["promote"] is False

    module.register_model.assert_not_called()
    client.set_registered_model_alias.assert_not_called()


def test_champion_changed_after_registration(
    promotion_config,
    mock_mlflow,
):
    module, client = mock_mlflow

    client.get_model_version_by_alias.side_effect = [
        SimpleNamespace(version="3"),
        SimpleNamespace(version="5"),
    ]

    result = register_challenger(
        **promotion_config
    )

    assert result["status"] == "CHAMPION_CHANGED"
    assert result["registry_updated"] is True
    assert result["alias_updated"] is False

    module.register_model.assert_called_once()
    client.set_registered_model_alias.assert_not_called()


def test_registration_not_ready(
    promotion_config,
    mock_mlflow,
):
    module, client = mock_mlflow

    module.register_model.return_value = SimpleNamespace(
        version="4",
        status="PENDING_REGISTRATION",
    )

    result = register_challenger(
        **promotion_config
    )

    assert result["status"] == "REGISTRATION_NOT_READY"
    assert result["registry_updated"] is True
    assert result["alias_updated"] is False

    client.set_registered_model_alias.assert_not_called()


def test_missing_champion(
    promotion_config,
    mock_mlflow,
):
    module, client = mock_mlflow

    promotion_config["champion"] = None
    promotion_config["champion_metrics"] = None

    result = register_challenger(
        **promotion_config
    )

    assert result["status"] == "NO_CHAMPION"
    assert result["promote"] is False

    module.start_run.assert_not_called()
    module.register_model.assert_not_called()
    client.set_registered_model_alias.assert_not_called()
