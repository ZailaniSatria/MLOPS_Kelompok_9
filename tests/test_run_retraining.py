"""Pengujian orkestrasi automated retraining K7."""

from unittest.mock import Mock

import pandas as pd
import pytest

from src.models.run_retraining import (
    run_retraining,
    run_retraining_from_registry,
)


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
            "registered_model": "machine_failure_prediction",
            "experiment_name": "AI4I-Test",
        },
    }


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


def test_no_retraining(params, dataset):
    result = run_retraining(
        {"decision": {"trigger": False}},
        dataset,
        dataset,
        params,
    )

    assert result["status"] == "NO_RETRAIN"
    assert result["trigger"] is False
    assert result["promote"] is False


def test_no_champion(params, dataset):
    result = run_retraining(
        {"decision": {"trigger": True}},
        dataset,
        dataset,
        params,
    )

    assert result["status"] == "NO_CHAMPION"
    assert result["promote"] is False


def test_missing_training_configuration(
    params,
    dataset,
):
    result = run_retraining(
        {"decision": {"trigger": True}},
        dataset,
        dataset,
        params,
        champion=Mock(),
    )

    assert result["status"] == "CONFIG_UNAVAILABLE"
    assert result["promote"] is False


@pytest.mark.parametrize(
    "challenger_metrics,tests_passed,expected",
    [
        (
            {"recall": 0.90, "f1": 0.80, "pr_auc": 0.75},
            True,
            "PROMOTE",
        ),
        (
            {"recall": 0.60, "f1": 0.50, "pr_auc": 0.40},
            True,
            "RETAIN",
        ),
        (
            {"recall": 0.90, "f1": 0.80, "pr_auc": 0.75},
            False,
            "RETAIN",
        ),
    ],
)
def test_retraining_promotion_gate(
    monkeypatch,
    params,
    dataset,
    challenger_metrics,
    tests_passed,
    expected,
):
    champion = Mock()
    challenger = Mock()

    challenger.predict_proba.side_effect = lambda X: (
        pd.DataFrame(
            [[0.4, 0.6]] * len(X)
        ).to_numpy()
    )

    monkeypatch.setattr(
        "src.models.run_retraining.build_estimator",
        Mock(),
    )

    monkeypatch.setattr(
        "src.models.run_retraining.Pipeline",
        Mock(return_value=challenger),
    )

    metrics = Mock(side_effect=[
        {
            "recall": 0.80,
            "f1": 0.70,
            "pr_auc": 0.65,
        },
        challenger_metrics,
    ])

    monkeypatch.setattr(
        "src.models.run_retraining.calculate_metrics",
        metrics,
    )

    train = dataset.iloc[:60].copy()
    new_batch = dataset.iloc[60:].copy()

    result = run_retraining(
        {"decision": {"trigger": True}},
        train,
        new_batch,
        params,
        champion=champion,
        algorithm="random_forest",
        best_params={"n_estimators": 10},
        evaluation_ratio=0.3,
        tests_passed=tests_passed,
    )

    assert result["status"] == expected
    assert result["promote"] == (expected == "PROMOTE")
    assert result["adaptation_rows"] == 42
    assert result["evaluation_rows"] == 18
    assert result["adaptation_train_rows"] == 33
    assert result["validation_rows"] == 9
    assert result["retraining_rows"] == 93

    assert result["champion_threshold"] == 0.50
    assert 0.15 <= result["challenger_threshold"] <= 0.85
    assert result["registry_updated"] is False

    challenger.fit.assert_called_once()

    X_fit, y_fit = challenger.fit.call_args.args

    assert len(X_fit) == 93
    assert len(y_fit) == 93
    assert metrics.call_count == 2

    assert metrics.call_args_list[0].kwargs[
        "threshold"
    ] == result["champion_threshold"]

    assert metrics.call_args_list[1].kwargs[
        "threshold"
    ] == result["challenger_threshold"]

    X_validation = challenger.predict_proba.call_args.args[0]
    X_evaluation = metrics.call_args_list[1].args[1]

    assert len(X_validation) == 9
    assert set(X_validation.index).isdisjoint(
        X_evaluation.index
    )

    champion_eval = metrics.call_args_list[0].args
    challenger_eval = metrics.call_args_list[1].args

    assert champion_eval[0] is champion
    assert challenger_eval[0] is challenger

    pd.testing.assert_frame_equal(
        champion_eval[1],
        challenger_eval[1],
    )

    pd.testing.assert_series_equal(
        champion_eval[2],
        challenger_eval[2],
    )


def test_registry_skipped_without_trigger(
    monkeypatch,
    params,
    dataset,
):
    loader = Mock()

    monkeypatch.setattr(
        "src.models.run_retraining.load_champion_model",
        loader,
    )

    result = run_retraining_from_registry(
        {"decision": {"trigger": False}},
        dataset,
        dataset,
        params,
    )

    assert result["status"] == "NO_RETRAIN"
    assert result["trigger"] is False
    assert result["promote"] is False

    loader.assert_not_called()


def test_registry_champion_unavailable(
    monkeypatch,
    params,
    dataset,
):
    loader = Mock(return_value=None)

    monkeypatch.setattr(
        "src.models.run_retraining.load_champion_model",
        loader,
    )

    result = run_retraining_from_registry(
        {"decision": {"trigger": True}},
        dataset,
        dataset,
        params,
    )

    assert result["status"] == "NO_CHAMPION"
    assert result["trigger"] is True
    assert result["promote"] is False

    loader.assert_called_once_with(
        "machine_failure_prediction"
    )


def test_registry_missing_configuration(
    monkeypatch,
    params,
    dataset,
):
    champion = Mock()
    champion.algorithm = "random_forest"
    champion.version = "3"
    champion.run_id = "test-run-001"

    monkeypatch.setattr(
        "src.models.run_retraining.load_champion_model",
        Mock(return_value=champion),
    )

    result = run_retraining_from_registry(
        {"decision": {"trigger": True}},
        dataset,
        dataset,
        params,
    )

    assert result["status"] == "CONFIG_UNAVAILABLE"
    assert result["champion_version"] == "3"
    assert result["champion_run_id"] == "test-run-001"
    assert result["promote"] is False


def test_registry_retraining_integration(
    monkeypatch,
    params,
    dataset,
):
    champion = Mock()
    champion.algorithm = "random_forest"
    champion.version = "3"
    champion.run_id = "test-run-001"

    loader = Mock(return_value=champion)

    monkeypatch.setattr(
        "src.models.run_retraining.load_champion_model",
        loader,
    )

    runner = Mock(return_value={
        "status": "RETAIN",
        "trigger": True,
        "promote": False,
        "registry_updated": False,
    })

    monkeypatch.setattr(
        "src.models.run_retraining.run_retraining",
        runner,
    )

    evaluation_results = {
        "models": {
            "random_forest": {
                "best_params": {
                    "n_estimators": 10,
                },
            },
        },
    }

    result = run_retraining_from_registry(
        {"decision": {"trigger": True}},
        dataset,
        dataset,
        params,
        evaluation_results=evaluation_results,
    )

    assert result["status"] == "RETAIN"
    assert result["registered_model"] == (
        "machine_failure_prediction"
    )
    assert result["champion_version"] == "3"
    assert result["champion_run_id"] == "test-run-001"
    assert result["registry_updated"] is False

    loader.assert_called_once_with(
        "machine_failure_prediction"
    )

    runner.assert_called_once()

    arguments = runner.call_args.kwargs

    assert arguments["champion"] is champion.model
    assert arguments["algorithm"] == "random_forest"
    assert arguments["best_params"] == {
        "n_estimators": 10,
    }
    assert arguments["evaluation_ratio"] == 0.3
    assert arguments["tests_passed"] is False
    assert arguments["persist_challenger"] is False


def test_challenger_passed_to_registry(
    monkeypatch,
    params,
    dataset,
):
    champion = Mock()
    challenger = Mock()

    metadata = Mock()
    metadata.model = champion
    metadata.decision_threshold = 0.65

    challenger.predict_proba.side_effect = lambda X: (
        pd.DataFrame(
            [[0.4, 0.6]] * len(X)
        ).to_numpy()
    )

    monkeypatch.setattr(
        "src.models.run_retraining.build_estimator",
        Mock(),
    )

    monkeypatch.setattr(
        "src.models.run_retraining.Pipeline",
        Mock(return_value=challenger),
    )

    monkeypatch.setattr(
        "src.models.run_retraining.calculate_metrics",
        Mock(side_effect=[
            {
                "recall": 0.80,
                "f1": 0.70,
                "pr_auc": 0.65,
            },
            {
                "recall": 0.90,
                "f1": 0.80,
                "pr_auc": 0.75,
            },
        ]),
    )

    register = Mock(return_value={
        "status": "PROMOTION_DISABLED",
        "registry_updated": False,
        "alias_updated": False,
        "challenger_run_id": "test-challenger-run",
    })

    monkeypatch.setattr(
        "src.models.run_retraining.register_challenger",
        register,
    )

    result = run_retraining(
        {"decision": {"trigger": True}},
        dataset.iloc[:60].copy(),
        dataset.iloc[60:].copy(),
        params,
        champion=champion,
        algorithm="random_forest",
        best_params={"n_estimators": 30},
        champion_metadata=metadata,
        persist_challenger=True,
        allow_promotion=False,
        tests_passed=True,
    )

    assert result["status"] == "PROMOTION_DISABLED"
    assert result["alias_updated"] is False
    assert result["challenger_run_id"] == (
        "test-challenger-run"
    )

    register.assert_called_once()

    arguments = register.call_args.kwargs

    assert arguments["challenger"] is challenger

    assert result["champion_threshold"] == 0.65

    assert arguments["decision_threshold"] == (
        result["challenger_threshold"]
    )
    assert arguments["champion"] is metadata
    assert arguments["allow_promotion"] is False


def test_persistence_requires_metadata(params, dataset):
    with pytest.raises(
        ValueError,
        match="Metadata champion",
    ):
        run_retraining(
            {"decision": {"trigger": True}},
            dataset,
            dataset,
            params,
            champion=Mock(),
            algorithm="random_forest",
            best_params={"n_estimators": 10},
            persist_challenger=True,
        )


@pytest.mark.parametrize(
    "run_id,expected",
    [
        ("different-run", False),
        ("test-run-001", True),
    ],
)
def test_verify_configuration_before_promotion(
    monkeypatch,
    params,
    dataset,
    run_id,
    expected,
):
    champion = Mock()
    champion.algorithm = "random_forest"
    champion.version = "3"
    champion.run_id = "test-run-001"

    monkeypatch.setattr(
        "src.models.run_retraining.load_champion_model",
        Mock(return_value=champion),
    )

    runner = Mock(return_value={
        "status": "RETAIN",
        "registry_updated": False,
    })

    monkeypatch.setattr(
        "src.models.run_retraining.run_retraining",
        runner,
    )

    result = run_retraining_from_registry(
        {"decision": {"trigger": True}},
        dataset,
        dataset,
        params,
        evaluation_results={
            "models": {
                "random_forest": {
                    "best_params": {
                        "n_estimators": 30,
                    },
                    "run_id": run_id,
                },
            },
        },
        tests_passed=True,
        persist_challenger=True,
        allow_promotion=True,
    )

    assert result["configuration_verified"] is expected

    assert (
        runner.call_args.kwargs["allow_promotion"]
        is expected
    )


def test_prediction_log_cannot_trigger_batch_retraining(
    monkeypatch,
    params,
    dataset,
):
    loader = Mock()

    monkeypatch.setattr(
        "src.models.run_retraining.load_champion_model",
        loader,
    )

    result = run_retraining_from_registry(
        {
            "source": "prediction_log",
            "decision": {"trigger": True},
        },
        dataset,
        dataset,
        params,
    )

    assert result["status"] == "UNSUPPORTED_SOURCE"
    assert result["promote"] is False

    loader.assert_not_called()


def test_missing_champion_threshold(params, dataset):
    champion = Mock()
    metadata = Mock()
    metadata.model = champion
    metadata.decision_threshold = None

    result = run_retraining(
        {"decision": {"trigger": True}},
        dataset.iloc[:60].copy(),
        dataset.iloc[60:].copy(),
        params,
        champion=champion,
        champion_metadata=metadata,
        algorithm="random_forest",
        best_params={"n_estimators": 10},
    )

    assert result["status"] == "THRESHOLD_UNAVAILABLE"
    assert result["promote"] is False
