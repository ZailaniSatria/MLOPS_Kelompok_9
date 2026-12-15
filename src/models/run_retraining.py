"""Orkestrasi retraining model berdasarkan monitoring K6."""

import json
from pathlib import Path

import pandas as pd
import yaml
from sklearn.pipeline import Pipeline

from src.features.preprocess import (
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_preprocessor,
)
from src.models.evaluate import (
    build_estimator,
    calculate_metrics,
)
from src.models.promotion import evaluate_promotion
from src.models.registry_adapter import load_champion_model
from src.models.retrain import (
    prepare_adaptation,
    split_adaptation_evaluation,
)

ROOT_DIR = Path(__file__).resolve().parents[2]


def run_retraining(
    monitoring_results,
    train,
    new_batch,
    params,
    *,
    champion=None,
    algorithm=None,
    best_params=None,
    evaluation_ratio=0.3,
    tests_passed=False,
):
    """Menjalankan retraining apabila seluruh prasyarat tersedia."""

    if not monitoring_results["decision"]["trigger"]:
        return {
            "status": "NO_RETRAIN",
            "trigger": False,
            "promote": False,
            "reason": "Ambang retraining tidak terlampaui.",
        }

    if champion is None:
        return {
            "status": "NO_CHAMPION",
            "trigger": True,
            "promote": False,
            "reason": "Model champion belum tersedia.",
        }

    if algorithm is None or best_params is None:
        return {
            "status": "CONFIG_UNAVAILABLE",
            "trigger": True,
            "promote": False,
            "reason": "Konfigurasi training belum tersedia.",
        }

    random_state = params["project"]["random_state"]

    adaptation, evaluation = split_adaptation_evaluation(
        new_batch,
        evaluation_ratio=evaluation_ratio,
        random_state=random_state,
    )

    retraining_data = prepare_adaptation(
        train,
        adaptation,
    )

    X_train = retraining_data[RAW_FEATURE_COLUMNS]
    y_train = retraining_data[TARGET_COLUMN]

    X_eval = evaluation[RAW_FEATURE_COLUMNS]
    y_eval = evaluation[TARGET_COLUMN]

    estimator = build_estimator(
        algorithm,
        best_params,
        random_state,
        y_train,
    )

    challenger = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", estimator),
    ])

    challenger.fit(X_train, y_train)

    champion_metrics = calculate_metrics(
        champion,
        X_eval,
        y_eval,
    )

    challenger_metrics = calculate_metrics(
        challenger,
        X_eval,
        y_eval,
    )

    promotion = evaluate_promotion(
        champion_metrics,
        challenger_metrics,
        params["promotion"],
        tests_passed=tests_passed,
    )

    return {
        "status": promotion["status"],
        "trigger": True,
        "algorithm": algorithm,
        "original_train_rows": len(train),
        "adaptation_rows": len(adaptation),
        "evaluation_rows": len(evaluation),
        "retraining_rows": len(retraining_data),
        "champion_metrics": champion_metrics,
        "challenger_metrics": challenger_metrics,
        "promote": promotion["promote"],
        "reasons": promotion["reasons"],
        "registry_updated": False,
    }


def run_retraining_from_registry(
    monitoring_results,
    train,
    new_batch,
    params,
    *,
    evaluation_results=None,
    evaluation_ratio=0.3,
    tests_passed=False,
):
    """Menghubungkan automated retraining dengan MLflow Registry."""

    if not monitoring_results["decision"]["trigger"]:
        return run_retraining(
            monitoring_results,
            train,
            new_batch,
            params,
        )

    model_name = params["mlflow"]["registered_model"]

    champion = load_champion_model(model_name)

    if champion is None:
        return {
            "status": "NO_CHAMPION",
            "trigger": True,
            "promote": False,
            "reason": "Model champion belum tersedia.",
        }

    algorithm = champion.algorithm
    best_params = None

    if evaluation_results is not None:
        model_config = evaluation_results.get(
            "models", {}
        ).get(algorithm, {})

        best_params = model_config.get("best_params")

    result = run_retraining(
        monitoring_results,
        train,
        new_batch,
        params,
        champion=champion.model,
        algorithm=algorithm,
        best_params=best_params,
        evaluation_ratio=evaluation_ratio,
        tests_passed=tests_passed,
    )

    result.update({
        "registered_model": model_name,
        "champion_version": champion.version,
        "champion_run_id": champion.run_id,
    })

    return result


def main():
    """Menjalankan retraining berdasarkan monitoring dan registry."""

    with (ROOT_DIR / "params.yaml").open(
        encoding="utf-8"
    ) as file:
        params = yaml.safe_load(file)

    with (
        ROOT_DIR / "reports/monitoring_results.json"
    ).open(encoding="utf-8") as file:
        monitoring_results = json.load(file)

    train = pd.read_csv(
        ROOT_DIR / "data/processed/train.csv"
    )

    new_batch = pd.read_csv(
        ROOT_DIR / "data/processed/new_batch.csv"
    )

    evaluation_path = (
        ROOT_DIR
        / "reports/model_evaluation/evaluation_results.json"
    )

    evaluation_results = None

    if (
        monitoring_results["decision"]["trigger"]
        and evaluation_path.exists()
    ):
        with evaluation_path.open(
            encoding="utf-8"
        ) as file:
            evaluation_results = json.load(file)

    results = run_retraining_from_registry(
        monitoring_results,
        train,
        new_batch,
        params,
        evaluation_results=evaluation_results,
    )

    output_path = (
        ROOT_DIR / "reports/retraining_results.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=2,
            allow_nan=False,
        )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
