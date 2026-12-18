"""Evaluasi model hasil tuning menggunakan data test dan MLflow."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features.preprocess import (
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_preprocessor,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "reports" / "model_evaluation"


def load_params() -> dict:
    """Membaca konfigurasi proyek."""
    with open(ROOT_DIR / "params.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_best_tuning_config(algorithm: str) -> tuple[dict, float]:
    """Mengambil parameter terbaik dan threshold validasi dari database Optuna."""
    database_path = ROOT_DIR / "optuna_studies.db"

    if not database_path.exists():
        raise FileNotFoundError(
            "Database Optuna tidak ditemukan. "
            "Periksa tahap tuning terlebih dahulu."
        )

    study = optuna.load_study(
        study_name=f"{algorithm}_optimization",
        storage=f"sqlite:///{database_path.as_posix()}",
    )

    best_threshold = float(
        study.best_trial.user_attrs.get("best_threshold", 0.50)
    )

    return study.best_params, best_threshold


def load_data():
    """Memuat data train, validation, dan test."""
    train_path = ROOT_DIR / "data/processed/train.csv"
    validation_path = ROOT_DIR / "data/processed/validation.csv"
    test_path = ROOT_DIR / "data/processed/test.csv"

    for path in [train_path, validation_path, test_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"File data tidak ditemukan: {path}"
            )

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)
    test_df = pd.read_csv(test_path)

    required_columns = RAW_FEATURE_COLUMNS + [TARGET_COLUMN]

    for name, dataframe in [
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df),
    ]:
        missing = set(required_columns) - set(dataframe.columns)

        if missing:
            raise ValueError(
                f"Kolom pada data {name} tidak lengkap: {sorted(missing)}"
            )

    X_train = pd.concat(
        [
            train_df[RAW_FEATURE_COLUMNS],
            validation_df[RAW_FEATURE_COLUMNS],
        ],
        ignore_index=True,
    )

    y_train = pd.concat(
        [
            train_df[TARGET_COLUMN],
            validation_df[TARGET_COLUMN],
        ],
        ignore_index=True,
    )

    X_test = test_df[RAW_FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]

    return X_train, y_train, X_test, y_test


def build_estimator(
    algorithm: str,
    best_params: dict,
    random_state: int,
    y_train: pd.Series,
):
    """Membuat estimator berdasarkan parameter terbaik."""

    positive_count = int((y_train == 1).sum())

    if positive_count == 0:
        raise ValueError("Data train tidak memiliki kelas kegagalan (1).")

    if algorithm == "logistic_regression":
        return LogisticRegression(
            **best_params,
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        )

    if algorithm == "random_forest":
        return RandomForestClassifier(
            **best_params,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )

    if algorithm == "xgboost":
        return XGBClassifier(
            **best_params,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )

    raise ValueError(f"Algoritma tidak dikenal: {algorithm}")


def calculate_metrics(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = 0.50,
) -> dict:
    """Menghitung metrik evaluasi."""
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(np.int64)

    return {
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "pr_auc": float(
            average_precision_score(y, probabilities)
        ),
    }


def evaluate_models() -> dict:
    """Melatih ulang model dan mengevaluasi data test."""

    params = load_params()
    random_state = params["project"]["random_state"]

    X_train, y_train, X_test, y_test = load_data()

    experiment_name = params["mlflow"]["experiment_name"]
    mlflow.set_experiment(experiment_name)

    promotion_rules = params["promotion"]

    thresholds = {
        "recall": promotion_rules["min_recall"],
        "f1": promotion_rules["min_f1"],
        "pr_auc": promotion_rules["min_pr_auc"],
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    for algorithm in params["model"]["algorithms"]:

        best_params, decision_threshold = load_best_tuning_config(algorithm)

        estimator = build_estimator(
            algorithm,
            best_params,
            random_state,
            y_train,
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        with mlflow.start_run(
            run_name=f"test_evaluation_{algorithm}"
        ) as active_run:

            run_id = active_run.info.run_id

            # Melatih ulang menggunakan train + validation.
            pipeline.fit(X_train, y_train)

            # Evaluasi dilakukan pada data test menggunakan threshold validasi.
            test_metrics = calculate_metrics(
                pipeline,
                X_test,
                y_test,
                threshold=decision_threshold,
            )

            # Pemeriksaan seluruh kriteria promosi.
            passed = all(
                test_metrics[metric] >= threshold
                for metric, threshold in thresholds.items()
            )

            mlflow.set_tags({
                "algorithm": algorithm,
                "stage": "final_test_evaluation",
                "dataset": "AI4I 2020",
                "promotion_eligible": str(passed),
            })

            mlflow.log_params(best_params)
            mlflow.log_param("decision_threshold", decision_threshold)

            mlflow.log_metrics({
                f"test_{metric}": value
                for metric, value in test_metrics.items()
            })

            mlflow.log_metrics({
                f"threshold_{metric}": value
                for metric, value in thresholds.items()
            })

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="evaluated_model",
                serialization_format="cloudpickle",
            )

            results[algorithm] = {
                "run_id": run_id,
                "best_params": best_params,
                "decision_threshold": decision_threshold,
                "test_metrics": test_metrics,
                "promotion_eligible": passed,
            }

            print(f"\nModel: {algorithm}")
            print(f"Run ID          : {run_id}")
            print(f"Best parameters : {best_params}")
            print(f"Threshold       : {decision_threshold:.4f}")
            print(f"Test metrics    : {test_metrics}")
            print(f"Promotion       : {'PASS' if passed else 'NO'}")

    # Menentukan kandidat terbaik dari model yang lolos.
    eligible_models = {
        name: result
        for name, result in results.items()
        if result["promotion_eligible"]
    }

    if eligible_models:
        champion_candidate = max(
            eligible_models,
            key=lambda name: eligible_models[name]["test_metrics"]["f1"],
        )
    else:
        champion_candidate = None

    final_report = {
        "models": results,
        "thresholds": thresholds,
        "champion_candidate": champion_candidate,
        "status": (
            "CANDIDATE_FOUND"
            if champion_candidate
            else "NO_CHAMPION"
        ),
    }

    report_path = RESULTS_DIR / "evaluation_results.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(final_report, file, indent=4)

    print("\n====================================")
    print("EVALUASI MODEL SELESAI")
    print("====================================")
    print(f"Kandidat champion: {champion_candidate}")
    print(f"Laporan: {report_path}")

    return final_report


if __name__ == "__main__":
    evaluate_models()
