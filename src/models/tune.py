"""Hyperparameter tuning menggunakan Optuna dan MLflow."""

from __future__ import annotations

import hashlib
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
OPTUNA_DB = ROOT_DIR / "optuna_studies.db"
OPTUNA_STORAGE = f"sqlite:///{OPTUNA_DB.as_posix()}"


def load_params() -> dict:
    with open(ROOT_DIR / "params.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def calculate_file_hash(file_path: Path) -> str:
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def load_training_data():
    train_path = ROOT_DIR / "data/processed/train.csv"
    validation_path = ROOT_DIR / "data/processed/validation.csv"

    if not train_path.exists() or not validation_path.exists():
        raise FileNotFoundError(
            "Data train/validation tidak ditemukan. "
            "Jalankan split_data.py terlebih dahulu."
        )

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    required_columns = RAW_FEATURE_COLUMNS + [TARGET_COLUMN]

    for name, dataframe in [
        ("train", train_df),
        ("validation", validation_df),
    ]:
        missing = set(required_columns) - set(dataframe.columns)

        if missing:
            raise ValueError(
                f"Kolom pada data {name} tidak lengkap: {sorted(missing)}"
            )

    X_train = train_df[RAW_FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]

    X_validation = validation_df[RAW_FEATURE_COLUMNS]
    y_validation = validation_df[TARGET_COLUMN]

    return X_train, y_train, X_validation, y_validation


def find_best_threshold(
    probabilities: np.ndarray,
    y_true: pd.Series,
    min_recall: float = 0.80,
) -> tuple[float, float, float]:
    """Mencari threshold probabilitas terbaik pada data validation."""
    thresholds = np.linspace(0.15, 0.85, 71)
    best_threshold = 0.50
    best_f1 = -1.0
    best_recall = 0.0

    eligible_candidates = []
    fallback_candidates = []

    for thresh in thresholds:
        preds = (probabilities >= thresh).astype(int)
        rec = float(recall_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))
        candidate = (f1, rec, float(thresh))

        if rec >= min_recall:
            eligible_candidates.append(candidate)
        fallback_candidates.append(candidate)

    pool = eligible_candidates if eligible_candidates else fallback_candidates
    if pool:
        best_f1, best_recall, best_threshold = max(
            pool,
            key=lambda item: (item[0], item[1]),
        )

    return best_threshold, best_f1, best_recall


def calculate_metrics(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = 0.50,
) -> dict:
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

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


def build_estimator(
    algorithm: str,
    trial: optuna.Trial | optuna.trial.FixedTrial,
    random_state: int,
    negative_count: int,
    positive_count: int,
):
    if algorithm == "logistic_regression":
        return LogisticRegression(
            C=trial.suggest_float(
                "C", 0.001, 100, log=True
            ),
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        )

    if algorithm == "random_forest":
        return RandomForestClassifier(
            n_estimators=trial.suggest_int(
                "n_estimators", 100, 400
            ),
            max_depth=trial.suggest_categorical(
                "max_depth", [None, 10, 20, 30]
            ),
            min_samples_split=trial.suggest_int(
                "min_samples_split", 2, 10
            ),
            min_samples_leaf=trial.suggest_int(
                "min_samples_leaf", 1, 5
            ),
            max_features=trial.suggest_categorical(
                "max_features", ["sqrt", "log2"]
            ),
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )

    if algorithm == "xgboost":
        imbalance_ratio = negative_count / positive_count

        return XGBClassifier(
            n_estimators=trial.suggest_int(
                "n_estimators", 100, 400
            ),
            max_depth=trial.suggest_int(
                "max_depth", 3, 8
            ),
            learning_rate=trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            subsample=trial.suggest_float(
                "subsample", 0.7, 1.0
            ),
            colsample_bytree=trial.suggest_float(
                "colsample_bytree", 0.7, 1.0
            ),
            min_child_weight=trial.suggest_int(
                "min_child_weight", 1, 10
            ),
            gamma=trial.suggest_float(
                "gamma", 0, 5
            ),
            scale_pos_weight=trial.suggest_float(
                "scale_pos_weight",
                max(1.0, imbalance_ratio * 0.5),
                max(1.01, imbalance_ratio * 2),
                log=True,
            ),
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )

    raise ValueError(f"Algoritma tidak dikenal: {algorithm}")


def tune_algorithm(
    algorithm: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    random_state: int,
    n_trials: int,
    min_recall: float,
    train_hash: str,
) -> dict:

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    if positive_count == 0:
        raise ValueError("Data train tidak memiliki kelas kegagalan (1).")

    def objective(trial: optuna.Trial) -> float:

        estimator = build_estimator(
            algorithm,
            trial,
            random_state,
            negative_count,
            positive_count,
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        with mlflow.start_run(
            run_name=f"{algorithm}_trial_{trial.number}",
            nested=True,
        ):
            pipeline.fit(X_train, y_train)

            val_probs = pipeline.predict_proba(X_validation)[:, 1]
            best_thresh, val_f1, val_recall = find_best_threshold(
                val_probs,
                y_validation,
                min_recall=min_recall,
            )
            val_pr_auc = float(
                average_precision_score(y_validation, val_probs)
            )

            train_metrics = calculate_metrics(
                pipeline, X_train, y_train, threshold=best_thresh
            )

            validation_metrics = {
                "recall": val_recall,
                "f1": val_f1,
                "pr_auc": val_pr_auc,
            }

            mlflow.set_tags({
                "algorithm": algorithm,
                "stage": "hyperparameter_tuning",
                "dataset": "AI4I 2020",
                "train_data_sha256": train_hash,
            })

            mlflow.log_params(trial.params)
            mlflow.log_param("decision_threshold", best_thresh)

            mlflow.log_metrics({
                f"train_{name}": value
                for name, value in train_metrics.items()
            })

            mlflow.log_metrics({
                f"validation_{name}": value
                for name, value in validation_metrics.items()
            })

            trial.set_user_attr("best_threshold", best_thresh)
            trial.set_user_attr("validation_recall", val_recall)
            trial.set_user_attr("validation_pr_auc", val_pr_auc)

            return val_f1

    study = optuna.create_study(
        direction="maximize",
        study_name=f"{algorithm}_optimization",
        storage=OPTUNA_STORAGE,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )

    with mlflow.start_run(run_name=f"tuning_{algorithm}"):

        mlflow.set_tags({
            "algorithm": algorithm,
            "stage": "tuning_parent",
            "dataset": "AI4I 2020",
        })

        study.optimize(
            objective,
            n_trials=n_trials,
            show_progress_bar=False,
        )

        best_thresh = float(
            study.best_trial.user_attrs.get("best_threshold", 0.50)
        )
        best_trial = optuna.trial.FixedTrial(study.best_params)

        best_estimator = build_estimator(
            algorithm,
            best_trial,
            random_state,
            negative_count,
            positive_count,
        )

        best_pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", best_estimator),
            ]
        )

        best_pipeline.fit(X_train, y_train)

        train_metrics = calculate_metrics(
            best_pipeline, X_train, y_train, threshold=best_thresh
        )

        validation_metrics = calculate_metrics(
            best_pipeline, X_validation, y_validation, threshold=best_thresh
        )

        mlflow.log_params({
            f"best_{name}": value
            for name, value in study.best_params.items()
        })
        mlflow.log_param("best_decision_threshold", best_thresh)

        mlflow.log_metric(
            "best_validation_f1",
            float(validation_metrics["f1"]),
        )

        mlflow.log_metrics({
            f"best_validation_{name}": value
            for name, value in validation_metrics.items()
        })

        mlflow.log_metrics({
            f"best_train_{name}": value
            for name, value in train_metrics.items()
        })

        mlflow.set_tag("train_data_sha256", train_hash)

        mlflow.sklearn.log_model(
            sk_model=best_pipeline,
            name="best_model",
            serialization_format="cloudpickle",
        )

        result = {
            "algorithm": algorithm,
            "best_params": study.best_params,
            "best_threshold": best_thresh,
            "best_validation_f1": float(validation_metrics["f1"]),
            "validation_metrics": validation_metrics,
            "train_metrics": train_metrics,
            "n_trials_total": len(study.trials),
        }

    print(f"\nHasil tuning: {algorithm}")
    print(f"Jumlah trial total: {result['n_trials_total']}")
    print(f"Best parameters: {result['best_params']}")
    print(f"Best threshold: {result['best_threshold']:.4f}")
    print(f"Train metrics: {result['train_metrics']}")
    print(f"Validation metrics: {result['validation_metrics']}")

    return result


def tune_models() -> dict:
    params = load_params()

    random_state = params["project"]["random_state"]
    min_recall = float(params.get("promotion", {}).get("min_recall", 0.80))

    X_train, y_train, X_validation, y_validation = (
        load_training_data()
    )

    train_hash = calculate_file_hash(
        ROOT_DIR / "data/processed/train.csv"
    )

    experiment_name = params["mlflow"]["experiment_name"]
    mlflow.set_experiment(experiment_name)

    n_trials = params.get("tuning", {}).get("n_trials", 10)
    algorithms = params["model"]["algorithms"]

    results = {}

    for algorithm in algorithms:
        results[algorithm] = tune_algorithm(
            algorithm=algorithm,
            X_train=X_train,
            y_train=y_train,
            X_validation=X_validation,
            y_validation=y_validation,
            random_state=random_state,
            n_trials=n_trials,
            min_recall=min_recall,
            train_hash=train_hash,
        )

    print("\n====================================")
    print("SEMUA HYPERPARAMETER TUNING SELESAI")
    print("====================================")

    for algorithm, result in results.items():
        print(
            f"{algorithm}: "
            f"F1 validation = {result['best_validation_f1']:.4f} "
            f"(threshold={result['best_threshold']:.2f})"
        )

    print(f"\nDatabase Optuna: {OPTUNA_DB}")

    return results


if __name__ == "__main__":
    tune_models()
