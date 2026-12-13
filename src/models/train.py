
"""Pelatihan model klasifikasi kegagalan mesin dan pencatatan MLflow."""

from __future__ import annotations

import hashlib
from pathlib import Path

import mlflow
import mlflow.sklearn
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


def load_params() -> dict:
    """Membaca konfigurasi proyek dari params.yaml."""
    with open(ROOT_DIR / "params.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def calculate_file_hash(file_path: Path) -> str:
    """Menghitung SHA256 file dataset."""
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def load_training_data() -> tuple[
    pd.DataFrame, pd.Series, pd.DataFrame, pd.Series
]:
    """Memuat data train dan validation."""
    train_path = ROOT_DIR / "data/processed/train.csv"
    validation_path = ROOT_DIR / "data/processed/validation.csv"

    if not train_path.exists() or not validation_path.exists():
        raise FileNotFoundError(
            "Data train/validation tidak ditemukan. "
            "Jalankan pipeline split data terlebih dahulu."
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


def build_models(random_state: int, y_train: pd.Series) -> dict:
    """Membuat konfigurasi tiga algoritma klasifikasi."""
    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    if positive_count == 0:
        raise ValueError(
            "Data train tidak memiliki kelas kegagalan (1)."
        )

    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),

        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=negative_count / positive_count,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def calculate_metrics(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict:
    """Menghitung Recall, F1-score, dan PR-AUC."""
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1": f1_score(
            y, predictions, zero_division=0
        ),
        "pr_auc": average_precision_score(
            y, probabilities
        ),
    }


def train_models() -> dict:
    """Melatih tiga algoritma dan mencatat hasil ke MLflow."""
    params = load_params()

    random_state = params["project"]["random_state"]

    X_train, y_train, X_validation, y_validation = (
        load_training_data()
    )

    models = build_models(random_state, y_train)

    experiment_name = params["mlflow"]["experiment_name"]
    mlflow.set_experiment(experiment_name)

    train_hash = calculate_file_hash(
        ROOT_DIR / "data/processed/train.csv"
    )

    results = {}

    for model_name, estimator in models.items():

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        with mlflow.start_run(run_name=model_name):

            # Melatih model menggunakan data train.
            pipeline.fit(X_train, y_train)

            # Menghitung metrik train.
            train_metrics = calculate_metrics(
                pipeline,
                X_train,
                y_train,
            )

            # Menghitung metrik validation.
            validation_metrics = calculate_metrics(
                pipeline,
                X_validation,
                y_validation,
            )

            # Mencatat informasi eksperimen.
            mlflow.set_tags({
                "algorithm": model_name,
                "dataset": "AI4I 2020",
                "stage": "training",
                "train_data_sha256": train_hash,
            })

            mlflow.log_params({
                "algorithm": model_name,
                "random_state": random_state,
                "class_weight_strategy": (
                    "balanced"
                    if model_name != "xgboost"
                    else "scale_pos_weight"
                ),
            })

            # Mencatat metrik train.
            for metric_name, value in train_metrics.items():
                mlflow.log_metric(
                    f"train_{metric_name}",
                    value,
                )

            # Mencatat metrik validation.
            for metric_name, value in validation_metrics.items():
                mlflow.log_metric(
                    f"validation_{metric_name}",
                    value,
                )

            # Menyimpan model ke MLflow.
            # Cloudpickle digunakan untuk mendukung
            # penyimpanan pipeline sklearn dan XGBoost.
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="cloudpickle",
            )

            results[model_name] = {
                "train": train_metrics,
                "validation": validation_metrics,
            }

            print(f"\nModel: {model_name}")
            print(f"Train      : {train_metrics}")
            print(f"Validation : {validation_metrics}")

    print("\nSemua proses training selesai.")

    return results


if __name__ == "__main__":
    train_models()