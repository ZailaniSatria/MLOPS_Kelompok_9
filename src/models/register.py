"""Model registration menggunakan MLflow Model Registry."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import yaml
from mlflow import MlflowClient

ROOT_DIR = Path(__file__).resolve().parents[2]

REPORT_PATH = (
    ROOT_DIR
    / "reports"
    / "model_evaluation"
    / "evaluation_results.json"
)


def load_params() -> dict:
    with open(ROOT_DIR / "params.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_evaluation_results() -> dict:
    if not REPORT_PATH.exists():
        raise FileNotFoundError(
            f"Laporan evaluasi tidak ditemukan: {REPORT_PATH}"
        )

    with open(REPORT_PATH, encoding="utf-8") as file:
        return json.load(file)


def resolve_artifact_uri(client: MlflowClient, run_id: str) -> str:
    """Menentukan URI artefak model pada run MLflow."""
    artifacts = client.list_artifacts(run_id)
    artifact_names = {item.path for item in artifacts}

    if "evaluated_model" in artifact_names:
        return f"runs:/{run_id}/evaluated_model"
    if "model" in artifact_names:
        return f"runs:/{run_id}/model"
    if "best_model" in artifact_names:
        return f"runs:/{run_id}/best_model"

    return f"runs:/{run_id}/evaluated_model"


def register_models() -> dict:
    """Mendaftarkan model yang memenuhi kriteria promosi."""

    params = load_params()
    evaluation = load_evaluation_results()

    experiment_name = params["mlflow"]["experiment_name"]
    registered_model_name = params["mlflow"]["registered_model"]

    mlflow.set_experiment(experiment_name)

    client = MlflowClient()

    print("\n====================================")
    print("MODEL REGISTRATION")
    print("====================================")

    print(f"Registered model: {registered_model_name}")

    # Memeriksa model yang memenuhi seluruh ambang promosi.
    eligible_models = {
        name: result
        for name, result in evaluation["models"].items()
        if result["promotion_eligible"]
    }

    if not eligible_models:
        result = {
            "status": "NO_CHAMPION",
            "registered_model": registered_model_name,
            "champion": None,
            "message": (
                "Tidak ada model yang memenuhi seluruh "
                "kriteria promosi. Tidak ada champion yang didaftarkan."
            ),
            "registered_versions": [],
        }

        output_path = (
            ROOT_DIR
            / "reports"
            / "model_registration"
        )

        output_path.mkdir(parents=True, exist_ok=True)

        report_file = output_path / "registration_results.json"

        with open(report_file, "w", encoding="utf-8") as file:
            json.dump(result, file, indent=4)

        print("\nTidak ada model yang memenuhi syarat promosi.")
        print("Status: NO_CHAMPION")
        print(f"Laporan: {report_file}")

        return result

    # Memilih kandidat dengan F1-score test tertinggi
    # hanya dari model yang memenuhi seluruh ambang.
    champion_candidate = max(
        eligible_models,
        key=lambda name: eligible_models[name]["test_metrics"]["f1"],
    )

    print(f"\nKandidat champion: {champion_candidate}")

    candidate_info = eligible_models[champion_candidate]
    selected_run_id = candidate_info.get("run_id")

    if not selected_run_id:
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            raise RuntimeError(
                f"Experiment MLflow tidak ditemukan: {experiment_name}"
            )

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=(
                f"tags.algorithm = '{champion_candidate}' "
                "AND tags.stage = 'final_test_evaluation'"
            ),
            order_by=["start_time DESC"],
            max_results=10,
        )

        if not runs:
            raise RuntimeError(
                f"Run evaluasi MLflow tidak ditemukan untuk {champion_candidate}."
            )

        selected_run_id = runs[0].info.run_id

    model_uri = resolve_artifact_uri(client, selected_run_id)

    model_version = mlflow.register_model(
        model_uri=model_uri,
        name=registered_model_name,
    )

    # Menetapkan alias champion ke versi model yang baru didaftarkan.
    client.set_registered_model_alias(
        name=registered_model_name,
        alias="champion",
        version=model_version.version,
    )

    # Menandai versi yang terdaftar.
    client.set_model_version_tag(
        name=registered_model_name,
        version=model_version.version,
        key="algorithm",
        value=champion_candidate,
    )

    client.set_model_version_tag(
        name=registered_model_name,
        version=model_version.version,
        key="promotion_status",
        value="champion",
    )

    result = {
        "status": "REGISTERED",
        "registered_model": registered_model_name,
        "champion": champion_candidate,
        "alias": "champion",
        "model_version": str(model_version.version),
        "run_id": selected_run_id,
        "test_metrics": candidate_info["test_metrics"],
        "decision_threshold": candidate_info.get("decision_threshold"),
        "registered_versions": [str(model_version.version)],
    }

    output_path = (
        ROOT_DIR
        / "reports"
        / "model_registration"
    )

    output_path.mkdir(parents=True, exist_ok=True)

    report_file = output_path / "registration_results.json"

    with open(report_file, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    print("\nModel berhasil didaftarkan.")
    print(f"Champion: {champion_candidate}")
    print(f"Alias   : champion -> v{model_version.version}")
    print(f"Run ID  : {selected_run_id}")
    print(f"Laporan : {report_file}")

    return result


if __name__ == "__main__":
    register_models()
