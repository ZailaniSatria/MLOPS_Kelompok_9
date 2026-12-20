"""Penyimpanan dan promosi challenger pada MLflow Registry."""

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from src.models.promotion import evaluate_promotion
from src.models.registry_adapter import validate_threshold


def register_challenger(
    challenger,
    champion,
    champion_metrics,
    challenger_metrics,
    params,
    *,
    algorithm,
    best_params,
    decision_threshold,
    tests_passed=False,
    allow_promotion=False,
):
    """Menyimpan challenger dan memeriksa kelayakan promosi."""

    model_name = params["mlflow"]["registered_model"]
    experiment_name = params["mlflow"]["experiment_name"]

    promotion = evaluate_promotion(
        champion_metrics,
        challenger_metrics,
        params["promotion"],
        tests_passed=tests_passed,
    )

    result = {
        "status": promotion["status"],
        "promote": promotion["promote"],
        "reasons": promotion["reasons"],
        "registered_model": model_name,
        "champion_version": None,
        "challenger_version": None,
        "challenger_run_id": None,
        "registry_updated": False,
        "alias_updated": False,
    }

    if champion is None:
        result.update({
            "status": "NO_CHAMPION",
            "promote": False,
            "reasons": ["Champion belum tersedia."],
        })
        return result

    if champion.model_name != model_name:
        raise ValueError(
            "Nama champion tidak sesuai dengan registry."
        )

    result["champion_version"] = champion.version

    mlflow.set_experiment(experiment_name)

    client = MlflowClient()

    with mlflow.start_run(
        run_name=f"retraining_{algorithm}"
    ) as run:
        mlflow.set_tags({
            "stage": "automated_retraining",
            "algorithm": algorithm,
            "champion_version": champion.version,
            "champion_run_id": champion.run_id,
            "promotion_eligible": str(
                promotion["promote"]
            ),
        })

        mlflow.log_params(best_params)
        mlflow.log_param(
            "decision_threshold",
            validate_threshold(decision_threshold),
        )

        mlflow.log_metrics({
            f"champion_{key}": value
            for key, value in champion_metrics.items()
        })

        mlflow.log_metrics({
            f"challenger_{key}": value
            for key, value in challenger_metrics.items()
        })

        model_info = mlflow.sklearn.log_model(
            sk_model=challenger,
            name="challenger_model",
            serialization_format="cloudpickle",
        )

        result["challenger_run_id"] = run.info.run_id

    if not promotion["promote"]:
        return result

    if not allow_promotion:
        result["status"] = "PROMOTION_DISABLED"
        return result

    current_champion = client.get_model_version_by_alias(
        name=model_name,
        alias="champion",
    )

    if str(current_champion.version) != champion.version:
        result.update({
            "status": "CHAMPION_CHANGED",
            "promote": False,
        })
        return result

    registered = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=model_name,
    )

    version = str(registered.version)

    result.update({
        "challenger_version": version,
        "registry_updated": True,
    })

    client.set_model_version_tag(
        name=model_name,
        version=version,
        key="algorithm",
        value=algorithm,
    )

    client.set_model_version_tag(
        name=model_name,
        version=version,
        key="previous_champion_version",
        value=champion.version,
    )

    client.set_model_version_tag(
        name=model_name,
        version=version,
        key="promotion_status",
        value="challenger_candidate",
    )

    if registered.status != "READY":
        result["status"] = "REGISTRATION_NOT_READY"
        return result

    current_champion = client.get_model_version_by_alias(
        name=model_name,
        alias="champion",
    )

    if str(current_champion.version) != champion.version:
        result.update({
            "status": "CHAMPION_CHANGED",
            "promote": False,
        })
        return result

    client.set_registered_model_alias(
        name=model_name,
        alias="champion",
        version=version,
    )

    result.update({
        "status": "PROMOTED",
        "alias_updated": True,
    })

    return result
