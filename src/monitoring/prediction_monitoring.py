"""Integrasi prediction log K4 dengan monitoring K6."""

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import yaml

from api.monitoring_adapter import (
    load_prediction_logs,
    prepare_drift_data,
    prepare_performance_data,
)
from src.monitoring.drift_report import feature_psi
from src.monitoring.evidently_report import generate_drift_report
from src.monitoring.performance import evaluate_performance
from src.monitoring.trigger import check_trigger


def run_prediction_monitoring(
    reference_path,
    log_path,
    output_dir,
    *,
    model_version,
    start_time,
    end_time,
    psi_threshold,
    recall_drop_threshold,
    min_failures=5,
    reference_recall=None,
):
    """Memantau prediksi berdasarkan versi model dan periode."""

    reference_path = Path(reference_path)
    log_path = Path(log_path)
    output_dir = Path(output_dir)

    start = pd.to_datetime(start_time, utc=True)
    end = pd.to_datetime(end_time, utc=True)

    if start >= end:
        raise ValueError("Periode monitoring tidak valid.")

    logs = load_prediction_logs(log_path)

    if not logs.empty:
        timestamps = pd.to_datetime(
            logs["timestamp"],
            utc=True,
            errors="raise",
        )

        logs = logs.loc[
            (logs["model_version"].astype(str) == str(model_version))
            & (timestamps >= start)
            & (timestamps < end)
        ].copy()

    results = {
        "source": "prediction_log",
        "model_version": str(model_version),
        "period": {
            "start": start.isoformat(),
            "end": end.isoformat(),
        },
        "prediction_rows": len(logs),
        "labeled_rows": 0,
        "psi": {},
        "performance": {
            "recall": None,
            "f1": None,
            "pr_auc": None,
            "reason": "label_unavailable",
        },
        "decision": None,
        "status": "NO_PREDICTION_DATA",
    }

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    html_path = output_dir / "prediction_drift_report.html"

    if not logs.empty:
        if logs["prediction_id"].duplicated().any():
            raise ValueError("Prediction ID terduplikasi.")

        reference = pd.read_csv(reference_path)
        current = prepare_drift_data(logs)

        psi = feature_psi(
            reference,
            current,
        )

        y_true, y_pred, probabilities = (
            prepare_performance_data(logs)
        )

        performance = evaluate_performance(
            y_true,
            y_pred,
            probabilities,
            min_failures=min_failures,
        )

        decision = check_trigger(
            psi=psi,
            reference_recall=reference_recall,
            current_recall=performance["recall"],
            psi_threshold=psi_threshold,
            recall_drop_threshold=recall_drop_threshold,
            reference_id=reference_path.name,
        )

        generate_drift_report(
            reference,
            current,
            html_path,
        )

        results.update({
            "reference": reference_path.name,
            "reference_rows": len(reference),
            "labeled_rows": int(
                logs["actual_label"].notna().sum()
            ),
            "psi": psi,
            "performance": performance,
            "decision": decision,
            "status": (
                "COMPLETE_MONITORING"
                if decision["performance_available"]
                else "PARTIAL_MONITORING"
            ),
        })

    else:
        html_path.unlink(missing_ok=True)

    report_path = (
        output_dir / "prediction_monitoring_results.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=2,
            allow_nan=False,
        )

    return results

def main():
    """Menjalankan prediction monitoring melalui CLI."""

    root_dir = Path(__file__).resolve().parents[2]

    parser = argparse.ArgumentParser(
        description="Monitoring prediction log K4-K6."
    )

    parser.add_argument(
        "--model-version",
        required=True,
    )

    parser.add_argument(
        "--start-time",
        required=True,
    )

    parser.add_argument(
        "--end-time",
        required=True,
    )

    parser.add_argument(
        "--reference-recall",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--min-failures",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--log-path",
        type=Path,
        default=Path(
            os.getenv(
                "PREDICTION_LOG_PATH",
                str(root_dir / "logs/predictions.jsonl"),
            )
        ),
    )

    args = parser.parse_args()

    if args.min_failures < 1:
        parser.error("Minimum kegagalan harus positif.")

    if args.reference_recall is not None and not (
        0 <= args.reference_recall <= 1
    ):
        parser.error("Reference recall harus antara 0 dan 1.")

    with (root_dir / "params.yaml").open(
        encoding="utf-8"
    ) as file:
        params = yaml.safe_load(file)

    monitoring = params["monitoring"]

    results = run_prediction_monitoring(
        reference_path=(
            root_dir / "data/processed/train.csv"
        ),
        log_path=args.log_path,
        output_dir=root_dir / "reports",
        model_version=args.model_version,
        start_time=args.start_time,
        end_time=args.end_time,
        psi_threshold=monitoring["psi_threshold"],
        recall_drop_threshold=monitoring[
            "recall_drop_threshold"
        ],
        min_failures=args.min_failures,
        reference_recall=args.reference_recall,
    )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
