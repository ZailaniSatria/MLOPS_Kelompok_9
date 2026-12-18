"""Orkestrasi monitoring K6 menggunakan data AI4I 2020."""

import json
from pathlib import Path

import pandas as pd
import yaml

from src.monitoring.drift_report import feature_psi
from src.monitoring.evidently_report import generate_drift_report
from src.monitoring.trigger import check_trigger

ROOT_DIR = Path(__file__).resolve().parents[2]


def run_monitoring(
    reference_path,
    current_path,
    output_dir,
    *,
    psi_threshold,
    recall_drop_threshold,
):
    """Menjalankan monitoring drift dan keputusan retraining."""

    reference_path = Path(reference_path)
    current_path = Path(current_path)
    output_dir = Path(output_dir)

    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)

    psi = feature_psi(reference, current)

    decision = check_trigger(
        psi=psi,
        reference_recall=None,
        current_recall=None,
        psi_threshold=psi_threshold,
        recall_drop_threshold=recall_drop_threshold,
        reference_id=reference_path.name,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    generate_drift_report(
        reference,
        current,
        output_dir / "drift_report.html",
    )

    results = {
        "reference": reference_path.name,
        "current": current_path.name,
        "reference_rows": len(reference),
        "current_rows": len(current),
        "thresholds": {
            "psi_threshold": psi_threshold,
            "recall_drop_threshold": recall_drop_threshold,
        },
        "psi": psi,
        "decision": decision,
        "status": "PARTIAL_MONITORING",
    }

    report_path = output_dir / "monitoring_results.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=2,
            allow_nan=False,
        )

    return results


def main():
    """Menjalankan monitoring menggunakan konfigurasi proyek."""

    with (ROOT_DIR / "params.yaml").open(
        encoding="utf-8"
    ) as file:
        params = yaml.safe_load(file)

    monitoring = params["monitoring"]

    results = run_monitoring(
        reference_path=ROOT_DIR / "data/processed/train.csv",
        current_path=ROOT_DIR / "data/processed/new_batch.csv",
        output_dir=ROOT_DIR / "reports",
        psi_threshold=monitoring["psi_threshold"],
        recall_drop_threshold=monitoring[
            "recall_drop_threshold"
        ],
    )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
