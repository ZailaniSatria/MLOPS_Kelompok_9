"""Modul evaluasi kelayakan promosi model hasil retraining."""

import math


def evaluate_promotion(
    champion_metrics,
    challenger_metrics,
    thresholds,
    *,
    tests_passed,
):
    """Menentukan keputusan promosi berdasarkan metrik evaluasi."""

    if champion_metrics is None:
        return {
            "promote": False,
            "status": "NO_CHAMPION",
            "reasons": ["Model champion belum tersedia."],
        }

    reasons = []

    required_metrics = {
        "recall": thresholds["min_recall"],
        "f1": thresholds["min_f1"],
        "pr_auc": thresholds["min_pr_auc"],
    }

    for metrics in (champion_metrics, challenger_metrics):
        for metric in required_metrics:
            value = metrics.get(metric)

            if (
                value is None
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"Metrik {metric} tidak valid.")

    for metric, minimum in required_metrics.items():
        if challenger_metrics[metric] < minimum:
            reasons.append(
                f"{metric} belum memenuhi ambang minimum."
            )

    if challenger_metrics["recall"] <= champion_metrics["recall"]:
        reasons.append(
            "Recall challenger tidak meningkat."
        )

    if not tests_passed:
        reasons.append("Pengujian pipeline belum lulus.")

    return {
        "promote": not reasons,
        "status": "PROMOTE" if not reasons else "RETAIN",
        "reasons": reasons,
    }