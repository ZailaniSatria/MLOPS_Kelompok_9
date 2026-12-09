"""Modul penentuan kondisi pemicu retraining model."""

from decimal import Decimal


def check_trigger(
    psi,
    reference_recall,
    current_recall,
    *,
    psi_threshold,
    recall_drop_threshold,
    reference_id,
):
    """Menentukan kebutuhan retraining berdasarkan hasil monitoring.

    Retraining dipicu apabila nilai PSI melebihi ambang batas
    atau penurunan Recall melebihi batas yang ditetapkan.
    """
    reasons = [
        f"PSI {name} > {psi_threshold}"
        for name, value in psi.items()
        if value > psi_threshold
    ]

    drop = None

    # Menghitung penurunan Recall apabila metrik tersedia.
    if reference_recall is not None and current_recall is not None:
        drop = (
            Decimal(str(reference_recall))
            - Decimal(str(current_recall))
        )

        if drop > Decimal(str(recall_drop_threshold)):
            reasons.append(f"Recall turun {drop}")

    return {
        "trigger": bool(reasons),
        "reasons": reasons,
        "reference": reference_id,
        "recall_drop": float(drop) if drop is not None else None,
        "performance_available": drop is not None,
    }