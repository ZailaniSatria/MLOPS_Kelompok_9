"""Modul evaluasi performa model klasifikasi kegagalan mesin."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
)


def evaluate_performance(
    y_true,
    y_pred,
    probabilities,
    *,
    min_failures,
):
    """Menghitung Recall, F1-score, dan PR-AUC kelas kegagalan.

    Evaluasi dilakukan apabila label aktual tersedia
    dan jumlah kasus kegagalan memenuhi batas minimum.
    PR-AUC dihitung menggunakan average precision.
    """
    unavailable = {
        "recall": None,
        "f1": None,
        "pr_auc": None,
    }

    if y_true is None:
        return dict(unavailable, reason="label_unavailable")

    y = np.asarray(y_true)

    if (
        min_failures < 1
        or y.ndim != 1
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError(
            "Label aktual atau batas minimum kegagalan tidak valid."
        )

    # Memeriksa kecukupan representasi kedua kelas.
    if np.sum(y == 1) < min_failures or not np.any(y == 0):
        return dict(unavailable, reason="insufficient_classes")

    pred = np.asarray(y_pred)
    prob = np.asarray(probabilities, dtype=float)

    # Validasi prediksi dan probabilitas.
    if (
        pred.shape != y.shape
        or prob.shape != y.shape
        or not np.isin(pred, [0, 1]).all()
        or not np.isfinite(prob).all()
        or np.any((prob < 0) | (prob > 1))
    ):
        raise ValueError("Prediksi atau probabilitas tidak valid.")

    return {
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "pr_auc": float(average_precision_score(y, prob)),
        "reason": None,
    }