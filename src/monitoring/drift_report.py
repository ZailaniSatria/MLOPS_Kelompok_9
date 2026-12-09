"""Modul pengukuran data drift menggunakan Population Stability Index."""

import numpy as np
import pandas as pd

FEATURES = (
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)


def calculate_psi(
    reference,
    current,
    *,
    categorical=False,
    bins=10,
    epsilon=1e-6,
):
    """Menghitung PSI antara data referensi dan data aktual.

    Interval numerik dibentuk berdasarkan distribusi data
    referensi. Nilai kosong dan kategori tidak dikenal
    dihitung secara terpisah.
    """
    ref = pd.Series(reference)
    cur = pd.Series(current)

    if ref.empty or cur.empty:
        raise ValueError("Data referensi dan aktual tidak boleh kosong.")

    if categorical:

        def counts(series):
            categories = ("L", "M", "H")

            return np.array(
                [series.eq(k).sum() for k in categories]
                + [
                    (series.notna() & ~series.isin(categories)).sum(),
                    series.isna().sum(),
                ],
                dtype=float,
            )

    else:
        ref = pd.to_numeric(ref, errors="raise")
        cur = pd.to_numeric(cur, errors="raise")

        valid = ref.dropna().to_numpy(dtype=float)

        if not len(valid) or not np.isfinite(valid).all():
            raise ValueError("Data referensi numerik tidak valid.")

        edges = np.unique(
            np.quantile(valid, np.linspace(0, 1, bins + 1))
        )

        # Mempertahankan batas pada distribusi konstan.
        if len(edges) == 1:
            edges = np.r_[edges, np.nextafter(edges[0], np.inf)]

        edges = np.r_[-np.inf, edges, np.inf]

        def counts(series):
            values = series.dropna().to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError("Data numerik harus bernilai hingga.")

            return np.r_[
                np.histogram(values, bins=edges)[0],
                series.isna().sum(),
            ]

    p = counts(ref) / len(ref)
    q = counts(cur) / len(cur)

    # Menghindari pembagian dengan nol melalui smoothing.
    p = np.maximum(p, epsilon)
    q = np.maximum(q, epsilon)

    p = p / p.sum()
    q = q / q.sum()

    return float(np.sum((q - p) * np.log(q / p)))


def feature_psi(reference, current):
    """Menghitung nilai PSI untuk setiap fitur prediktor."""
    return {
        name: calculate_psi(
            reference[name],
            current[name],
            categorical=name == "Type",
        )
        for name in FEATURES
    }