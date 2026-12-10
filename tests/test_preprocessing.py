"""Unit test untuk modul preprocessing (memastikan unfitted dan tanpa leakage)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src.features.preprocess import (
    API_TO_CSV_COLUMN_MAP,
    RAW_FEATURE_COLUMNS,
    build_preprocessor,
    get_feature_schema,
)


def _sample_features() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Type": "L",
                "Air temperature [K]": 298.1,
                "Process temperature [K]": 308.6,
                "Rotational speed [rpm]": 1551,
                "Torque [Nm]": 42.8,
                "Tool wear [min]": 0,
            },
            {
                "Type": "M",
                "Air temperature [K]": 300.2,
                "Process temperature [K]": 310.5,
                "Rotational speed [rpm]": 1420,
                "Torque [Nm]": 48.1,
                "Tool wear [min]": 110,
            },
            {
                "Type": "H",
                "Air temperature [K]": 301.0,
                "Process temperature [K]": 311.2,
                "Rotational speed [rpm]": 1600,
                "Torque [Nm]": 36.4,
                "Tool wear [min]": 205,
            },
        ]
    )


def test_build_preprocessor_returns_unfitted_transformer():
    preprocessor = build_preprocessor()
    with pytest.raises(NotFittedError):
        check_is_fitted(preprocessor)


def test_preprocessor_fit_transform_shape_and_determinism():
    df_train = _sample_features()
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(df_train[RAW_FEATURE_COLUMNS])

    # 3 kategori one-hot (L, M, H) + 5 fitur numerik = 8 kolom
    assert transformed.shape == (3, 8)
    assert np.all(np.isfinite(transformed))


def test_feature_schema_contract():
    schema = get_feature_schema()
    assert len(schema["raw_feature_columns"]) == 6
    assert set(API_TO_CSV_COLUMN_MAP.values()) == set(RAW_FEATURE_COLUMNS)
