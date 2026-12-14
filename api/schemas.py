"""Skema validasi request dan response API prediksi AI4I 2020."""

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.features.preprocess import (
    API_TO_CSV_COLUMN_MAP,
    RAW_FEATURE_COLUMNS,
)


class PredictionRequest(BaseModel):
    """Validasi enam fitur mentah untuk prediksi kegagalan mesin."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    type: Literal["L", "M", "H"]
    air_temperature_k: float = Field(ge=250, le=350)
    process_temperature_k: float = Field(ge=250, le=400)
    rotational_speed_rpm: int = Field(ge=0, le=10000)
    torque_nm: float = Field(ge=0, le=200)
    tool_wear_min: int = Field(ge=0, le=500)

    def to_dataframe(self) -> pd.DataFrame:
        """Mengubah input API ke skema fitur mentah model."""

        data = self.model_dump()

        mapped_data = {
            API_TO_CSV_COLUMN_MAP[key]: value
            for key, value in data.items()
        }

        return pd.DataFrame(
            [mapped_data],
            columns=RAW_FEATURE_COLUMNS,
        )


class PredictionResponse(BaseModel):
    """Skema keluaran prediksi kegagalan mesin."""

    prediction: Literal[0, 1]
    failure_probability: float = Field(ge=0, le=1)
    model_version: str