from __future__ import annotations

from dataclasses import dataclass

import joblib
from xgboost import XGBRegressor

from backend.config import PRIMARY_MODEL_PATH


@dataclass(frozen=True)
class LoadedModel:
    model: XGBRegressor
    path: str


def load_xgb_model(model_path=PRIMARY_MODEL_PATH) -> LoadedModel:
    model = joblib.load(model_path)
    if not isinstance(model, XGBRegressor):
        raise TypeError(
            f"Expected XGBRegressor at {model_path}, got {type(model).__name__}"
        )
    return LoadedModel(model=model, path=str(model_path))

