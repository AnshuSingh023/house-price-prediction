from __future__ import annotations

from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from backend.config import XGB_MODEL_PARAMS
from backend.features import HousePricePreprocessor


def build_xgb_training_pipeline(model_params: dict | None = None) -> Pipeline:
    params = dict(XGB_MODEL_PARAMS if model_params is None else model_params)
    params.setdefault("n_jobs", -1)

    return Pipeline(
        steps=[
            ("preprocess", HousePricePreprocessor()),
            ("model", XGBRegressor(**params)),
        ]
    )

