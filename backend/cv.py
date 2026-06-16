from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold

from backend.config import PREDICTION_FEATURES, XGB_MODEL_PARAMS
from backend.pipeline import build_xgb_training_pipeline


@dataclass(frozen=True)
class CrossValidationResult:
    fold_metrics: list[dict]

    @property
    def summary(self) -> dict:
        metrics_df = pd.DataFrame(self.fold_metrics)
        if metrics_df.empty:
            return {}
        return {
            "rmse_price_mean": float(metrics_df["rmse_price"].mean()),
            "rmse_price_std": float(metrics_df["rmse_price"].std(ddof=0)),
            "r2_price_mean": float(metrics_df["r2_price"].mean()),
            "r2_price_std": float(metrics_df["r2_price"].std(ddof=0)),
            "rmse_log_mean": float(metrics_df["rmse_log"].mean()),
            "rmse_log_std": float(metrics_df["rmse_log"].std(ddof=0)),
        }


def cross_validate_xgb(
    train_df: pd.DataFrame,
    target_column: str = "SalePrice",
    n_splits: int = 5,
    random_state: int = 42,
    model_params: dict | None = None,
) -> CrossValidationResult:
    if target_column not in train_df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")

    params = dict(XGB_MODEL_PARAMS if model_params is None else model_params)
    params.setdefault("n_jobs", -1)

    X = train_df.drop(columns=[target_column])
    y = np.log1p(train_df[target_column].to_numpy())

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_metrics: list[dict] = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
        X_train_raw = X.iloc[train_idx].copy()
        X_val_raw = X.iloc[val_idx].copy()
        y_train = y[train_idx]
        y_val = y[val_idx]

        pipeline = build_xgb_training_pipeline(params)
        pipeline.fit(X_train_raw, y_train)

        pred_log = pipeline.predict(X_val_raw)
        pred_price = np.expm1(pred_log)
        actual_price = np.expm1(y_val)

        fold_metrics.append(
            {
                "fold": fold,
                "rmse_price": float(np.sqrt(mean_squared_error(actual_price, pred_price))),
                "r2_price": float(r2_score(actual_price, pred_price)),
                "rmse_log": float(np.sqrt(mean_squared_error(y_val, pred_log))),
                "feature_count": int(len(PREDICTION_FEATURES)),
                "params": params,
            }
        )

    return CrossValidationResult(fold_metrics=fold_metrics)
