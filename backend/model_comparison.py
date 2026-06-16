from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from backend.config import PREDICTION_FEATURES, XGB_MODEL_PARAMS
from backend.features import HousePricePreprocessor


def build_model_comparison_cv(raw_df: pd.DataFrame, n_splits: int = 5) -> dict[str, pd.DataFrame]:
    pipelines = {
        "Linear Regression": Pipeline(
            [
                ("preprocess", HousePricePreprocessor()),
                ("model", LinearRegression()),
            ]
        ),
        "Ridge": Pipeline(
            [
                ("preprocess", HousePricePreprocessor()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "Lasso": Pipeline(
            [
                ("preprocess", HousePricePreprocessor()),
                ("model", Lasso(alpha=0.001, max_iter=10000)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocess", HousePricePreprocessor()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("preprocess", HousePricePreprocessor()),
                (
                    "model",
                    XGBRegressor(
                        **{
                            **XGB_MODEL_PARAMS,
                            "random_state": 42,
                            "n_jobs": -1,
                        }
                    ),
                ),
            ]
        ),
    }

    comparison_results: dict[str, pd.DataFrame] = {}
    X = raw_df.drop(columns=["SalePrice"])
    y_log = np.log1p(raw_df["SalePrice"].to_numpy())

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    for name, pipeline in pipelines.items():
        fold_metrics = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
            X_train = X.iloc[train_idx].copy()
            X_val = X.iloc[val_idx].copy()
            y_train = y_log[train_idx]
            y_val = y_log[val_idx]

            pipeline.fit(X_train, y_train)
            pred_log = pipeline.predict(X_val)
            pred_price = np.expm1(pred_log)
            actual_price = np.expm1(y_val)

            fold_metrics.append(
                {
                    "Fold": fold,
                    "R2": float(r2_score(actual_price, pred_price)),
                    "MAE": float(mean_absolute_error(actual_price, pred_price)),
                    "RMSE": float(np.sqrt(mean_squared_error(actual_price, pred_price))),
                }
            )

        comparison_results[name] = pd.DataFrame(fold_metrics)

    return comparison_results


def summarize_model_comparison(cv_results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    summary: list[dict] = []
    for name, fold_df in cv_results.items():
        summary.append(
            {
                "Model": name,
                "R2 Mean": float(fold_df["R2"].mean()),
                "R2 Variance": float(fold_df["R2"].var(ddof=0)),
                "MAE Mean": float(fold_df["MAE"].mean()),
                "MAE Variance": float(fold_df["MAE"].var(ddof=0)),
                "RMSE Mean": float(fold_df["RMSE"].mean()),
                "RMSE Variance": float(fold_df["RMSE"].var(ddof=0)),
            }
        )
    return pd.DataFrame(summary).sort_values("RMSE Mean")
