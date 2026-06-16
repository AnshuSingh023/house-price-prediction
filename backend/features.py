from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from backend.config import PREDICTION_FEATURES, PRICE_BUCKETS
from backend.validation import ensure_required_columns


ENGINEERED_FEATURES = [
    "TotalSF",
    "TotalBath",
    "HouseAge",
    "RemodAge",
    "Qual_Area",
    "GarageScore",
    "TotalPorchSF",
    "BsmtRatio",
]


def price_category(price: float) -> str:
    for threshold, label in PRICE_BUCKETS:
        if price <= threshold:
            return label
    return "Luxury"


def build_neighborhood_frequency_map(df: pd.DataFrame) -> dict:
    ensure_required_columns(df.columns, ["Neighborhood"])
    return df["Neighborhood"].value_counts().to_dict()


def _maybe_add_series(df: pd.DataFrame, column: str, values: pd.Series) -> None:
    if column not in df.columns:
        df[column] = values


def add_engineered_house_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    if {"TotalBsmtSF", "1stFlrSF", "2ndFlrSF"}.issubset(result.columns):
        _maybe_add_series(
            result,
            "TotalSF",
            result["TotalBsmtSF"] + result["1stFlrSF"] + result["2ndFlrSF"],
        )

    if {"FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath"}.issubset(
        result.columns
    ):
        _maybe_add_series(
            result,
            "TotalBath",
            result["FullBath"]
            + 0.5 * result["HalfBath"]
            + result["BsmtFullBath"]
            + 0.5 * result["BsmtHalfBath"],
        )

    if {"YrSold", "YearBuilt"}.issubset(result.columns):
        _maybe_add_series(result, "HouseAge", result["YrSold"] - result["YearBuilt"])

    if {"YrSold", "YearRemodAdd"}.issubset(result.columns):
        _maybe_add_series(
            result, "RemodAge", result["YrSold"] - result["YearRemodAdd"]
        )

    if {"OverallQual", "GrLivArea"}.issubset(result.columns):
        _maybe_add_series(
            result, "Qual_Area", result["OverallQual"] * result["GrLivArea"]
        )

    if {"GarageCars", "GarageArea"}.issubset(result.columns):
        _maybe_add_series(
            result, "GarageScore", result["GarageCars"] * result["GarageArea"]
        )

    if {
        "OpenPorchSF",
        "EnclosedPorch",
        "3SsnPorch",
        "ScreenPorch",
    }.issubset(result.columns):
        _maybe_add_series(
            result,
            "TotalPorchSF",
            result["OpenPorchSF"]
            + result["EnclosedPorch"]
            + result["3SsnPorch"]
            + result["ScreenPorch"],
        )

    if {"BsmtFinSF1", "TotalBsmtSF"}.issubset(result.columns):
        _maybe_add_series(
            result, "BsmtRatio", result["BsmtFinSF1"] / (result["TotalBsmtSF"] + 1)
        )

    return result


def encode_neighborhood_frequency(
    df: pd.DataFrame, neighborhood_map: dict | None = None
) -> pd.DataFrame:
    result = df.copy()
    ensure_required_columns(result.columns, ["Neighborhood"])

    if neighborhood_map is None:
        if pd.api.types.is_numeric_dtype(result["Neighborhood"]):
            return result
        neighborhood_map = build_neighborhood_frequency_map(result)

    if pd.api.types.is_numeric_dtype(result["Neighborhood"]):
        return result

    result["Neighborhood"] = result["Neighborhood"].map(neighborhood_map).fillna(0)
    return result


def build_model_input_frame(
    df: pd.DataFrame, neighborhood_map: dict | None = None
) -> pd.DataFrame:
    result = add_engineered_house_features(df)
    result = encode_neighborhood_frequency(result, neighborhood_map)

    ensure_required_columns(result.columns, PREDICTION_FEATURES)
    return result.loc[:, PREDICTION_FEATURES].copy()


@dataclass
class HousePricePreprocessor(BaseEstimator, TransformerMixin):
    neighborhood_map_: dict | None = None

    def fit(self, X: pd.DataFrame, y=None):  # noqa: D401
        frame = pd.DataFrame(X).copy()
        self.neighborhood_map_ = build_neighborhood_frequency_map(frame)
        return self

    def transform(self, X: pd.DataFrame):
        frame = pd.DataFrame(X).copy()
        return build_model_input_frame(frame, self.neighborhood_map_)


def prepare_prediction_row(
    neighborhood: str,
    overall_qual: int,
    garage_cars: int,
    total_sf: float,
    total_bath: float,
    house_age: int,
    pool_area: float,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Neighborhood": [neighborhood],
            "OverallQual": [overall_qual],
            "GarageCars": [garage_cars],
            "TotalSF": [total_sf],
            "TotalBath": [total_bath],
            "HouseAge": [house_age],
            "PoolArea": [pool_area],
        }
    )
