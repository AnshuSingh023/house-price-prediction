from __future__ import annotations

import numpy as np
import pandas as pd

from backend.features import (
    build_model_input_frame,
    price_category,
    prepare_prediction_row,
)
from backend.validation import ensure_required_columns


def build_prediction_frame(
    neighborhood: str,
    overall_qual: int,
    garage_cars: int,
    total_sf: float,
    total_bath: float,
    house_age: int,
    pool_area: float,
    neighborhood_map: dict,
) -> pd.DataFrame:
    raw_row = prepare_prediction_row(
        neighborhood=neighborhood,
        overall_qual=overall_qual,
        garage_cars=garage_cars,
        total_sf=total_sf,
        total_bath=total_bath,
        house_age=house_age,
        pool_area=pool_area,
    )
    ensure_required_columns(raw_row.columns, ["Neighborhood"])
    return build_model_input_frame(raw_row, neighborhood_map)


def predict_house_price(
    model,
    neighborhood: str,
    overall_qual: int,
    garage_cars: int,
    total_sf: float,
    total_bath: float,
    house_age: int,
    pool_area: float,
    neighborhood_map: dict,
) -> tuple[float, str]:
    feature_frame = build_prediction_frame(
        neighborhood=neighborhood,
        overall_qual=overall_qual,
        garage_cars=garage_cars,
        total_sf=total_sf,
        total_bath=total_bath,
        house_age=house_age,
        pool_area=pool_area,
        neighborhood_map=neighborhood_map,
    )

    pred_log = model.predict(feature_frame)
    pred_price = np.expm1(pred_log)[0]
    return float(pred_price), price_category(pred_price)

