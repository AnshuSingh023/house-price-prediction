from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap

from backend.features import build_model_input_frame


PROPERTY_SEGMENTS = (
    (160000, "Budget"),
    (260000, "Mid-Range"),
    (400000, "Premium"),
)


@dataclass(frozen=True)
class ValidationResult:
    errors: list[str]
    warnings: list[str]

    @property
    def is_valid(self) -> bool:
        return not self.errors


def property_segment(price: float) -> str:
    for threshold, label in PROPERTY_SEGMENTS:
        if price <= threshold:
            return label
    return "Luxury"


def validate_prediction_inputs(
    *,
    overall_qual: int,
    garage_cars: int,
    total_sf: float,
    total_bath: float,
    house_age: int,
    pool_area: float,
) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []

    if total_sf < 550 and garage_cars > 2:
        errors.append("Garage capacity is too large for the selected square footage.")

    max_reasonable_baths = max(2, int(total_sf // 350) + 2)
    if total_bath > max_reasonable_baths:
        errors.append(
            f"Total bathrooms look unrealistic for {int(total_sf):,} square feet."
        )

    max_reasonable_garage = max(1, int(total_sf // 450) + 1)
    if garage_cars > max_reasonable_garage:
        errors.append(
            f"Garage capacity looks unrealistic for {int(total_sf):,} square feet."
        )

    if total_sf < 800 and overall_qual >= 9:
        warnings.append(
            "Very high quality paired with a compact home can be rare in this dataset."
        )

    if house_age > 100 and overall_qual >= 9:
        warnings.append(
            "A very old home with top-tier quality may indicate a heavily renovated property."
        )

    if pool_area > 0 and total_sf < 900:
        warnings.append(
            "A pool on a smaller home profile may produce a less typical market comparison."
        )

    return ValidationResult(errors=errors, warnings=warnings)


def compute_residual_profile(
    model,
    raw_df: pd.DataFrame,
    neighborhood_map: dict,
) -> dict:
    features = build_model_input_frame(
        raw_df.drop(columns=["SalePrice"], errors="ignore"),
        neighborhood_map,
    )
    actual = raw_df["SalePrice"].to_numpy(dtype=float)
    predicted = np.expm1(model.predict(features))
    residuals = actual - predicted
    absolute_errors = np.abs(residuals)

    return {
        "residuals": residuals,
        "rmse": float(np.sqrt(np.mean(residuals**2))),
        "mae": float(np.mean(absolute_errors)),
        "median_abs_error": float(np.median(absolute_errors)),
        "coverage_interval": (
            float(np.quantile(residuals, 0.10)),
            float(np.quantile(residuals, 0.90)),
        ),
    }


def confidence_range_from_residuals(predicted_price: float, residual_profile: dict) -> tuple[float, float]:
    low_shift, high_shift = residual_profile["coverage_interval"]
    lower = max(0.0, predicted_price + low_shift)
    upper = max(lower, predicted_price + high_shift)
    return lower, upper


def build_shap_explainer(model):
    return shap.TreeExplainer(model)


def explain_prediction(explainer, feature_frame: pd.DataFrame) -> dict:
    explanation = explainer(feature_frame)
    shap_values = np.asarray(explanation.values)[0]
    base_value = float(np.asarray(explanation.base_values).reshape(-1)[0])

    contribution_df = pd.DataFrame(
        {
            "feature": feature_frame.columns,
            "value": feature_frame.iloc[0].values,
            "impact": shap_values,
            "abs_impact": np.abs(shap_values),
        }
    ).sort_values("abs_impact", ascending=False)

    positive = contribution_df[contribution_df["impact"] > 0].copy()
    negative = contribution_df[contribution_df["impact"] < 0].copy()

    return {
        "base_value": base_value,
        "contributions": contribution_df,
        "positive": positive,
        "negative": negative,
    }

