import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from backend.config import PREDICTION_FEATURES, XGB_MODEL_PARAMS
from backend.data import load_processed_train_data, load_raw_train_data
from backend.features import (
    HousePricePreprocessor,
    build_neighborhood_frequency_map,
    price_category,
)
from backend.insights import (
    build_shap_explainer,
    compute_residual_profile,
    confidence_range_from_residuals,
    explain_prediction,
    property_segment,
    validate_prediction_inputs,
)
from backend.model_loader import load_xgb_model
from backend.prediction import build_prediction_frame, predict_house_price
from backend.reporting import generate_valuation_report_pdf


st.set_page_config(
    page_title="EstateIQ | House Price Platform",
    page_icon="H",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_model():
    return load_xgb_model().model


@st.cache_data
def get_processed_data():
    return load_processed_train_data()


@st.cache_data
def get_raw_data():
    return load_raw_train_data()


@st.cache_resource
def get_shap_explainer():
    return build_shap_explainer(get_model())


@st.cache_data
def get_residual_profile():
    raw_df = get_raw_data()
    neighborhood_map = build_neighborhood_frequency_map(raw_df)
    return compute_residual_profile(get_model(), raw_df, neighborhood_map)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg: #f5f1ea;
            --surface: rgba(255, 255, 255, 0.78);
            --surface-strong: #ffffff;
            --border: rgba(32, 46, 37, 0.10);
            --text: #1b281f;
            --muted: #5f6f63;
            --accent: #275d4d;
            --accent-2: #c98e46;
            --shadow: 0 18px 40px rgba(36, 49, 42, 0.08);
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(201, 142, 70, 0.18), transparent 28%),
                radial-gradient(circle at top right, rgba(39, 93, 77, 0.14), transparent 25%),
                linear-gradient(180deg, #f7f3ec 0%, #f2ede5 100%);
            color: var(--text);
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #15261f 0%, #1d342b 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.06);
        }

        [data-testid="stSidebar"] * {
            color: #f6f2e9;
        }

        .block-container {
            padding-top: 2.6rem;
            padding-bottom: 3.2rem;
            max-width: 1280px;
        }

        h1, h2, h3 {
            color: var(--text);
            letter-spacing: -0.02em;
        }

        .hero {
            padding: 2.4rem 2rem;
            border-radius: 28px;
            background: linear-gradient(135deg, rgba(21, 38, 31, 0.96), rgba(39, 93, 77, 0.88));
            box-shadow: var(--shadow);
            color: #f8f5ef;
            margin-bottom: 1.6rem;
            overflow: hidden;
        }

        .hero-kicker {
            text-transform: uppercase;
            font-size: 0.76rem;
            letter-spacing: 0.16em;
            opacity: 0.72;
            margin-bottom: 0.8rem;
        }

        .hero h1 {
            color: #fffdf9;
            font-size: 2.7rem;
            line-height: 1.05;
            margin-bottom: 0.5rem;
        }

        .hero p {
            color: rgba(248, 245, 239, 0.86);
            font-size: 1rem;
            margin-bottom: 0;
            max-width: 60rem;
        }

        .panel {
            background: var(--surface);
            backdrop-filter: blur(10px);
            border: 1px solid var(--border);
            border-radius: 24px;
            padding: 1.5rem 1.5rem 1.25rem;
            box-shadow: var(--shadow);
            margin-bottom: 1.4rem;
        }

        .panel-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: var(--text);
            margin-bottom: 0.2rem;
        }

        .panel-subtitle {
            color: var(--muted);
            font-size: 0.95rem;
            margin-bottom: 1rem;
        }

        .stat-card {
            background: linear-gradient(180deg, rgba(255,255,255,0.92), rgba(249,246,240,0.84));
            border: 1px solid var(--border);
            border-radius: 22px;
            padding: 1.15rem 1.2rem;
            box-shadow: var(--shadow);
            min-height: 140px;
            margin-bottom: 0.6rem;
        }

        .stat-label {
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.12em;
            font-size: 0.72rem;
            margin-bottom: 0.55rem;
        }

        .stat-value {
            color: var(--text);
            font-size: 1.9rem;
            font-weight: 700;
            line-height: 1.05;
            margin-bottom: 0.4rem;
        }

        .stat-footnote {
            color: var(--muted);
            font-size: 0.88rem;
        }

        .info-strip {
            display: flex;
            gap: 1rem;
            flex-wrap: wrap;
            margin-top: 1.15rem;
        }

        .pill {
            padding: 0.55rem 0.8rem;
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 999px;
            color: #fffaf2;
            font-size: 0.9rem;
        }

        .section-label {
            font-size: 0.78rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: var(--accent);
            margin-bottom: 0.25rem;
            font-weight: 700;
        }

        div[data-testid="stMetric"] {
            background: transparent;
            border: none;
            padding: 0;
        }

        div[data-testid="stMetricLabel"] {
            color: var(--muted);
        }

        div[data-testid="stMetricValue"] {
            color: var(--text);
        }

        .stButton > button {
            width: 100%;
            border: 0;
            border-radius: 14px;
            padding: 0.85rem 1rem;
            background: linear-gradient(135deg, var(--accent), #1d7a60);
            color: #fff;
            font-weight: 700;
            box-shadow: 0 10px 22px rgba(39, 93, 77, 0.24);
        }

        .stSelectbox label, .stNumberInput label, .stSlider label, .stRadio label {
            color: var(--text);
            font-weight: 600;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.75rem;
        }

        .stTabs [data-baseweb="tab"] {
            background: rgba(255, 255, 255, 0.62);
            border-radius: 14px;
            padding: 0.4rem 0.95rem;
            border: 1px solid var(--border);
        }

        .stTabs [aria-selected="true"] {
            background: #ffffff;
            color: var(--accent);
        }

        .stDataFrame, .stPlotlyChart {
            border-radius: 18px;
            overflow: hidden;
        }

        /* Workflow block styling (responsive, simple and professional) */
        .workflow {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 0.6rem;
            padding: 0.6rem 0.2rem;
        }

        .workflow-step {
            background: var(--surface-strong);
            border: 1px solid var(--border);
            color: var(--text);
            padding: 0.8rem 1.1rem;
            border-radius: 12px;
            min-width: 260px;
            text-align: center;
            box-shadow: 0 8px 18px rgba(36,49,42,0.05);
            font-weight: 600;
        }

        .workflow-arrow {
            color: var(--muted);
            font-size: 1.2rem;
            line-height: 1;
        }

        @media (max-width: 640px) {
            .workflow-step { min-width: 180px; padding: 0.65rem 0.85rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, description: str, pills: list[str]) -> None:
    pills_markup = "".join(f"<div class='pill'>{pill}</div>" for pill in pills)
    st.markdown(
        f"""
        <section class="hero">
            <div class="hero-kicker">Real Estate Intelligence Platform</div>
            <h1>{title}</h1>
            <p>{description}</p>
            <div class="info-strip">{pills_markup}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def open_panel(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="panel">
            <div class="panel-title">{title}</div>
            <div class="panel-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def close_panel() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def stat_card(label: str, value: str, footnote: str) -> None:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-footnote">{footnote}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_currency(value: float) -> str:
    return f"${value:,.0f}"


@st.cache_data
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


@st.cache_data
def get_cached_model_comparison(n_splits: int = 5) -> dict[str, pd.DataFrame]:
    """Compute and cache cross-validation comparison results once.

    This helper reads the cached raw data (via `get_raw_data`) and delegates
    to `build_model_comparison_cv`. By referencing `get_raw_data()` (also
    cached) we avoid passing large DataFrame objects directly into the
    cache key each time the page renders.
    """
    raw_df = get_raw_data()
    return build_model_comparison_cv(raw_df, n_splits=n_splits)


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


def format_shap_impact(value: float) -> str:
    return f"{value:+.4f}"


@st.cache_data
def build_neighborhood_stats(raw_df: pd.DataFrame) -> pd.DataFrame:
    stats = (
        raw_df.groupby("Neighborhood")["SalePrice"]
        .agg(
            AveragePrice="mean",
            MedianPrice="median",
            MinimumPrice="min",
            MaximumPrice="max",
            HouseCount="count",
        )
        .reset_index()
    )
    stats["Category"] = stats["AveragePrice"].apply(price_category)
    stats["AreaRank"] = (
        stats["AveragePrice"].rank(method="dense", ascending=False).astype(int)
    )
    return stats


def build_range_distribution(frame: pd.DataFrame) -> pd.Series:
    bins = [0, 100000, 200000, 300000, 400000, float("inf")]
    labels = ["0-100k", "100-200k", "200-300k", "300-400k", "400k+"]
    return pd.cut(frame["SalePrice"], bins=bins, labels=labels).value_counts().sort_index()


def render_price_prediction_page(
    model,
    raw_df: pd.DataFrame,
    neighborhood_map: dict,
) -> None:
    render_hero(
        "Price Prediction",
        "Estimate residential property value through a focused pricing interface designed for confident, high-clarity decision making.",
        [
            f"{raw_df['Neighborhood'].nunique()} tracked areas",
            f"{len(raw_df):,} historical sales",
            "XGBoost pricing engine",
        ],
    )

    overall_avg = raw_df["SalePrice"].mean()
    overall_median = raw_df["SalePrice"].median()
    premium_share = (raw_df["SalePrice"] > 300000).mean() * 100
    residual_profile = get_residual_profile()
    explainer = get_shap_explainer()

    metric_cols = st.columns(3)
    with metric_cols[0]:
        stat_card("Market Average", format_currency(overall_avg), "Across all historical sales in the dataset")
    with metric_cols[1]:
        stat_card("Median Sale Price", format_currency(overall_median), "Useful for reducing outlier impact")
    with metric_cols[2]:
        stat_card("Premium Stock", f"{premium_share:.1f}%", "Homes priced above $300k")

    form_col, details_col = st.columns([1.08, 0.92], gap="large")

    with form_col:
        open_panel(
            "Property Inputs",
            "Enter the core structural attributes used by the current production model.",
        )

        neighborhood = st.selectbox(
            "Neighborhood",
            sorted(raw_df["Neighborhood"].unique()),
        )
        overall_qual = st.slider("Overall Quality", 1, 10, 5)
        garage_cars = st.slider("Garage Capacity", 0, 5, 2)
        total_sf = st.number_input(
            "Total Square Feet",
            min_value=300,
            max_value=6000,
            value=1500,
            step=50,
        )
        total_bath = st.number_input(
            "Total Bathrooms",
            min_value=1,
            max_value=10,
            value=2,
            step=1,
        )
        house_age = st.slider("House Age", min_value=0, max_value=150, value=20)
        pool_option = st.selectbox("Swimming Pool", ["No", "Yes"])
        pool_area = 500 if pool_option == "Yes" else 0

        predict_clicked = st.button("Generate Price Estimate")
        close_panel()

    with details_col:
        open_panel(
            "Advisory Snapshot",
            "A compact summary of the listing assumptions and the pricing band the model uses internally.",
        )
        selected_area = raw_df[raw_df["Neighborhood"] == neighborhood]
        st.markdown("<div class='section-label'>Selected Area Context</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Area Average", format_currency(selected_area["SalePrice"].mean()))
            st.metric("Area Median", format_currency(selected_area["SalePrice"].median()))
        with c2:
            st.metric("Listings Seen", f"{len(selected_area):,}")
            st.metric(
                "Typical Price Band",
                selected_area["SalePrice"].apply(price_category).mode().iloc[0],
            )
        st.markdown("<div class='section-label'>Model Inputs</div>", unsafe_allow_html=True)
        st.dataframe(
            pd.DataFrame(
                {
                    "Feature": [
                        "Neighborhood",
                        "Overall Quality",
                        "Garage Capacity",
                        "Total Square Feet",
                        "Total Bathrooms",
                        "House Age",
                        "Pool Area",
                    ],
                    "Value": [
                        neighborhood,
                        overall_qual,
                        garage_cars,
                        total_sf,
                        total_bath,
                        house_age,
                        pool_area,
                    ],
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        close_panel()

    if predict_clicked:
        validation = validate_prediction_inputs(
            overall_qual=overall_qual,
            garage_cars=garage_cars,
            total_sf=total_sf,
            total_bath=total_bath,
            house_age=house_age,
            pool_area=pool_area,
        )

        for warning in validation.warnings:
            st.warning(warning)

        if not validation.is_valid:
            for error in validation.errors:
                st.error(error)
            return

        pred_price, category = predict_house_price(
            model=model,
            neighborhood=neighborhood,
            overall_qual=overall_qual,
            garage_cars=garage_cars,
            total_sf=total_sf,
            total_bath=total_bath,
            house_age=house_age,
            pool_area=pool_area,
            neighborhood_map=neighborhood_map,
        )
        property_band = property_segment(pred_price)
        confidence_low, confidence_high = confidence_range_from_residuals(
            pred_price, residual_profile
        )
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
        shap_result = explain_prediction(explainer, feature_frame)
        shap_plot_df = shap_result["contributions"].copy()
        shap_plot_df["direction"] = shap_plot_df["impact"].apply(
            lambda value: "Positive" if value >= 0 else "Negative"
        )
        positive_df = shap_result["positive"].head(5).copy()
        negative_df = shap_result["negative"].head(5).copy()
        report_positive_df = positive_df.copy()
        report_negative_df = negative_df.copy()
        positive_df["impact"] = positive_df["impact"].map(format_shap_impact)
        negative_df["impact"] = negative_df["impact"].map(format_shap_impact)
        report_bytes = generate_valuation_report_pdf(
            input_values={
                "Neighborhood": neighborhood,
                "Overall Quality": overall_qual,
                "Garage Capacity": garage_cars,
                "Total Square Feet": total_sf,
                "Total Bathrooms": total_bath,
                "House Age": house_age,
                "Pool Area": pool_area,
            },
            predicted_price=pred_price,
            property_category=property_band,
            confidence_range=(confidence_low, confidence_high),
            shap_positive=report_positive_df,
            shap_negative=report_negative_df,
        )

        result_cols = st.columns([1.2, 0.8], gap="large")
        with result_cols[0]:
            open_panel(
                "Price Estimate",
                "Prediction behavior is unchanged; this is the same backend model shown through a better presentation layer.",
            )
            stat_card("Predicted Value", format_currency(pred_price), "Estimated listing value from the production model")
            close_panel()
        with result_cols[1]:
            open_panel(
                "Property Category",
                "Categorization for the listing preview card using the new real-estate segment labels.",
            )
            stat_card("Category", property_band, "Budget, Mid-Range, Premium, or Luxury")
            close_panel()

        confidence_cols = st.columns(3, gap="large")
        with confidence_cols[0]:
            stat_card(
                "Confidence Range",
                f"{format_currency(confidence_low)} - {format_currency(confidence_high)}",
                "80% residual-based range from historical model error",
            )
        with confidence_cols[1]:
            stat_card(
                "Median Error",
                format_currency(residual_profile["median_abs_error"]),
                "Historical median absolute error",
            )
        with confidence_cols[2]:
            stat_card(
                "Existing Price Band",
                category,
                "Legacy label retained from the original app logic",
            )

        download_col, _ = st.columns([0.42, 0.58], gap="large")
        with download_col:
            st.download_button(
                "Download Valuation Report",
                data=report_bytes,
                file_name="estateiq_valuation_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        explain_col, summary_col = st.columns([1.2, 0.8], gap="large")
        with explain_col:
            open_panel(
                "SHAP Feature Impact",
                "Feature-level contributions from the live XGBoost prediction for the current property.",
            )
            fig = px.bar(
                shap_plot_df.sort_values("impact"),
                x="impact",
                y="feature",
                orientation="h",
                color="direction",
                color_discrete_map={"Positive": "#2f7d5c", "Negative": "#bf5a4b"},
                hover_data={"value": True, "abs_impact": ":.4f"},
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, l=10, r=10, b=10),
                legend_title_text="Impact",
                xaxis_title="SHAP impact on model output",
                yaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)
            close_panel()

        with summary_col:
            open_panel(
                "Explainability Summary",
                "The strongest positive and negative drivers for the current estimate.",
            )
            st.markdown("<div class='section-label'>Positive Contributors</div>", unsafe_allow_html=True)
            if positive_df.empty:
                st.caption("No positive contributors surfaced for this prediction.")
            else:
                st.dataframe(
                    positive_df[["feature", "value", "impact"]],
                    use_container_width=True,
                    hide_index=True,
                )

            st.markdown("<div class='section-label'>Negative Contributors</div>", unsafe_allow_html=True)
            if negative_df.empty:
                st.caption("No negative contributors surfaced for this prediction.")
            else:
                st.dataframe(
                    negative_df[["feature", "value", "impact"]],
                    use_container_width=True,
                    hide_index=True,
                )
            close_panel()


def render_area_analytics_page(
    raw_df: pd.DataFrame,
    neighborhood_stats: pd.DataFrame,
) -> None:
    render_hero(
        "Area Analytics",
        "Review neighborhood pricing performance, rankings, and side-by-side area comparisons using the existing housing dataset.",
        [
            f"{neighborhood_stats['Neighborhood'].nunique()} neighborhoods",
            f"{len(raw_df):,} property records",
            "Interactive comparisons",
        ],
    )

    ranked_stats = neighborhood_stats.sort_values("AreaRank").copy()
    selected_neighborhood = st.selectbox(
        "Neighborhood Focus",
        ranked_stats["Neighborhood"].tolist(),
        key="area_focus",
    )

    selected = neighborhood_stats[
        neighborhood_stats["Neighborhood"] == selected_neighborhood
    ].iloc[0]

    top_cols = st.columns(5)
    with top_cols[0]:
        stat_card("Average Price", format_currency(selected["AveragePrice"]), selected_neighborhood)
    with top_cols[1]:
        stat_card("Maximum Price", format_currency(selected["MaximumPrice"]), "Highest sale in this neighborhood")
    with top_cols[2]:
        stat_card("Minimum Price", format_currency(selected["MinimumPrice"]), "Lowest sale in this neighborhood")
    with top_cols[3]:
        stat_card("Properties", f"{int(selected['HouseCount']):,}", "Records in the dataset")
    with top_cols[4]:
        stat_card("Area Ranking", f"#{int(selected['AreaRank'])}", "Ranked by average price")

    tab_stats, tab_compare = st.tabs(["Neighborhood Statistics", "Area Comparison"])

    with tab_stats:
        chart_col, detail_col = st.columns([1.15, 0.85], gap="large")

        with chart_col:
            open_panel(
                "Neighborhood Price Ranking",
                "Average sale price by neighborhood, ranked from highest to lowest.",
            )
            fig = px.bar(
                ranked_stats,
                x="AveragePrice",
                y="Neighborhood",
                orientation="h",
                color="AveragePrice",
                color_continuous_scale=["#d8c7ad", "#8aa392", "#275d4d"],
                hover_data={
                    "AveragePrice": ":,.0f",
                    "MinimumPrice": ":,.0f",
                    "MaximumPrice": ":,.0f",
                    "HouseCount": True,
                    "AreaRank": True,
                },
            )
            fig.update_layout(
                yaxis={"categoryorder": "total ascending"},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, l=10, r=10, b=10),
                coloraxis_showscale=False,
                xaxis_title="Average price",
                yaxis_title="",
            )
            st.plotly_chart(fig, width="stretch")
            close_panel()

        with detail_col:
            open_panel(
                "Selected Area Distribution",
                "Actual property sale prices from the selected neighborhood.",
            )
            selected_sales = raw_df[raw_df["Neighborhood"] == selected_neighborhood]
            hist_fig = px.histogram(
                selected_sales,
                x="SalePrice",
                nbins=18,
                color_discrete_sequence=["#275d4d"],
                hover_data=["OverallQual", "GarageCars", "GrLivArea"],
            )
            hist_fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, l=10, r=10, b=10),
                xaxis_title="Sale price",
                yaxis_title="Properties",
            )
            st.plotly_chart(hist_fig, width="stretch")
            close_panel()

        open_panel(
            "Neighborhood Statistics Table",
            "All statistics are calculated directly from the existing training dataset.",
        )
        table_df = ranked_stats[
            [
                "AreaRank",
                "Neighborhood",
                "AveragePrice",
                "MaximumPrice",
                "MinimumPrice",
                "HouseCount",
                "Category",
            ]
        ].copy()
        table_df["AveragePrice"] = table_df["AveragePrice"].map(format_currency)
        table_df["MaximumPrice"] = table_df["MaximumPrice"].map(format_currency)
        table_df["MinimumPrice"] = table_df["MinimumPrice"].map(format_currency)
        table_df = table_df.rename(
            columns={
                "AreaRank": "Rank",
                "AveragePrice": "Average Price",
                "MaximumPrice": "Maximum Price",
                "MinimumPrice": "Minimum Price",
                "HouseCount": "Properties",
            }
        )
        st.dataframe(table_df, width="stretch", hide_index=True)
        close_panel()

    with tab_compare:
        open_panel(
            "Compare Two Neighborhoods",
            "Select two neighborhoods to compare average, minimum, and maximum sale prices.",
        )
        neighborhoods = sorted(neighborhood_stats["Neighborhood"].unique())
        default_second = neighborhoods[1] if len(neighborhoods) > 1 else neighborhoods[0]
        compare_cols = st.columns(2)
        with compare_cols[0]:
            first_area = st.selectbox(
                "First Neighborhood",
                neighborhoods,
                index=0,
                key="compare_first_area",
            )
        with compare_cols[1]:
            second_area = st.selectbox(
                "Second Neighborhood",
                neighborhoods,
                index=neighborhoods.index(default_second),
                key="compare_second_area",
            )
        close_panel()

        comparison_stats = neighborhood_stats[
            neighborhood_stats["Neighborhood"].isin([first_area, second_area])
        ].copy()
        comparison_sales = raw_df[
            raw_df["Neighborhood"].isin([first_area, second_area])
        ].copy()

        if first_area == second_area:
            st.warning(
                "Selected neighborhoods are the same. Choose two different areas to compare pricing side by side."
            )

        stat_compare_cols = st.columns(3)
        metrics_to_compare = [
            ("Average Price", "AveragePrice"),
            ("Minimum Price", "MinimumPrice"),
            ("Maximum Price", "MaximumPrice"),
        ]
        for col, (label, metric) in zip(stat_compare_cols, metrics_to_compare):
            first_value = comparison_stats.loc[
                comparison_stats["Neighborhood"] == first_area, metric
            ].iloc[0]
            second_value = comparison_stats.loc[
                comparison_stats["Neighborhood"] == second_area, metric
            ].iloc[0]
            delta = first_value - second_value
            with col:
                stat_card(
                    label,
                    format_currency(first_value),
                    f"{first_area} vs {second_area}: {format_currency(delta)}",
                )

        chart_left, chart_right = st.columns([1, 1], gap="large")
        with chart_left:
            open_panel(
                "Price Metric Comparison",
                "Average, minimum, and maximum prices for the selected neighborhoods.",
            )
            comparison_long = comparison_stats.melt(
                id_vars="Neighborhood",
                value_vars=["AveragePrice", "MinimumPrice", "MaximumPrice"],
                var_name="Metric",
                value_name="Price",
            )
            comparison_long["Metric"] = comparison_long["Metric"].replace(
                {
                    "AveragePrice": "Average",
                    "MinimumPrice": "Minimum",
                    "MaximumPrice": "Maximum",
                }
            )
            bar_fig = px.bar(
                comparison_long,
                x="Metric",
                y="Price",
                color="Neighborhood",
                barmode="group",
                color_discrete_sequence=["#275d4d", "#b07a41"],
                hover_data={"Price": ":,.0f"},
            )
            bar_fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, l=10, r=10, b=10),
                yaxis_title="Sale price",
                xaxis_title="",
            )
            st.plotly_chart(bar_fig, width="stretch")
            close_panel()

        with chart_right:
            open_panel(
                "Sale Price Distribution",
                "Actual sale price spread for each selected neighborhood.",
            )
            box_fig = px.box(
                comparison_sales,
                x="Neighborhood",
                y="SalePrice",
                color="Neighborhood",
                points="all",
                color_discrete_sequence=["#275d4d", "#b07a41"],
                hover_data=["OverallQual", "GarageCars", "GrLivArea"],
            )
            box_fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, l=10, r=10, b=10),
                showlegend=False,
                yaxis_title="Sale price",
                xaxis_title="",
            )
            st.plotly_chart(box_fig, width="stretch")
            close_panel()

        open_panel(
            "Comparison Table",
            "Side-by-side neighborhood statistics from the dataset.",
        )
        compare_table = comparison_stats[
            [
                "AreaRank",
                "Neighborhood",
                "AveragePrice",
                "MinimumPrice",
                "MaximumPrice",
                "HouseCount",
                "Category",
            ]
        ].copy()
        compare_table["AveragePrice"] = compare_table["AveragePrice"].map(format_currency)
        compare_table["MinimumPrice"] = compare_table["MinimumPrice"].map(format_currency)
        compare_table["MaximumPrice"] = compare_table["MaximumPrice"].map(format_currency)
        compare_table = compare_table.rename(
            columns={
                "AreaRank": "Rank",
                "AveragePrice": "Average Price",
                "MinimumPrice": "Minimum Price",
                "MaximumPrice": "Maximum Price",
                "HouseCount": "Properties",
            }
        )
        st.dataframe(compare_table, width="stretch", hide_index=True)
        close_panel()


def render_advanced_analysis_page(
    model,
    raw_df: pd.DataFrame,
    processed_df: pd.DataFrame,
    neighborhood_map: dict,
) -> None:
    render_hero(
        "Advanced Analysis",
        "Compare two properties using model-driven price estimates and explore feature-level impact from the production XGBoost model.",
        [
            f"{len(PREDICTION_FEATURES)} prediction features",
            f"{len(raw_df):,} historical records",
            "What-if scenario analysis",
        ],
    )

    neighborhoods = sorted(raw_df["Neighborhood"].unique())
    default_second = neighborhoods[1] if len(neighborhoods) > 1 else neighborhoods[0]

    with st.expander("What-If Analysis", expanded=True):
        st.markdown(
            "Update feature inputs for two sample properties and click recalculates to compare predicted values and relative value impact."
        )
        form_cols = st.columns([1, 1], gap="large")

        with form_cols[0]:
            st.subheader("House A")
            house_a_neighborhood = st.selectbox(
                "Neighborhood A",
                neighborhoods,
                key="adv_house_a_neighborhood",
            )
            house_a_qual = st.slider("Overall Quality A", 1, 10, 6, key="adv_house_a_qual")
            house_a_garage = st.slider("Garage Capacity A", 0, 5, 2, key="adv_house_a_garage")
            house_a_sf = st.number_input(
                "Total Square Feet A",
                min_value=300,
                max_value=6000,
                value=1600,
                step=50,
                key="adv_house_a_sf",
            )
            house_a_bath = st.number_input(
                "Total Bathrooms A",
                min_value=1,
                max_value=10,
                value=2,
                step=1,
                key="adv_house_a_bath",
            )
            house_a_age = st.slider("House Age A", min_value=0, max_value=150, value=25, key="adv_house_a_age")
            house_a_pool = st.selectbox(
                "Pool Area A",
                ["No Pool", "Small Pool", "Large Pool"],
                index=0,
                key="adv_house_a_pool",
            )
            house_a_pool_area = 0 if house_a_pool == "No Pool" else 250 if house_a_pool == "Small Pool" else 500

        with form_cols[1]:
            st.subheader("House B")
            house_b_neighborhood = st.selectbox(
                "Neighborhood B",
                neighborhoods,
                index=neighborhoods.index(default_second),
                key="adv_house_b_neighborhood",
            )
            house_b_qual = st.slider("Overall Quality B", 1, 10, 5, key="adv_house_b_qual")
            house_b_garage = st.slider("Garage Capacity B", 0, 5, 1, key="adv_house_b_garage")
            house_b_sf = st.number_input(
                "Total Square Feet B",
                min_value=300,
                max_value=6000,
                value=1400,
                step=50,
                key="adv_house_b_sf",
            )
            house_b_bath = st.number_input(
                "Total Bathrooms B",
                min_value=1,
                max_value=10,
                value=2,
                step=1,
                key="adv_house_b_bath",
            )
            house_b_age = st.slider("House Age B", min_value=0, max_value=150, value=40, key="adv_house_b_age")
            house_b_pool = st.selectbox(
                "Pool Area B",
                ["No Pool", "Small Pool", "Large Pool"],
                index=0,
                key="adv_house_b_pool",
            )
            house_b_pool_area = 0 if house_b_pool == "No Pool" else 250 if house_b_pool == "Small Pool" else 500

        recalc = st.button("Recalculate Predictions", type="primary", use_container_width=True)

    house_a_price, house_a_category = predict_house_price(
        model=model,
        neighborhood=house_a_neighborhood,
        overall_qual=house_a_qual,
        garage_cars=house_a_garage,
        total_sf=house_a_sf,
        total_bath=house_a_bath,
        house_age=house_a_age,
        pool_area=house_a_pool_area,
        neighborhood_map=neighborhood_map,
    )

    house_b_price, house_b_category = predict_house_price(
        model=model,
        neighborhood=house_b_neighborhood,
        overall_qual=house_b_qual,
        garage_cars=house_b_garage,
        total_sf=house_b_sf,
        total_bath=house_b_bath,
        house_age=house_b_age,
        pool_area=house_b_pool_area,
        neighborhood_map=neighborhood_map,
    )

    price_diff = abs(house_a_price - house_b_price)
    a_value_per_sqft = house_a_price / max(house_a_sf, 1)
    b_value_per_sqft = house_b_price / max(house_b_sf, 1)
    value_winner = "House A" if a_value_per_sqft < b_value_per_sqft else "House B"
    value_note = (
        f"{value_winner} offers the stronger price per square foot based on the current model estimate."
        if house_a_price != house_b_price
        else "Both properties share the same predicted value in this scenario."
    )

    open_panel(
        "Comparison Summary",
        "Predicted prices and value impact for the two selected properties.",
    )
    summary_cols = st.columns(4, gap="large")
    with summary_cols[0]:
        stat_card(
            "House A Price",
            format_currency(house_a_price),
            f"Category: {house_a_category}",
        )
    with summary_cols[1]:
        stat_card(
            "House B Price",
            format_currency(house_b_price),
            f"Category: {house_b_category}",
        )
    with summary_cols[2]:
        stat_card(
            "Price Difference",
            format_currency(price_diff),
            f"{value_winner} is better value",
        )
    with summary_cols[3]:
        stat_card(
            "Better Value",
            value_winner,
            value_note,
        )
    close_panel()

    comparison_df = pd.DataFrame(
        [
            {
                "House": "House A",
                "Neighborhood": house_a_neighborhood,
                "Predicted Price": house_a_price,
                "Price per sqft": a_value_per_sqft,
                "Category": house_a_category,
            },
            {
                "House": "House B",
                "Neighborhood": house_b_neighborhood,
                "Predicted Price": house_b_price,
                "Price per sqft": b_value_per_sqft,
                "Category": house_b_category,
            },
        ]
    )

    comparison_df_display = comparison_df.copy()
    comparison_df_display["Predicted Price"] = comparison_df_display["Predicted Price"].map(format_currency)
    comparison_df_display["Price per sqft"] = comparison_df_display["Price per sqft"].map(lambda x: f"${x:,.2f}")

    open_panel(
        "House Comparison Results",
        "Review the predicted prices and per-square-foot value for each house after your what-if input changes.",
    )
    st.dataframe(comparison_df_display, width="stretch", hide_index=True)
    close_panel()

    graph_cols = st.columns([1.2, 0.85], gap="large")
    with graph_cols[0]:
        open_panel(
            "Predicted Price Comparison",
            "Interactive comparison of predicted prices for the two houses.",
        )
        fig = px.bar(
            comparison_df,
            x="House",
            y="Predicted Price",
            color="House",
            text="Predicted Price",
            color_discrete_map={"House A": "#275d4d", "House B": "#b07a41"},
        )
        fig.update_traces(texttemplate="$%{text:.0f}", textposition="outside")
        fig.update_layout(
            yaxis_title="Predicted price",
            xaxis_title="",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, l=10, r=10, b=10),
            uniformtext_mode="hide",
        )
        st.plotly_chart(fig, width="stretch")
        close_panel()

    with graph_cols[1]:
        open_panel(
            "Model Feature Importance",
            "The XGBoost model's top scoring features and their relative impact on the price estimate.",
        )
        importance_scores = model.feature_importances_
        importance_df = pd.DataFrame(
            {
                "Feature": PREDICTION_FEATURES,
                "Importance": importance_scores,
            }
        ).sort_values("Importance", ascending=False).head(10)
        importance_fig = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale=["#e6d7bd", "#275d4d"],
            hover_data={"Importance": ":.4f"},
        )
        importance_fig.update_layout(
            yaxis_categoryorder="total ascending",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, l=10, r=10, b=10),
            coloraxis_showscale=False,
            xaxis_title="Relative importance",
            yaxis_title="",
        )
        st.plotly_chart(importance_fig, width="stretch")
        close_panel()

    open_panel(
        "Feature Impact Tracker",
        "Compare how each home's selected inputs influence the model estimate through a direct summary.",
    )
    st.markdown(
        f"- **House A**: {house_a_neighborhood}, {house_a_qual} overall quality, {house_a_garage} garage, {house_a_sf} sqft, {house_a_bath} baths, {house_a_age} years old, {house_a_pool_area} pool area.<br>"
        f"- **House B**: {house_b_neighborhood}, {house_b_qual} overall quality, {house_b_garage} garage, {house_b_sf} sqft, {house_b_bath} baths, {house_b_age} years old, {house_b_pool_area} pool area.",
        unsafe_allow_html=True,
    )
    close_panel()


def render_model_information_page(
    model,
    raw_df: pd.DataFrame,
    processed_df: pd.DataFrame,
) -> None:
    render_hero(
        "Model Information",
        "A professional overview of pricing performance, model comparisons, and the production workflow behind the XGBoost house price engine.",
        [
            type(model).__name__,
            f"{len(PREDICTION_FEATURES)} prediction inputs",
            f"{len(raw_df):,} training rows",
        ],
    )

    cv_results = get_cached_model_comparison()
    comparison_summary = summarize_model_comparison(cv_results)
    xgb_summary = comparison_summary[comparison_summary["Model"] == "XGBoost"].iloc[0]

    metrics_cols = st.columns(3, gap="large")
    with metrics_cols[0]:
        stat_card(
            "R² (XGBoost)",
            f"{xgb_summary['R2 Mean']:.3f}",
            f"Average of {len(cv_results['XGBoost']):,} validation folds",
        )
    with metrics_cols[1]:
        stat_card(
            "MAE (XGBoost)",
            format_currency(xgb_summary["MAE Mean"]),
            "Mean absolute error across folds",
        )
    with metrics_cols[2]:
        stat_card(
            "RMSE (XGBoost)",
            format_currency(xgb_summary["RMSE Mean"]),
            "Root mean squared error from cross validation",
        )

    open_panel(
        "Production Model Snapshot",
        "The loaded XGBoost model is the same artifact used in prediction and analysis.",
    )
    model_info_cols = st.columns([1.1, 0.9], gap="large")
    with model_info_cols[0]:
        st.metric("Model Type", type(model).__name__)
        st.metric("Training Rows", f"{len(raw_df):,}")
        st.metric("Neighborhood Count", f"{raw_df['Neighborhood'].nunique():,}")
        st.metric("Features", f"{len(PREDICTION_FEATURES):,}")
    with model_info_cols[1]:
        st.dataframe(pd.DataFrame({"Feature": PREDICTION_FEATURES}), width="stretch", hide_index=True)
    close_panel()

    open_panel(
        "Cross Validation Results",
        "Fold-level performance for all candidate models used to compare predictive quality and stability.",
    )
    model_fold_frames = []
    for model_name, fold_df in cv_results.items():
        fold_df_copy = fold_df.copy()
        fold_df_copy["Model"] = model_name
        model_fold_frames.append(fold_df_copy)
    all_folds = pd.concat(model_fold_frames, ignore_index=True)
    st.dataframe(all_folds, width="stretch", hide_index=True)
    close_panel()

    open_panel(
        "Model Comparison Summary",
        "Average scores, variance, and ranking across Linear Regression, Ridge, Lasso, Random Forest, and XGBoost.",
    )
    comp_display = comparison_summary.copy()
    comp_display["MAE Mean"] = comp_display["MAE Mean"].map(format_currency)
    comp_display["MAE Variance"] = comp_display["MAE Variance"].map(lambda x: f"{x:.2f}")
    comp_display["RMSE Mean"] = comp_display["RMSE Mean"].map(format_currency)
    comp_display["RMSE Variance"] = comp_display["RMSE Variance"].map(lambda x: f"{x:.2f}")
    comp_display["R2 Mean"] = comp_display["R2 Mean"].map(lambda x: f"{x:.3f}")
    comp_display["R2 Variance"] = comp_display["R2 Variance"].map(lambda x: f"{x:.3f}")
    st.dataframe(comp_display, width="stretch", hide_index=True)

    importance_fig = px.bar(
        comparison_summary,
        x="Model",
        y="RMSE Mean",
        color="R2 Mean",
        color_continuous_scale=["#d8c7ad", "#275d4d"],
        hover_data={
            "R2 Mean": ":.3f",
            "MAE Mean": ":.0f",
            "RMSE Mean": ":.0f",
        },
    )
    importance_fig.update_layout(
        title_text="Average Cross-Validation RMSE by Model",
        xaxis_title="Model",
        yaxis_title="RMSE",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=32, l=10, r=10, b=10),
        coloraxis_showscale=False,
    )
    st.plotly_chart(importance_fig, width="stretch")
    close_panel()

    open_panel(
        "Workflow",
        "High-level project flow from raw data through feature engineering, modeling, and evaluation.",
    )
    st.markdown(
        """
        <div class="workflow">
            <div class="workflow-step">Dataset</div>
            <div class="workflow-arrow">↓</div>
            <div class="workflow-step">Data Cleaning</div>
            <div class="workflow-arrow">↓</div>
            <div class="workflow-step">Feature Engineering</div>
            <div class="workflow-arrow">↓</div>
            <div class="workflow-step">Train/Test Split</div>
            <div class="workflow-arrow">↓</div>
            <div class="workflow-step">XGBoost Training</div>
            <div class="workflow-arrow">↓</div>
            <div class="workflow-step">Cross Validation</div>
            <div class="workflow-arrow">↓</div>
            <div class="workflow-step">Prediction Engine</div>
            <div class="workflow-arrow">↓</div>
            <div class="workflow-step">Streamlit Dashboard</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    close_panel()


inject_styles()

model = get_model()
df = get_processed_data()
original_df = get_raw_data()
freq_map = build_neighborhood_frequency_map(original_df)
df["PriceCategory"] = original_df["SalePrice"].apply(price_category)
neighborhood_stats = build_neighborhood_stats(original_df)

st.sidebar.markdown("## EstateIQ")
st.sidebar.caption("Professional real estate pricing dashboard")
page = st.sidebar.radio(
    "Navigation",
    [
        "Price Prediction",
        "Area Analytics",
        "Advanced Analysis",
        "Model Information",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Platform Notes")
st.sidebar.caption("Current release focuses on layout, navigation, and presentation quality.")
st.sidebar.caption("Prediction behavior and the active XGBoost model remain unchanged.")

if page == "Price Prediction":
    render_price_prediction_page(model, original_df, freq_map)
elif page == "Area Analytics":
    render_area_analytics_page(original_df, neighborhood_stats)
elif page == "Advanced Analysis":
    render_advanced_analysis_page(model, original_df, df, freq_map)
else:
    render_model_information_page(model, original_df, df)
