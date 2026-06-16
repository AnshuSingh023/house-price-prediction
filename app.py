from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"

# -----------------------
# Load Model
# -----------------------

model = joblib.load(
    MODELS_DIR / "gui_xgb_upgrade_model.pkl"
)

# Processed Data
df = pd.read_csv(
    PROCESSED_DIR / "train_processed.csv"
)

# Original Data
original_df = pd.read_csv(
    RAW_DIR / "train.csv"
)

# Frequency Mapping
freq_map = (
    original_df["Neighborhood"]
    .value_counts()
    .to_dict()
)

# Category Function

def price_category(price):

    if price <= 160000:
        return "Cheap"

    elif price <= 260000:
        return "Medium"

    elif price <= 400000:
        return "Expensive"

    else:
        return "Luxury"

# Create Category Column

df["PriceCategory"] = (
    original_df["SalePrice"]
    .apply(price_category)
)


st.sidebar.title(
    "🏠 House Price Dashboard"
)

page = st.sidebar.radio(

    "Navigation",

    [

        "Price Predictor",

        "Category Analysis",

        "Feature Profile",

        "Neighborhood Explorer",

        "Price Distribution",

        "Neighborhood Map"

    ]

)

if page == "Price Predictor":

    st.title(
        "🏠 House Price Predictor"
    )

    neighborhood = st.selectbox(

        "Neighborhood",

        sorted(
            original_df["Neighborhood"]
            .unique()
        )

    )

    overall_qual = st.slider(
        "Overall Quality",
        1,
        10,
        5
    )

    garage_cars = st.slider(
        "Garage Cars",
        0,
        5,
        2
    )

    total_sf = st.number_input(
    "Total Square Feet",
    min_value=300,
    max_value=6000,
    value=1500,
    step=50
    )

    total_bath = st.number_input(
    "Total Bathrooms",
    min_value=1,
    max_value=10,
    value=2,
    step=1
    )

    house_age = st.slider(
    "House Age",
    min_value=0,
    max_value=150,
    value=20
    )

    pool_option = st.selectbox(
    "Swimming Pool",
    [
        "No",
        "Yes"
    ]
    )

    if pool_option == "Yes":
        pool_area = 500
    else:
        pool_area = 0

    if st.button(
        "Predict Price"
    ):

        encoded_neighborhood = (
            freq_map[neighborhood]
        )

        input_df = pd.DataFrame({

            "Neighborhood":
            [encoded_neighborhood],

            "OverallQual":
            [overall_qual],

            "GarageCars":
            [garage_cars],

            "TotalSF":
            [total_sf],

            "TotalBath":
            [total_bath],

            "HouseAge":
            [house_age],

            "PoolArea":
            [pool_area]

        })

        pred_log = model.predict(
            input_df
        )

        pred_price = np.expm1(
            pred_log
        )[0]

        category = price_category(
            pred_price
        )

        st.success(
            f"Predicted Price : ${pred_price:,.0f}"
        )

        st.info(
            f"Category : {category}"
        )


elif page == "Category Analysis":

    st.title(
        "📊 Category Analysis"
    )

    category = st.selectbox(

        "Select Category",

        [

            "Cheap",

            "Medium",

            "Expensive",

            "Luxury"

        ]

    )

    temp = df[
            df["PriceCategory"]
        ==
        category
    ]

    col1,col2 = st.columns(2)

    with col1:

        st.metric(

            "Average Price",

            f"${temp['SalePrice'].mean():,.0f}"

        )

        st.metric(

            "Minimum Price",

            f"${temp['SalePrice'].min():,.0f}"

        )

    with col2:

        st.metric(

            "Maximum Price",

            f"${temp['SalePrice'].max():,.0f}"

        )

        st.metric(

            "Total Houses",

            len(temp)

        )

elif page == "Feature Profile":

    st.title("📈 Feature Profile")

    feature = st.selectbox(

        "Select Feature",

        [

            "TotalSF",
            "GarageCars",
            "TotalBath",
            "HouseAge",
            "PoolArea"

        ]

    )

    category_feature = (

        df.groupby(
            "PriceCategory"
        )[feature]

        .mean()

        .reindex(

            [
                "Cheap",
                "Medium",
                "Expensive",
                "Luxury"
            ]

        )

    )

    st.subheader(
        f"Average {feature} by Category"
    )

    st.bar_chart(
        category_feature
    )

    comparison_df = pd.DataFrame({

        "Category":
        category_feature.index,

        f"Average {feature}":
        category_feature.values

    })

    st.dataframe(
        comparison_df,
        use_container_width=True
    )

    # PHASE : 6

elif page == "Neighborhood Explorer":

    st.title(
        "🏘️ Neighborhood Explorer"
    )

    neighborhood = st.selectbox(

        "Select Neighborhood",

        sorted(
            original_df["Neighborhood"]
            .unique()
        )

    )

    temp = original_df[
        original_df["Neighborhood"]
        ==
        neighborhood
    ]

    avg_price = (
        temp["SalePrice"]
        .mean()
    )

    house_count = len(temp)

    temp["PriceCategory"] = (
        temp["SalePrice"]
        .apply(price_category)
    )

    common_category = (

        temp["PriceCategory"]

        .mode()[0]

    )

    st.metric(
        "Average Price",
        f"${avg_price:,.0f}"
    )

    st.metric(
        "Total Houses",
        house_count
    )

    st.metric(
        "Most Common Category",
        common_category
    )

    st.info(

        f"Neighborhood : {neighborhood}"

    )

# PHASE 5 : Price Distribution

elif page == "Price Distribution":

    st.title(
        "📊 Price Distribution"
    )

    distribution_type = st.radio(

        "Distribution Type",

        [

            "Category Distribution",

            "Price Range Distribution"

        ]

    )

    if distribution_type == "Category Distribution":

        category_counts = (

            df["PriceCategory"]

            .value_counts()

            .reindex(

                [

                    "Cheap",
                    "Medium",
                    "Expensive",
                    "Luxury"

                ]

            )

        )

        st.bar_chart(
            category_counts
        )

    else:

        bins = [

            0,

            100000,

            200000,

            300000,

            400000,

            float("inf")

        ]

        labels = [

            "0-100k",

            "100-200k",

            "200-300k",

            "300-400k",

            "400k+"

        ]

        range_counts = pd.cut(

            df["SalePrice"],

            bins=bins,

            labels=labels

        ).value_counts()

        st.bar_chart(
            range_counts
        )

# PHASE 6 : Neighborhood Map

elif page == "Neighborhood Map":

    st.title(
        "🗺️ Neighborhood Price Analytics"
    )

    # Create Neighborhood Summary

    neighborhood_stats = (

        original_df

        .groupby("Neighborhood")

        ["SalePrice"]

        .agg(

            AveragePrice="mean",

            HouseCount="count"

        )

        .reset_index()

    )

    # Assign Category

    neighborhood_stats["Category"] = (

        neighborhood_stats["AveragePrice"]

        .apply(price_category)

    )

    st.subheader(
        "Neighborhood Price Map"
    )

    import plotly.express as px

    fig = px.treemap(

        neighborhood_stats,

        path=[
            "Category",
            "Neighborhood"
        ],

        values="HouseCount",

        color="Category",

        color_discrete_map={

            "Cheap": "green",

            "Medium": "blue",

            "Expensive": "orange",

            "Luxury": "red"

        },

        hover_data={

            "AveragePrice": ":,.0f",

            "HouseCount": True

        }

    )

    fig.update_layout(

        height=700

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

    st.subheader(
        "Neighborhood Details"
    )

    neighborhood = st.selectbox(

        "Select Neighborhood",

        sorted(
            neighborhood_stats[
                "Neighborhood"
            ].unique()
        )

    )

    temp = neighborhood_stats[

        neighborhood_stats[
            "Neighborhood"
        ]

        == neighborhood

    ]

    col1, col2 = st.columns(2)

    with col1:

        st.metric(

            "Average Price",

            f"${temp['AveragePrice'].iloc[0]:,.0f}"

        )

        st.metric(

            "Category",

            temp["Category"].iloc[0]

        )

    with col2:

        st.metric(

            "Total Houses",

            int(
                temp["HouseCount"].iloc[0]
            )

        )

        st.metric(

            "Neighborhood",

            neighborhood

        )

    st.subheader(
        "All Neighborhood Rankings"
    )

    st.dataframe(

        neighborhood_stats

        .sort_values(

            "AveragePrice",

            ascending=False

        ),

        use_container_width=True

    )


