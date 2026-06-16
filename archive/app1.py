import streamlit as st
import folium
from streamlit_folium import st_folium
import pandas as pd
import numpy as np
import joblib


model = joblib.load(
    "gui_xgb_upgrade_model.pkl"
)

# Processed Data
df = pd.read_csv(
    "train_processed.csv"
)

# Original Data
original_df = pd.read_csv(
    "train.csv"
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


elif page == "Neighborhood Analytics":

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