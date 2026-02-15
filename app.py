import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor

# -----------------------------------
# Page Config
# -----------------------------------
st.set_page_config(page_title="Marine AI Platform", layout="wide")

st.title("🌊 Marine Fish Abundance Prediction System")
st.markdown("Using Environmental Factors like Temperature & Salinity")


# -----------------------------------
# Upload Section
# -----------------------------------
st.header("📂 Upload Marine Datasets")

ocean_file = st.file_uploader("Upload Ocean Data CSV", type=["csv"])
fish_file = st.file_uploader("Upload Fish Data CSV", type=["csv"])

if ocean_file is not None and fish_file is not None:

    ocean_df = pd.read_csv(ocean_file)
    fish_df = pd.read_csv(fish_file)

    st.subheader("🌊 Ocean Data Preview")
    st.dataframe(ocean_df)

    st.subheader("🐟 Fish Data Preview")
    st.dataframe(fish_df)

    try:
        merged = pd.merge(ocean_df, fish_df, on="Location")

        st.subheader("🔗 Merged Dataset")
        st.dataframe(merged)

        # -----------------------------------
        # 🌍 Map Visualization
        # -----------------------------------
        st.subheader("🌍 Marine Location Map")

        if "Latitude" in merged.columns and "Longitude" in merged.columns:
            map_fig = px.scatter_mapbox(
                merged,
                lat="Latitude",
                lon="Longitude",
                size="Fish_Abundance",
                color="Temperature",
                hover_name="Location",
                zoom=6,
                height=500
            )

            map_fig.update_layout(mapbox_style="open-street-map")
            st.plotly_chart(map_fig, use_container_width=True)
        else:
            st.warning("Latitude and Longitude columns required for map.")

        # -----------------------------------
        # 📈 Temperature Trend Graph
        # -----------------------------------
        st.subheader("📈 Temperature Trend Across Locations")

        temp_fig = px.line(
            merged,
            x="Location",
            y="Temperature",
            markers=True,
            title="Temperature Variation"
        )

        st.plotly_chart(temp_fig, use_container_width=True)

        # -----------------------------------
        # Correlation Heatmap
        # -----------------------------------
        st.subheader("📊 Correlation Heatmap")

        numeric_data = merged.select_dtypes(include=['int64', 'float64'])

        if numeric_data.shape[1] > 1:
            plt.figure(figsize=(8,5))
            sns.heatmap(
                numeric_data.corr(),
                annot=True,
                cmap="coolwarm",
                fmt=".2f"
            )
            st.pyplot(plt)
        else:
            st.warning("Not enough numeric columns to compute correlation.")

        # -----------------------------------
        # AI Prediction
        # -----------------------------------
        st.subheader("🤖 Fish Abundance Prediction Model")

        X = merged[["Temperature", "Salinity"]]
        y = merged["Fish_Abundance"]

        model = RandomForestRegressor(random_state=42)
        model.fit(X, y)

        merged["Predicted_Fish_Abundance"] = model.predict(X)

        st.write("### 🔮 Prediction Results")
        st.dataframe(
            merged[
                [
                    "Location",
                    "Temperature",
                    "Salinity",
                    "Fish_Abundance",
                    "Predicted_Fish_Abundance"
                ]
            ]
        )

        # Manual Prediction
        st.subheader("🧮 Predict New Fish Abundance")

        temp_input = st.number_input("Enter Temperature", value=28.0)
        sal_input = st.number_input("Enter Salinity", value=35.0)

        if st.button("Predict"):
            new_prediction = model.predict([[temp_input, sal_input]])
            st.success(
                f"Predicted Fish Abundance: {int(new_prediction[0])}"
            )

        # -----------------------------------
        # Fish Distribution Chart
        # -----------------------------------
        st.subheader("📈 Fish Abundance by Location")

        bar_fig = px.bar(
            merged,
            x="Location",
            y="Fish_Abundance",
            title="Fish Abundance Across Locations"
        )

        st.plotly_chart(bar_fig, use_container_width=True)

    except Exception as e:
        st.error(f"Error merging datasets: {e}")

else:
    st.info("Please upload both Ocean and Fish datasets to proceed.")
