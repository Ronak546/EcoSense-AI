
import streamlit as st
import pandas as pd
import requests
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="EcoSense AI",
    page_icon="🌿",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background-color: #f4f8f6;
}
h1, h2, h3 {
    color: #174d3c;
}
[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #dce9e2;
}
div[data-testid="stSidebar"] {
    background-color: #e5f1eb;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("🌿 EcoSense AI")
st.sidebar.caption("Smart Environmental Monitoring")

st.sidebar.markdown("---")
st.sidebar.subheader("Project Information")
st.sidebar.write("**Project:** EcoSense AI")
st.sidebar.write("**Location:** Meerut, Uttar Pradesh")
st.sidebar.write("**Model:** Random Forest Regressor")
st.sidebar.write("**Prediction:** Next-hour PM2.5")

st.sidebar.markdown("---")
st.sidebar.info(
    "EcoSense AI uses environmental data "
    "and Machine Learning to predict air pollution."
)

# ---------------- MAIN TITLE ----------------
st.title("🌍 EcoSense AI")
st.subheader("Smart Environmental Monitoring & Pollution Prediction System")

st.write(
    "Monitor air pollution, understand air quality "
    "and predict the next-hour PM2.5 level."
)

st.markdown("---")

# ---------------- LOAD MODEL ----------------
try:
    model = joblib.load("Models/ecosense_model.pkl")

    # ---------------- FETCH API DATA ----------------
    @st.cache_data(ttl=300)
    def get_data():
        url = "https://air-quality-api.open-meteo.com/v1/air-quality"

        params = {
            "latitude": 28.9845,
            "longitude": 77.7064,
            "hourly": "pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,ozone",
            "past_days": 2,
            "forecast_days": 0,
            "timezone": "Asia/Kolkata"
        }

        response = requests.get(
            url, params=params, timeout=30
        )
        response.raise_for_status()
        return response.json()

    if st.sidebar.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()

    with st.spinner("Fetching latest available air quality data..."):
        data = get_data()

    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"])

    df = df.dropna().reset_index(drop=True)

    if len(df) < 25:
        st.error("Not enough hourly data for prediction.")
        st.stop()

    # ---------------- FEATURE ENGINEERING ----------------
    df["pm25_lag_1"] = df["pm2_5"].shift(1)
    df["pm25_lag_2"] = df["pm2_5"].shift(2)
    df["pm25_lag_3"] = df["pm2_5"].shift(3)
    df["pm25_lag_24"] = df["pm2_5"].shift(24)
    df["pm25_avg_3"] = df["pm2_5"].rolling(3).mean()

    df = df.dropna().reset_index(drop=True)

    features = [
        "pm2_5", "pm10", "carbon_monoxide",
        "nitrogen_dioxide", "ozone",
        "pm25_lag_1", "pm25_lag_2",
        "pm25_lag_3", "pm25_lag_24",
        "pm25_avg_3"
    ]

    latest = df.iloc[-1]
    current_pm25 = float(latest["pm2_5"])

    input_data = pd.DataFrame(
        [latest[features].values],
        columns=features
    )

    prediction = float(model.predict(input_data)[0])
    prediction = max(0, prediction)

    # ---------------- AIR QUALITY STATUS ----------------
    def get_status(value):
        if value <= 30:
            return "Good", "🟢"
        elif value <= 60:
            return "Satisfactory", "🟡"
        elif value <= 90:
            return "Moderate", "🟠"
        elif value <= 120:
            return "Poor", "🔴"
        elif value <= 250:
            return "Very Poor", "🟣"
        else:
            return "Severe", "⚫"

    status, emoji = get_status(current_pm25)

    # ---------------- METRIC CARDS ----------------
    st.subheader("📊 Air Quality Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Latest PM2.5",
            f"{current_pm25:.2f} µg/m³"
        )

    with col2:
        st.metric(
            "Predicted Next Hour",
            f"{prediction:.2f} µg/m³",
            f"{prediction-current_pm25:.2f} µg/m³"
        )

    with col3:
        st.metric("Air Quality Status", f"{emoji} {status}")

    st.caption(
        f"Latest available data time: {latest['time']}"
    )

    st.markdown("---")

    # ---------------- RECOMMENDATIONS ----------------
    st.subheader("💡 Health & Environmental Recommendations")

    if current_pm25 <= 30:
        st.success(
            "Air quality is in the Good range. "
            "Enjoy normal outdoor activities."
        )
    elif current_pm25 <= 60:
        st.info(
            "Air quality is Satisfactory. "
            "Sensitive individuals should monitor conditions."
        )
    elif current_pm25 <= 90:
        st.warning(
            "Air quality is Moderate. "
            "Sensitive people should reduce prolonged outdoor activity."
        )
    elif current_pm25 <= 120:
        st.warning(
            "Air quality is Poor. "
            "Consider limiting prolonged outdoor exposure."
        )
    elif current_pm25 <= 250:
        st.error(
            "Air quality is Very Poor. "
            "Avoid prolonged outdoor exposure and follow local advisories."
        )
    else:
        st.error(
            "Air quality is Severe. "
            "Avoid outdoor exertion and follow official health guidance."
        )

    st.markdown("---")

    # ---------------- POLLUTION CHART ----------------
    st.subheader("📈 Pollution Trends")

    chart_data = df.tail(48).set_index("time")[
        ["pm2_5", "pm10"]
    ]

    st.line_chart(chart_data)

    st.caption(
        "The graph shows the latest available hourly PM2.5 and PM10 data."
    )

    st.markdown("---")

    # ---------------- LATEST DATA TABLE ----------------
    st.subheader("🧪 Latest Pollution Data")

    pollutant_data = pd.DataFrame({
        "Pollutant": [
            "PM2.5",
            "PM10",
            "Carbon Monoxide",
            "Nitrogen Dioxide",
            "Ozone"
        ],
        "Latest Value": [
            latest["pm2_5"],
            latest["pm10"],
            latest["carbon_monoxide"],
            latest["nitrogen_dioxide"],
            latest["ozone"]
        ]
    })

    st.dataframe(
        pollutant_data,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    # ---------------- FOOTER ----------------
    st.caption(
        "Data Source: Open-Meteo Air Quality API | "
        "Prediction Model: Random Forest Regressor"
    )
    st.caption(
        "Note: Data represents model-based estimates, "
        "not direct measurements from a physical sensor. "
        "Air quality bands shown here are simplified PM2.5 ranges, "
        "not official AQI readings."
    )

except Exception as e:
    st.error("Something went wrong while loading EcoSense AI.")
    st.exception(e)
