import time
import streamlit as st
from pymongo import MongoClient
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Smart Home Energy - Real-Time Dashboard",
    page_icon="⚡",
    layout="wide"
)

# ============================================================
# SIDEBAR - REAL-TIME CONTROLS
# ============================================================

st.sidebar.title("⚡ Smart Home Live")
st.sidebar.markdown("Real-time Big Data Lambda Architecture:")
st.sidebar.markdown("- **IoT**: Connected smart-home sensor simulator")
st.sidebar.markdown("- **Kafka**: Continuous stream ingestion (KRaft)")
st.sidebar.markdown("- **Spark MLlib**: Random Forest model (22 features)")
st.sidebar.markdown("- **MongoDB**: Persistent prediction serving layer")
st.sidebar.divider()

auto_refresh = st.sidebar.checkbox("🔄 Live auto-refresh", value=True)
refresh_interval = st.sidebar.slider("Refresh interval (s)", 1, 5, 2)

if st.sidebar.button("Refresh now"):
    st.rerun()

st.sidebar.divider()
st.sidebar.info("💡 Keep auto-refresh enabled to monitor live telemetry and real-time predictions.")

# ============================================================
# MONGODB CONNECTION
# ============================================================

@st.cache_resource
def get_mongo_client():
    for uri in ["mongodb://localhost:27017/", "mongodb://mongodb:27017/"]:
        try:
            c = MongoClient(uri, serverSelectionTimeoutMS=2000)
            c.admin.command("ping")
            return c
        except Exception:
            continue
    return MongoClient("mongodb://localhost:27017/")

client = get_mongo_client()
db = client["smart_home_energy"]
collection = db["predictions"]

# ============================================================
# TITLE
# ============================================================

st.title("⚡ Smart Home Energy Dashboard")
st.markdown(
    "Real-time household electricity consumption forecasting powered by "
    "**Apache Kafka**, **Spark MLlib (Random Forest)**, and **MongoDB**."
)

# ============================================================
# LOAD DATA
# ============================================================

documents = list(
    collection.find(
        {},
        {
            "_id": 0,
            "timestamp": 1,
            "current_power": 1,
            "lag_1": 1,
            "lag_24": 1,
            "rolling_mean_3h": 1,
            "rolling_mean_6h": 1,
            "prediction": 1,
            "model": 1
        }
    ).sort("timestamp", 1)
)

# ============================================================
# CHECK DATA
# ============================================================

if not documents:
    st.warning("⏳ No predictions available in MongoDB yet. Start the IoT producer and Spark Streaming job.")
else:
    df = pd.DataFrame(documents)

    # Format timestamp for display
    df["timestamp_str"] = df["timestamp"].astype(str)

    latest = df.iloc[-1]
    prev_power = df.iloc[-2]["current_power"] if len(df) > 1 else latest["current_power"]
    delta_power = round(latest["current_power"] - prev_power, 3)

    # ========================================================
    # LIVE METRICS
    # ========================================================
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="⚡ Actual Power (Current)",
            value=f"{latest['current_power']:.3f} kW",
            delta=f"{delta_power:+.3f} kW" if len(df) > 1 else None
        )

    with col2:
        st.metric(
            label="🔮 Predicted Power (MLlib)",
            value=f"{latest['prediction']:.3f} kW"
        )

    with col3:
        st.metric(
            label="📈 Total Predictions (MongoDB)",
            value=f"{len(df)} records",
            delta=f"+{len(df) - 6}" if len(df) > 6 else None
        )

    with col4:
        st.metric(
            label="🤖 Active Model",
            value="Random Forest",
            delta="40 trees (depth 8)"
        )

    # ========================================================
    # CHART: ACTUAL VS PREDICTED
    # ========================================================
    st.subheader("📈 Real-Time Actual vs. Predicted Consumption")

    # Display the latest 40 measurements for a clean, responsive chart
    chart_data = df.tail(40).copy()
    chart_df = chart_data[["timestamp_str", "current_power", "prediction"]].rename(
        columns={
            "current_power": "Actual Consumption (kW)",
            "prediction": "Random Forest Prediction (kW)"
        }
    ).set_index("timestamp_str")

    st.line_chart(chart_df, color=["#1f77b4", "#ff7f0e"])

    # ========================================================
    # LATEST PREDICTIONS TABLE
    # ========================================================
    st.subheader("📊 Latest Recorded Predictions")

    feature_df = df[
        [
            "timestamp_str",
            "current_power",
            "lag_1",
            "lag_24",
            "rolling_mean_3h",
            "rolling_mean_6h",
            "prediction"
        ]
    ].rename(
        columns={
            "timestamp_str": "Timestamp",
            "current_power": "Power (kW)",
            "lag_1": "Lag 1 min",
            "lag_24": "Lag 24h",
            "rolling_mean_3h": "3h Mean",
            "rolling_mean_6h": "6h Mean",
            "prediction": "Prediction (kW)"
        }
    ).tail(15)

    st.dataframe(feature_df, use_container_width=True)

    # ========================================================
    # MODEL INFORMATION
    # ========================================================
    with st.expander("ℹ️ Model Details & Evaluation Metrics"):
        st.write(
            "**Model**: Random Forest Regression (Spark MLlib) — "
            "40 trees, max depth 8, 22 predictive features."
        )
        st.write(
            "**Test Set Performance**: "
            "RMSE: `0.2152 kW` | MAE: `0.0828 kW` | R²: `0.9376` (93.76% variance explained)."
        )

# ============================================================
# AUTO-REFRESH TRIGGER
# ============================================================
if auto_refresh:
    time.sleep(refresh_interval)
    st.rerun()
