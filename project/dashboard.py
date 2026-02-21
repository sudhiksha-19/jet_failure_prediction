import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import time
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="Jet Engine Fault Detection", layout="wide", page_icon="✈️")

# ------------------ CUSTOM CSS ------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(to bottom right, #f9f9f9, #e9eef5);
    color: #1a1a1a;
    font-family: 'Poppins', sans-serif;
}
div.stButton > button {
    background-color: #0078FF;
    color: white;
    border-radius: 10px;
    padding: 0.6em 1em;
    font-size: 16px;
    border: none;
    box-shadow: 0 2px 6px rgba(0,0,0,0.2);
}
div.stButton > button:hover {
    background-color: #005FCC;
    transform: scale(1.03);
}
[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #dcdcdc;
}
</style>
""", unsafe_allow_html=True)

# ------------------ SIDEBAR ------------------
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/6/63/Jet_engine_icon.png", width=100)
st.sidebar.title("✈️ Jet Engine Dashboard")

pages = ["🏠 Home", "📡 Live Fault Detection", "🧠 Model Insights", "📊 Sensor Trends", "📑 Reports & Alerts", "⚙️ Settings"]
page = st.sidebar.radio("Navigate", pages)

@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/test_FD001.csv")
    df = df.dropna()
    return df

df = load_data()
sensor_cols = [c for c in df.columns if "sensor" in c]

# Load ML Model & Scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# ------------------ HOME ------------------
if page == "🏠 Home":
    st.title("🛠️ Jet Engine Fault Detection System")
    st.markdown("### Real-time AI-powered predictive maintenance for aircraft engines.")
    st.image("https://cdn.dribbble.com/users/31818/screenshots/3843476/media/5eb61b44dc5857cbbdf2433b42ac93a5.gif", use_container_width=True)
    st.markdown("**Features:**\n- 📡 Live Fault Detection\n- 🤖 ML-based Fault Probability\n- 📊 Performance Metrics (Accuracy, F1)\n- 📈 Sensor Analytics")
    st.button("🚀 Start Monitoring")

# ------------------ LIVE FAULT DETECTION ------------------
elif page == "📡 Live Fault Detection":
    st.title("📡 Live Fault Detection (AI-Based)")
    update_interval = st.slider("⏱ Update Interval (seconds)", 0.2, 2.0, 0.7)
    threshold = st.slider("⚠️ Fault Threshold", 0.1, 1.0, 0.5)
    window = st.slider("📊 Window Size", 20, 100, 50)

    placeholder_chart = st.empty()
    placeholder_gauge = st.empty()
    placeholder_alert = st.empty()

    for i in range(window, len(df)):
        current = df.iloc[:i]
        latest = current[sensor_cols].iloc[-1].values.reshape(1, -1)
        latest_scaled = scaler.transform(latest)
        fault_prob = model.predict_proba(latest_scaled)[0][1]  # Probability

        fig = px.line(current.tail(window), y=sensor_cols[:4], title="Live Sensor Readings")
        placeholder_chart.plotly_chart(fig, use_container_width=True)

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=fault_prob * 100,
            title={'text': "Fault Probability (%)"},
            gauge={'axis': {'range': [0, 100]},
                   'bar': {'color': "red" if fault_prob > threshold else "green"}}
        ))
        placeholder_gauge.plotly_chart(gauge, use_container_width=True)

        if fault_prob > threshold:
            placeholder_alert.error(f"🚨 Fault Detected — {fault_prob:.2f}")
        elif fault_prob > threshold - 0.1:
            placeholder_alert.warning(f"⚠️ Risk Alert — {fault_prob:.2f}")
        else:
            placeholder_alert.info(f"✅ Normal — {fault_prob:.2f}")
        time.sleep(update_interval)

# ------------------ MODEL INSIGHTS ------------------
elif page == "🧠 Model Insights":
    st.title("🧠 ML Model Insights & Performance")

    X = df[sensor_cols]
    y = df["fault_detected"]
    X_scaled = scaler.transform(X)
    y_pred = model.predict(X_scaled)

    # ✅ Use 'weighted' to avoid error for multiclass
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred, average='weighted')
    recall = recall_score(y, y_pred, average='weighted')
    f1 = f1_score(y, y_pred, average='weighted')
    cm = confusion_matrix(y, y_pred)

    st.subheader("📊 Performance Metrics")
    st.write(f"✅ Accuracy: **{accuracy:.3f}**")
    st.write(f"✅ Precision (Weighted): **{precision:.3f}**")
    st.write(f"✅ Recall (Weighted): **{recall:.3f}**")
    st.write(f"✅ F1 Score (Weighted): **{f1:.3f}**")

    st.subheader("📌 Confusion Matrix")
    fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                       labels=dict(x="Predicted", y="Actual"),
                       x=np.unique(y), y=np.unique(y),
                       title="Confusion Matrix (Multiclass Fault Detection)")
    st.plotly_chart(fig_cm, use_container_width=True)

    st.subheader("🔥 Important Sensors (Correlation with Faults)")
    corr = df[sensor_cols + ["fault_detected"]].corr()["fault_detected"].drop("fault_detected").abs().sort_values(ascending=False)
    st.bar_chart(corr)

# ------------------ SENSOR TRENDS ------------------
elif page == "📊 Sensor Trends":
    st.title("📊 Sensor Trends Over Time")
    sensor = st.selectbox("Select Sensor", sensor_cols)
    fig = px.line(df, y=sensor, title=f"{sensor} Over Time")
    st.plotly_chart(fig, use_container_width=True)

# ------------------ REPORTS PAGE ------------------
elif page == "📑 Reports & Alerts":
    st.title("📑 Report Summary")
    total_faults = df["fault_detected"].sum()
    st.metric("🚨 Total Faults Detected", total_faults)

# ------------------ SETTINGS ------------------
elif page == "⚙️ Settings":
    st.title("⚙️ Settings")
    st.slider("Adjust Fault Threshold", 0.0, 1.0, 0.5)

st.markdown("<hr>", unsafe_allow_html=True)
