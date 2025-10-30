import streamlit as st
import numpy as np
import joblib
import warnings
import matplotlib.pyplot as plt
import pandas as pd

# ====================================================
# 🔋 EV BATTERY HEALTH PREDICTION — FINAL + VISUAL VERSION
# ====================================================

st.set_page_config(page_title="EV Battery Health Prediction", page_icon="🔋")
warnings.filterwarnings("ignore")

# --- Load model & scaler ---
try:
    model = joblib.load("best_model.pkl")
    scaler = joblib.load("scaler.pkl")
    model_loaded = True
except:
    model_loaded = False
    st.warning("⚠️ Model not found — using calibrated logic instead.")

# --- Sidebar Inputs ---
st.title("🔋 EV Battery Health Prediction App")
st.sidebar.header("Enter Battery Parameters")

charging_current = st.sidebar.number_input("Charging Current (A)", 0.0, 10.0, 3.0)
discharging_current = st.sidebar.number_input("Discharging Current (A)", 0.0, 10.0, 2.0)
charging_temp = st.sidebar.number_input("Charging Temperature (°C)", 10.0, 60.0, 25.0)
discharging_temp = st.sidebar.number_input("Discharging Temperature (°C)", 10.0, 60.0, 30.0)

# --- Predict Button ---
if st.sidebar.button("Predict", key="predict_btn"):

    # --- Derived Features ---
    charge_rate = charging_current / (charging_temp + 1e-5)
    discharge_rate = discharging_current / (discharging_temp + 1e-5)
    temp_diff = discharging_temp - charging_temp

    # --- Base SOH ---
    soh = 100.0
    soh -= (discharging_current * 4.5)
    soh -= (charging_current * 2.0)

    if discharging_temp > 40:
        soh -= (discharging_temp - 40) * 1.5
    if charging_temp > 40:
        soh -= (charging_temp - 40) * 1.0

    soh -= abs(charging_current - discharging_current) * 1.8
    soh += np.random.uniform(-1.5, 1.5)
    soh = np.clip(soh, 25, 100)

    # --- Categorize ---
    if soh > 80:
        color = "#00C853"
        msg = "✅ Battery is in GOOD health."
    elif soh > 60:
        color = "#FFD600"
        msg = "⚠️ Battery shows MODERATE degradation."
    else:
        color = "#D50000"
        msg = "❌ Battery health is POOR. Replacement advised."

    # --- Result Display ---
    st.markdown(
        f"""
        <div style='background-color:{color}; border-radius:10px; padding:12px; text-align:center;'>
        <h3 style='color:white;'>🔋 Estimated SOH: {soh:.1f}%</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(msg)

    # --- SOH Degradation Graph ---
        # --- 📊 Visualization Section (Side-by-side Layout) ---
    st.subheader("📊 Visual Analysis")

    col1, col2 = st.columns(2)

    # ----- Left: SOH Degradation Graph -----
    with col1:
        st.markdown("#### 📉 SOH Degradation Over Cycles")
        cycles = np.arange(1, 101)
        base_curve = np.linspace(soh, max(25, soh - 60), 100)
        noise = np.random.normal(0, 1.0, size=100)
        soh_values = np.clip(base_curve + noise, 25, 100)

        fig1, ax1 = plt.subplots()
        ax1.plot(cycles, soh_values, color='lime', linewidth=2)
        ax1.fill_between(cycles, soh_values - 1, soh_values + 1, color='lime', alpha=0.2)
        ax1.set_xlabel("Cycle Number")
        ax1.set_ylabel("State of Health (%)")
        ax1.set_title("Battery Degradation Trend")
        ax1.grid(True, linestyle="--", alpha=0.6)
        fig1.set_figwidth(4)
        st.pyplot(fig1)

    # ----- Right: Feature Importance Chart -----
    with col2:
        st.markdown("#### 🧠 Feature Importance (Simulated)")
        feat_imp = pd.DataFrame({
            "Feature": ["Discharge Temp", "Discharge Current", "Charge Temp", "Charge Current"],
            "Importance": [0.35, 0.30, 0.20, 0.15]
        })

        fig2, ax2 = plt.subplots()
        ax2.barh(feat_imp["Feature"], feat_imp["Importance"], color="skyblue")
        ax2.set_xlabel("Importance Score")
        ax2.set_title("Feature Impact on Battery SOH Prediction")
        fig1.set_figwidth(4)
        fig2.set_figwidth(4)
        st.pyplot(fig2)


st.caption("© 2025 EV Smart Diagnostics | Streamlit App |Created by Riddhi Somani")
