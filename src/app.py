import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(page_title="NeuroShield-AI Fraud Detection", layout="centered")
st.title("🛡️ NeuroShield-AI: Cyber Fraud Detection")
st.write("Enter the transaction details and check whether it is secure or fraudulent.")

# Load trained  models
try:
    iso_forest = joblib.load("models/iso_forest.pkl")
    xgb_model = joblib.load("models/xgb_fraud_model.pkl")
except Exception as e:
    st.error(f"Problem loading the model: {e}")

#Form for user input (7 actual columns for your data)
st.subheader("Transaction Details")

col1, col2 = st.columns(2)

with col1:
    transaction_amount = st.number_input("Transaction Amount(₹)", min_value=0.0, value=150.0)
    time_since_last_tx = st.number_input("Time since last transaction (Seconds)", min_value=0.0, value=3600.0)
    failed_login_attempts = st.number_input("Failed login attempt", min_value=0, max_value=20, value=0)
    device_trust_score = st.slider("Device Trust Score (0.1 - 1.0)", 0.1, 1.0, 0.85)

with col2:
    location_distance_km = st.number_input("Distance km", min_value=0.0, value=10.0)
    is_foreign_ip = st.selectbox("Is it a foreign IP?", [0, 1], format_func=lambda x: "YES (1)" if x == 1 else "NO (0)")
    is_night_tx = st.selectbox("Is it an overnight transaction?", [0, 1], format_func=lambda x: "YES (1)" if x == 1 else "NO (0)")

if st.button("Check for fraud (Predict)"):
    # Exactly the same 7 columns and the same order as in generate_data.py
    input_data = pd.DataFrame([[
        transaction_amount,
        time_since_last_tx,
        failed_login_attempts,
        device_trust_score,
        location_distance_km,
        is_foreign_ip,
        is_night_tx
    ]], columns=[
        'transaction_amount',
        'time_since_last_tx',
        'failed_login_attempts',
        'device_trust_score',
        'location_distance_km',
        'is_foreign_ip',
        'is_night_tx'
    ])
    
    # 1. First, calculate the `anomaly_score` using Isolation Forest.
    input_data['anomaly_score'] = iso_forest.decision_function(input_data)
    
    # 2. Then, obtain the final predictions and probabilities from XGBoost.
    prediction = xgb_model.predict(input_data)[0]
    fraud_prob = xgb_model.predict_proba(input_data)[0][1] * 100
    
    st.markdown("---")
    if prediction == 1:
        st.error(f"🚨 WARNING: This is a suspicious (FRAUD) transaction! (Possibility of fraud: {fraud_prob:.2f}%)")
    else:
        st.success(f"✅ Safe: This transaction is normal. (Possibility of fraud: {fraud_prob:.2f}%)")