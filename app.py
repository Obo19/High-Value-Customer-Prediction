# app.py — Simple HV Customer Predictor
# Run: streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ── Page setup ──
st.set_page_config(page_title="HV Predictor", layout="centered")

st.title("High-Value Customer Predictor")

# ── Load model ──
@st.cache_resource
def load_model():
    data = joblib.load("Oboire_best_model.pkl")
    return data["model"], data["scaler"], data["features"]

model, scaler, features = load_model()

LOG_COLS = ['Frequency', 'Monetary', 'TotalItems', 'AvgOrderValue', 'RevenuePerMonth']

# ── Inputs ──
st.header("Enter Customer Details")

Recency = st.number_input("Recency (days)", 1, 730, 30)
Frequency = st.number_input("Frequency", 1, 500, 10)
Monetary = st.number_input("Monetary (£)", 1.0, 100000.0, 500.0)
AvgOrderValue = st.number_input("Avg Order Value (£)", 1.0, 10000.0, 50.0)
ItemsPerOrder = st.number_input("Items per Order", 1, 200, 10)

RevenuePerMonth = st.number_input("Revenue per Month (£)", 0.0, 10000.0, 100.0)
ActiveMonths = st.number_input("Active Months", 1, 24, 6)
AvgUnitPrice = st.number_input("Avg Unit Price (£)", 0.1, 500.0, 3.5)
TotalItems = st.number_input("Total Items", 1, 10000, 100)
CancellationRate = st.slider("Cancellation Rate", 0.0, 1.0, 0.05)

# ── Predict ──
if st.button("Predict"):

    # Create dataframe
    data = pd.DataFrame([{
        'Recency': Recency,
        'Frequency': Frequency,
        'Monetary': Monetary,
        'AvgOrderValue': AvgOrderValue,
        'ItemsPerOrder': ItemsPerOrder,
        'RevenuePerMonth': RevenuePerMonth,
        'CancellationRate': CancellationRate,
        'ActiveMonths': ActiveMonths,
        'AvgUnitPrice': AvgUnitPrice,
        'TotalItems': TotalItems,
    }])

    # Transform
    for col in LOG_COLS:
        data[col] = np.log1p(data[col].clip(lower=0))

    data = data.fillna(0)

    # Scale + Predict
    X = scaler.transform(data[features])
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0][1]

    # ── Output ──
    st.subheader("Prediction Result")

    st.write(f"Probability of High-Value: **{prob:.2%}**")

    if pred == 1:
        st.success("High-Value Customer")
        st.write("→ Consider VIP offers, loyalty rewards, and premium targeting.")
    else:
        st.warning("Not High-Value Customer")
        st.write("→ Use discounts, re-engagement campaigns, and promotions.")