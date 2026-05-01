import streamlit as st
import joblib
import numpy as np

# Load model + encoders
model = joblib.load("model.pkl")
le_quota = joblib.load("le_quota.pkl")
le_gender = joblib.load("le_gender.pkl")
le_seat = joblib.load("le_seat.pkl")
le_target = joblib.load("le_target.pkl")

st.title("🎓 College Predictor (Rank Based)")

# Inputs
rank = st.number_input("Enter Rank", min_value=1)

quota = st.selectbox("Select Quota", le_quota.classes_)
gender = st.selectbox("Select Gender", le_gender.classes_)
seat = st.selectbox("Select Seat Type", le_seat.classes_)

# Predict
if st.button("Predict College"):

    q = le_quota.transform([quota])[0]
    g = le_gender.transform([gender])[0]
    s = le_seat.transform([seat])[0]

    prediction = model.predict([[rank, q, g, s]])

    result = le_target.inverse_transform(prediction)[0]

    st.success(f"Recommended: {result}")