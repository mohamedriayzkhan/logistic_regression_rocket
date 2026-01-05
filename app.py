import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Rocket Launch Prediction", layout="centered")
st.title("🚀 Rocket Launch Success Prediction")

# Load model bundle
bundle = joblib.load("model.pkl")
model = bundle["model"]
encoders = bundle["encoders"]
feature_order = bundle["feature_order"]

st.write("Enter launch details:")

input_data = {}

for col in feature_order:
    if col in encoders:
        input_data[col] = st.selectbox(
            col.replace("_", " ").title(),
            encoders[col].classes_.tolist()
        )
    else:
        input_data[col] = st.number_input(
            col.replace("_", " ").title(),
            value=0.0
        )

# Create DataFrame
input_df = pd.DataFrame([input_data])

# Encode categorical inputs
for col, le in encoders.items():
    if col in input_df.columns:
        input_df[col] = le.transform(input_df[col])

# Ensure correct column order
input_df = input_df[feature_order]

if st.button("Predict Launch Outcome"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.success("✅ Launch Successful")
    else:
        st.error("❌ Launch Failed")

    st.write(f"Success Probability: **{probability * 100:.2f}%**")
