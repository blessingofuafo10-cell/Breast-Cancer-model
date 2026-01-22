import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("model/breast_cancer_rf_model.pkl")

st.title("🧬 Breast Cancer Prediction System")
st.write("Random Forest Classification Model")

# User inputs
mean_radius = st.number_input("Mean Radius", min_value=0.0)
mean_texture = st.number_input("Mean Texture", min_value=0.0)
mean_perimeter = st.number_input("Mean Perimeter", min_value=0.0)
mean_area = st.number_input("Mean Area", min_value=0.0)
mean_concavity = st.number_input("Mean Concavity", min_value=0.0)
mean_compactness = st.number_input("Mean Compactness", min_value=0.0)

if st.button("Predict"):
    input_data = np.array([
        mean_radius,
        mean_texture,
        mean_perimeter,
        mean_area,
        mean_concavity,
        mean_compactness
    ]).reshape(1, -1)

    prediction = model.predict(input_data)[0]

    if prediction == 0:
        st.error("🔴 Malignant (Cancer Detected)")
    else:
        st.success("🟢 Benign (No Cancer Detected)")
