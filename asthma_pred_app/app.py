import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from PIL import Image

st.set_page_config(page_title="Asthma Prediction", page_icon="🫁", layout="wide")

st.title("Asthma Prediction Result")

# Load model
MODELS_DIR = Path("models")
model_blob = joblib.load(MODELS_DIR / "model_pipeline.pkl")
pipeline = model_blob["pipeline"]
feature_order = model_blob["feature_order"]
metrics = model_blob.get("metrics", {})

with st.sidebar:
    st.header("Model Info")
    if metrics:
        st.write(f"**AUC**: {metrics.get('test_auc', 0):.2f}%")
        st.write(f"**Accuracy**: {metrics.get('test_accuracy', 0):.2f}%")
        st.caption("AUC/Accuracy from hold-out test set. Not a medical diagnosis.")

st.subheader("Enter Patient Details")

# Build a dynamic form from feature types
example = {}
for col in feature_order:
    example[col] = None

# sensible defaults/ranges; you can adjust based on domain knowledge
def input_for(col):
    if 'Age' in col:
        return st.number_input(col, min_value=0, max_value=120, value=30)
    if 'BMI' in col:
        return st.number_input(col, min_value=10.0, max_value=60.0, value=22.5, step=0.1)
    if 'Medication_Adherence' in col:
        return st.number_input(col, min_value=0.0, max_value=1.0, value=0.8, step=0.05)
    if 'Number_of_ER_Visits' in col:
        return st.number_input(col, min_value=0, max_value=50, value=0, step=1)
    if 'Peak_Expiratory_Flow' in col:
        return st.number_input(col, min_value=50.0, max_value=900.0, value=400.0, step=1.0)
    if 'FeNO_Level' in col:
        return st.number_input(col, min_value=1.0, max_value=200.0, value=25.0, step=0.5)

    # Likely categorical
    # Provide some common options; Streamlit will still accept free text
    options = {
        "Gender": ["Male", "Female", "Other"],
        "Smoking_Status": ["Never", "Former", "Current"],
        "Allergies": ["None", "Dust", "Pollen", "Pets", "Food", "Multiple"],
        "Air_Pollution_Level": ["Low", "Moderate", "High", "Severe"],
        "Physical_Activity_Level": ["Low", "Moderate", "High"],
        "Occupation_Type": ["Office", "Industrial", "Outdoor", "Student", "Other"],
        "Comorbidities": ["None", "Diabetes", "Hypertension", "COPD", "Multiple"],
    }
    if col in options:
        return st.selectbox(col, options[col])
    if col == "Family_History":
        return st.selectbox(col, [0,1], help="0: No family history of asthma, 1: Has family history")
    # fallback text
    return st.text_input(col, "")

with st.form("input_form"):
    inputs = {}
    for col in feature_order:
        inputs[col] = input_for(col)
    submitted = st.form_submit_button("Test")

if submitted:
    # to DataFrame
    X_input = pd.DataFrame([inputs])[feature_order]
    proba = pipeline.predict_proba(X_input)[:, 1][0]
    pred = int(proba >= 0.5)

    col1, col2 = st.columns([1,1])
    with col1:
        if pred == 0:
            st.image("assets/result_negative.png", use_column_width=True)
            st.markdown(
                "<span style='color: #0b8a33; font-weight: 700;'>Based on our prediction, the outcome is: Most possibly, you don't have Asthma.</span>",
                unsafe_allow_html=True,
            )
        else:
            st.image("assets/result_positive.png", use_column_width=True)
            st.markdown(
                "<span style='color: #c1121f; font-weight: 700;'>Based on our prediction, the outcome is: You are most likely having Asthma. Please pay a visit to your doctor for a specific diagnosis.</span>",
                unsafe_allow_html=True,
            )
    with col2:
        st.write(f"The probability of the above prediction is **{proba*100:.2f}%**.")
        st.caption("The prediction is based on our machine learning model.")
        st.info("This tool is for educational purposes only and is **not** a medical diagnosis.")

    with st.expander("See the raw inputs"):
        st.json(inputs)

else:
    st.caption("Fill the form and click **Test** to see your result.")    
