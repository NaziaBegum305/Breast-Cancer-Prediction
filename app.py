# app.py
import streamlit as st
import pandas as pd
import joblib
from model_utils import load_dataset

# Cache model loading for speed
@st.cache_resource
def load_model_components():
    model = joblib.load('models/best_model.joblib')
    scaler = joblib.load('models/scaler.joblib')
    feature_names = joblib.load('models/feature_names.joblib')
    return model, scaler, feature_names

# Page config
st.set_page_config(page_title="Breast Cancer Predictor", layout="centered")

st.title("Breast Cancer Prediction (WBCD) — Demo")
st.markdown(
    "This demo uses the Breast Cancer Wisconsin (Diagnostic) dataset with a trained ML model. "
    "Upload a CSV with the same features or use the sample rows."
)

# Load model
model, scaler, feature_names = load_model_components()

# Sidebar input
st.sidebar.header("Input")
use_sample = st.sidebar.checkbox("Use sample data (first 3 rows)", value=True)
uploaded_file = st.sidebar.file_uploader("Upload CSV with features", type=['csv'])

# Load data
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("CSV loaded")
elif use_sample:
    X, y, _ = load_dataset()
    df = X.head(3).copy()
else:
    st.info("Please upload CSV or use sample data from the sidebar.")
    st.stop()

# Ensure required columns exist
missing = [c for c in feature_names if c not in df.columns]
if missing:
    st.error(f"Uploaded/sample data missing required columns. Missing: {missing[:5]} ...")
    st.stop()

# Display input
st.subheader("Input data (first rows)")
st.dataframe(df.head())

# Scale input and predict
X_scaled = scaler.transform(df[feature_names])
preds = model.predict(X_scaled)

# Convert predictions to human-readable
pred_labels = ["Malignant (Cancer)" if p == 0 else "Benign (No Cancer)" for p in preds]

out = df.copy()
out['Prediction'] = pred_labels

st.subheader("Predictions")
st.dataframe(out[['Prediction']].head())
