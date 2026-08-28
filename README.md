# Breast Cancer AI - Demo

## Setup

1. Create virtualenv (recommended)
   python -m venv venv
   source venv/bin/activate # Linux/macOS
   venv\Scripts\activate # Windows

2. Install packages
   pip install -r requirements.txt

## Train the models

python train.py

This will create a `models/` folder with:

- best_model.joblib
- scaler.joblib
- feature_names.joblib

## Run a CLI prediction

python predict.py

# or

python predict.py --csv path/to/your.csv

## Run the Streamlit app

streamlit run app.py

Open the URL printed by Streamlit (usually http://localhost:8501)
