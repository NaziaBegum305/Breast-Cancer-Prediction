# predict.py
import joblib
import pandas as pd
import numpy as np
import argparse
from model_utils import load_dataset

def load_model_and_scaler():
    model = joblib.load('models/best_model.joblib')
    scaler = joblib.load('models/scaler.joblib')
    feature_names = joblib.load('models/feature_names.joblib')
    return model, scaler, feature_names

def predict_from_dataframe(df):
    model, scaler, feature_names = load_model_and_scaler()
    # ensure correct columns
    df = df[feature_names]
    # scale
    df_scaled = scaler.transform(df)
    preds = model.predict(df_scaled)
    try:
        proba = model.predict_proba(df_scaled)[:,1]
    except Exception:
        proba = None
    out = df.copy()
    out['prediction'] = preds
    if proba is not None:
        out['probability_malignant'] = proba
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, help='Path to CSV file with feature columns.')
    args = parser.parse_args()
    if args.csv:
        df = pd.read_csv(args.csv)
    else:
        # demo using sklearn sample row
        X, y, feature_names = load_dataset()
        df = X.head(5)
        print("Using sample dataset rows for demo.")

    result = predict_from_dataframe(df)
    print(result[['prediction','probability_malignant']].head())

if __name__ == "__main__":
    main()
