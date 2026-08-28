# model_utils.py
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix

def load_dataset(as_frame=True):
    data = load_breast_cancer(as_frame=as_frame)
    X = data.data
    y = data.target
    feature_names = list(X.columns) if as_frame else list(data.feature_names)
    return X, y, feature_names

def prepare_data(test_size=0.2, random_state=42):
    X, y, feature_names = load_dataset(as_frame=True)
    # simple train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)
    # scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    # convert back to DataFrame to preserve column names
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_names, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_names, index=X_test.index)
    return X_train_scaled, X_test_scaled, y_train.reset_index(drop=True), y_test.reset_index(drop=True), scaler, feature_names

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    try:
        y_proba = model.predict_proba(X_test)[:, 1]
    except Exception:
        # some models (SVM) may not have predict_proba unless probability=True
        y_proba = None
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None
    report = classification_report(y_test, y_pred, target_names=['malignant','benign'])
    cm = confusion_matrix(y_test, y_pred)
    return {"accuracy": acc, "roc_auc": auc, "report": report, "confusion_matrix": cm}
