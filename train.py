# train.py
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

from model_utils import prepare_data, evaluate_model

def train():
    X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data()
    print("Training data shape:", X_train.shape)
    models = {}

    # 1) Logistic Regression (with simple grid)
    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, solver='liblinear')
    lr_params = {'C':[0.01, 0.1, 1, 10]}
    lr_gs = GridSearchCV(lr, lr_params, cv=5, scoring='roc_auc')
    lr_gs.fit(X_train, y_train)
    models['logistic'] = lr_gs.best_estimator_
    print("LR best params:", lr_gs.best_params_)

    # 2) Random Forest
    print("Training Random Forest...")
    rf = RandomForestClassifier(random_state=42)
    rf_params = {'n_estimators':[50,100,200], 'max_depth':[None,5,10]}
    rf_gs = GridSearchCV(rf, rf_params, cv=5, scoring='roc_auc', n_jobs=-1)
    rf_gs.fit(X_train, y_train)
    models['rf'] = rf_gs.best_estimator_
    print("RF best params:", rf_gs.best_params_)

    # 3) SVM (probability=True for predict_proba)
    print("Training SVM...")
    svc = SVC(probability=True)
    svc_params = {'C':[0.1,1,10], 'kernel':['rbf','linear']}
    svc_gs = GridSearchCV(svc, svc_params, cv=5, scoring='roc_auc', n_jobs=-1)
    svc_gs.fit(X_train, y_train)
    models['svc'] = svc_gs.best_estimator_
    print("SVC best params:", svc_gs.best_params_)

    # Evaluate models and pick best (by roc_auc when available)
    results = {}
    for name, m in models.items():
        res = evaluate_model(m, X_test, y_test)
        results[name] = res
        print(f"=== {name} ===")
        print("Accuracy:", res['accuracy'])
        print("ROC AUC:", res['roc_auc'])
        print(res['report'])
        print("Confusion Matrix:\n", res['confusion_matrix'])

    # pick best by roc_auc (if None use accuracy)
    best_name = None
    best_score = -1
    for name, res in results.items():
        score = res['roc_auc'] if res['roc_auc'] is not None else res['accuracy']
        if score is None:
            continue
        if score > best_score:
            best_score = score
            best_name = name

    print("Best model:", best_name, "score:", best_score)
    best_model = models[best_name]

    # Save model and scaler
    os.makedirs('models', exist_ok=True)
    joblib.dump(best_model, 'models/best_model.joblib')
    joblib.dump(scaler, 'models/scaler.joblib')
    # Also save feature names
    joblib.dump(feature_names, 'models/feature_names.joblib')
    print("Saved best model and scaler to ./models/")

if __name__ == "__main__":
    train()
