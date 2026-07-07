"""
Refined training pipeline for the Framingham 10-Year CHD Risk model.

Improvements over the original notebook:
- Removed the extra `imblearn` dependency (RandomOverSampler) in favor of
  `class_weight="balanced"`, which achieves the same goal (making the model
  pay attention to the minority/CHD class) without an extra package to install
  at deployment time.
- Wrapped preprocessing + model in a single sklearn Pipeline so the exact
  same imputation is guaranteed at inference time.
- Tuned hyperparameters with GridSearchCV (ROC-AUC, since this is an
  imbalanced medical classification problem where plain accuracy is
  misleading).
- Persists the fitted pipeline + evaluation metrics + input schema to
  `models/heart_disease_model.joblib` so the Streamlit interface never has
  to re-train anything.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "framingham.csv"
MODEL_PATH = ROOT / "models" / "heart_disease_model.joblib"

FEATURES = [
    "male", "age", "education", "currentSmoker", "cigsPerDay", "BPMeds",
    "prevalentStroke", "prevalentHyp", "diabetes", "totChol", "sysBP",
    "diaBP", "BMI", "heartRate", "glucose",
]
TARGET = "TenYearCHD"


def main():
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df[TARGET]

    # 80/20 train/test split, stratified since CHD-positive is a minority (~15%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(random_state=42, class_weight="balanced"),
    )

    param_grid = {
        "randomforestclassifier__n_estimators": [200, 400],
        "randomforestclassifier__max_depth": [6, 10, 16, None],
        "randomforestclassifier__min_samples_leaf": [1, 3, 5],
    }

    search = GridSearchCV(
        pipeline, param_grid=param_grid, cv=5, scoring="roc_auc", n_jobs=-1
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "best_params": search.best_params_,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True
        ),
        "positive_rate_in_data": round(float(y.mean()), 4),
    }

    print(json.dumps(metrics, indent=2))

    # Feature metadata used to auto-build sensible input widgets in the UI
    feature_meta = {}
    for col in FEATURES:
        feature_meta[col] = {
            "min": float(np.nanmin(df[col])),
            "max": float(np.nanmax(df[col])),
            "median": float(np.nanmedian(df[col])),
            "binary": sorted(df[col].dropna().unique().tolist()) in ([0, 1], [0.0, 1.0]),
        }

    artifact = {
        "model": best_model,
        "features": FEATURES,
        "feature_meta": feature_meta,
        "metrics": metrics,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    print(f"\nSaved model artifact -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
