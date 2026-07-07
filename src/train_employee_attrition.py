"""
Train Employee Attrition Prediction Model
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "HR-Employee-Attrition.csv"
MODEL_PATH = ROOT / "models" / "attrition_model.joblib"

# ---------------------------------------------------------------------
# Columns to remove
# ---------------------------------------------------------------------

DROP_COLS = [
    "EmployeeCount",
    "EmployeeNumber",
    "Over18",
    "StandardHours",
    "JobLevel",
    "PerformanceRating",
    "YearsWithCurrManager",
    "YearsInCurrentRole",
    "TotalWorkingYears",
]

# ---------------------------------------------------------------------
# Load dataset
# ---------------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})

df = df.drop(columns=DROP_COLS)

X = df.drop("Attrition", axis=1)
y = df["Attrition"]

categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

# ---------------------------------------------------------------------
# Train/Test Split
# ---------------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# ---------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------

classifier = LogisticRegression(
    max_iter=3000,
    class_weight="balanced",
    solver="lbfgs",
    multi_class="auto",
    random_state=42,
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ]
)

pipeline.fit(X_train, y_train)

# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------

y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "roc_auc": roc_auc_score(y_test, y_prob),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    "classification_report": classification_report(
        y_test,
        y_pred,
        output_dict=True,
    ),
    "positive_rate_in_data": float(y.mean()),
}

print(json.dumps(metrics, indent=4))

# ---------------------------------------------------------------------
# UI metadata
# ---------------------------------------------------------------------

categorical_options = {
    col: sorted(df[col].dropna().unique().tolist())
    for col in categorical_cols
}

numerical_ranges = {
    col: {
        "min": float(df[col].min()),
        "max": float(df[col].max()),
        "median": float(df[col].median()),
    }
    for col in numerical_cols
}

artifact = {
    "model": pipeline,
    "categorical_cols": categorical_cols,
    "numerical_cols": numerical_cols,
    "categorical_options": categorical_options,
    "numerical_ranges": numerical_ranges,
    "metrics": metrics,
}

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(artifact, MODEL_PATH)

print(f"\nModel saved successfully:\n{MODEL_PATH}")