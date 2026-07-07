"""
Refined training pipeline for the Bengaluru House Price model.

Improvements over the original notebook:
- Replaced the `category_encoders` dependency with sklearn's native
  OneHotEncoder(handle_unknown="ignore") inside a ColumnTransformer, so a
  location typed by a user at inference time that wasn't seen during
  training no longer crashes the app - it's just encoded as all-zeros.
- Added per-location outlier removal (in addition to the original global
  price-per-sqft trimming) - a well-known improvement for this dataset,
  since price/sqft varies wildly by neighbourhood and a single global cutoff
  under/over-corrects for many locations.
- Switched to Ridge regression (small L2 penalty) for a bit more stability
  once we one-hot encode ~240 locations.
- Persists the fitted pipeline + metrics + the list of valid locations (for
  the UI's dropdown) to `models/house_price_model.joblib`.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Bengaluru_House_Data.csv"
MODEL_PATH = ROOT / "models" / "house_price_model.joblib"


def convert_sqft_to_num(x):
    """Handle plain floats, 'a-b' ranges, and unit-suffixed strings ('34.46Sq. Meter')."""
    if isinstance(x, (int, float)):
        return x
    tokens = str(x).split("-")
    if len(tokens) == 2:
        try:
            return (float(tokens[0]) + float(tokens[1])) / 2
        except ValueError:
            return None
    try:
        return float(x)
    except ValueError:
        return None


def remove_price_per_sqft_outliers(df):
    """Remove outliers per-location instead of a single global cutoff."""
    out = []
    for _, sub in df.groupby("location"):
        mean, std = sub.price_per_sqft.mean(), sub.price_per_sqft.std()
        filtered = sub[
            (sub.price_per_sqft > (mean - std)) & (sub.price_per_sqft < (mean + std))
        ]
        out.append(filtered)
    return pd.concat(out, ignore_index=True)


def main():
    df = pd.read_csv(DATA_PATH)

    df = df.drop(columns=["area_type", "society", "balcony", "availability"])
    df = df.dropna()

    df["bedrooms"] = df["size"].apply(lambda x: int(str(x).split(" ")[0]))
    df = df.drop(columns=["size"])
    df = df[df["bedrooms"] <= 20]  # drop obvious data-entry errors

    df["total_sqft"] = df["total_sqft"].apply(convert_sqft_to_num)
    df = df.dropna(subset=["total_sqft"])

    # Sqft per bedroom sanity filter (catches e.g. 6 bedrooms in 600 sqft)
    df = df[~(df["total_sqft"] / df["bedrooms"] < 300)]

    df = df[df["bath"] < df["bedrooms"] + 2]  # bathrooms shouldn't dwarf bedrooms

    df["location"] = df["location"].apply(lambda x: x.strip())
    location_counts = df["location"].value_counts()
    rare_locations = location_counts[location_counts <= 10].index
    df["location"] = df["location"].apply(lambda x: "other" if x in rare_locations else x)

    df["price_per_sqft"] = df["price"] * 100000 / df["total_sqft"]
    df = remove_price_per_sqft_outliers(df)
    df = df.drop(columns=["price_per_sqft"])

    X = df[["location", "total_sqft", "bath", "bedrooms"]]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=10
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("location_ohe", OneHotEncoder(handle_unknown="ignore"), ["location"]),
        ],
        remainder="passthrough",  # total_sqft, bath, bedrooms pass through untouched
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "mae_lakhs": round(mean_absolute_error(y_test, y_pred), 2),
        "mape": round(mean_absolute_percentage_error(y_test, y_pred), 4),
        "r2": round(r2_score(y_test, y_pred), 4),
        "n_rows_after_cleaning": len(df),
    }
    print(json.dumps(metrics, indent=2))

    locations = sorted(df["location"].unique().tolist())

    artifact = {
        "model": model,
        "locations": locations,
        "ranges": {
            "total_sqft": (float(df.total_sqft.quantile(0.01)), float(df.total_sqft.quantile(0.99))),
            "bath": (int(df.bath.min()), int(df.bath.max())),
            "bedrooms": (int(df.bedrooms.min()), int(df.bedrooms.max())),
        },
        "metrics": metrics,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    print(f"\nSaved model artifact -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
