"""
ML Model Hub — Streamlit interface for three models:
  1. Heart Disease Risk   (RandomForest, models/heart_disease_model.joblib)
  2. House Price          (Ridge,        models/house_price_model.joblib)
  3. Employee Attrition   (LogisticReg,  models/attrition_model.joblib)

Each artifact is a dict written by the train_*.py scripts, containing the
fitted pipeline plus enough metadata (feature ranges/options, metrics) that
this app never needs to touch the raw CSVs or re-train anything.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

# --------------------------------------------------------------------------
# Page config + dark theme
# --------------------------------------------------------------------------

st.set_page_config(
    page_title="ML Model Hub",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

DARK_CSS = """
<style>
:root {
    --bg: #0e1117;
    --panel: #161b22;
    --panel-border: #262d3a;
    --accent: #6c5ce7;
    --accent-2: #00cec9;
    --text: #e6e6e6;
    --text-dim: #9aa4b2;
    --good: #2ecc71;
    --bad: #e74c3c;
}

.stApp {
    background-color: var(--bg);
    color: var(--text);
}

section[data-testid="stSidebar"] {
    background-color: var(--panel);
    border-right: 1px solid var(--panel-border);
}

h1, h2, h3, h4 {
    color: var(--text) !important;
}

.card {
    background-color: var(--panel);
    border: 1px solid var(--panel-border);
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}

.metric-row { display: flex; gap: 1rem; flex-wrap: wrap; }

.metric-box {
    background-color: var(--panel);
    border: 1px solid var(--panel-border);
    border-radius: 12px;
    padding: 0.9rem 1.2rem;
    flex: 1;
    min-width: 140px;
    text-align: center;
}

.metric-box .label { color: var(--text-dim); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }
.metric-box .value { font-size: 1.6rem; font-weight: 700; color: var(--accent-2); }

.result-good { color: var(--good); font-weight: 700; }
.result-bad { color: var(--bad); font-weight: 700; }

.stButton>button {
    background-color: var(--accent);
    color: white;
    border-radius: 10px;
    border: none;
    padding: 0.6rem 1.4rem;
    font-weight: 600;
}
.stButton>button:hover { background-color: #5847c9; color: white; }

hr { border-color: var(--panel-border); }
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)

PLOTLY_TEMPLATE = "plotly_dark"


def metric_row(items):
    """items: list of (label, value) tuples -> renders a row of dark metric cards."""
    html = '<div class="metric-row">'
    for label, value in items:
        html += (
            f'<div class="metric-box"><div class="label">{label}</div>'
            f'<div class="value">{value}</div></div>'
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def gauge(value_pct, title, low_color="#2ecc71", high_color="#e74c3c"):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value_pct,
            number={"suffix": "%", "font": {"color": "#e6e6e6"}},
            title={"text": title, "font": {"color": "#9aa4b2", "size": 14}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#9aa4b2"},
                "bar": {"color": "#6c5ce7"},
                "bgcolor": "#161b22",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 33], "color": "#1c3d2e"},
                    {"range": [33, 66], "color": "#3d3a1c"},
                    {"range": [66, 100], "color": "#3d1c1c"},
                ],
            },
        )
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        height=260,
        margin=dict(l=20, r=20, t=50, b=10),
    )
    return fig


@st.cache_resource
def load_artifact(filename):
    path = MODELS_DIR / filename
    if not path.exists():
        return None
    return joblib.load(path)


# --------------------------------------------------------------------------
# Sidebar navigation
# --------------------------------------------------------------------------

st.sidebar.title("🧠 ML Model Hub")
page = st.sidebar.radio(
    "Choose a model",
    ["Heart Disease Risk", "House Price Prediction", "Employee Attrition Risk"],
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "Each model is a pre-trained scikit-learn pipeline loaded from "
    "`models/*.joblib`. Predictions run entirely in this app."
)


# ==========================================================================
# 1. HEART DISEASE RISK
# ==========================================================================

def heart_disease_page():
    st.title("❤️ Heart Disease Risk — 10-Year CHD Prediction")
    artifact = load_artifact("heart_disease_model.joblib")
    if artifact is None:
        st.error("`models/heart_disease_model.joblib` not found. Run `train_heart_disease.py` first.")
        return

    model = artifact["model"]
    features = artifact["features"]
    feature_meta = artifact["feature_meta"]
    metrics = artifact["metrics"]

    tab_predict, tab_info = st.tabs(["🔮 Predict", "📊 Model Info"])

    with tab_predict:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Patient details")
        cols = st.columns(3)
        inputs = {}
        for i, col in enumerate(features):
            meta = feature_meta[col]
            target_col = cols[i % 3]
            with target_col:
                if meta["binary"]:
                    choice = st.selectbox(col, ["No", "Yes"], key=f"hd_{col}")
                    inputs[col] = 1 if choice == "Yes" else 0
                else:
                    lo, hi, med = meta["min"], meta["max"], meta["median"]
                    step = 1.0 if float(hi).is_integer() and float(lo).is_integer() else 0.1
                    inputs[col] = st.slider(
                        col, min_value=float(lo), max_value=float(hi),
                        value=float(med), step=step, key=f"hd_{col}",
                    )
        st.markdown("</div>", unsafe_allow_html=True)

        predict_clicked = st.button("Predict CHD Risk", key="hd_predict")

    if predict_clicked:
        X = pd.DataFrame([inputs])[features]
        proba = float(model.predict_proba(X)[0, 1])
        pred = int(proba >= 0.5)

        with tab_predict:
            st.markdown("---")
            result_class = "result-bad" if pred else "result-good"
            result_text = "Elevated Risk" if pred else "Low Risk"
            st.markdown(
                f'<h3>Result: <span class="{result_class}">{result_text}</span></h3>',
                unsafe_allow_html=True,
            )

            c1, c2 = st.columns([1, 1])
            with c1:
                st.plotly_chart(gauge(round(proba * 100, 1), "10-Year CHD Probability"), use_container_width=True)

            with c2:
                # Feature importance from the fitted RandomForest
                rf = model.named_steps.get("randomforestclassifier")
                if rf is not None and hasattr(rf, "feature_importances_"):
                    imp_df = pd.DataFrame(
                        {"feature": features, "importance": rf.feature_importances_}
                    ).sort_values("importance", ascending=True).tail(10)
                    fig = px.bar(
                        imp_df, x="importance", y="feature", orientation="h",
                        title="Top drivers of CHD risk (model-wide)",
                        color="importance", color_continuous_scale="Purples",
                    )
                    fig.update_layout(
                        template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)", height=260,
                        margin=dict(l=10, r=10, t=50, b=10), coloraxis_showscale=False,
                    )
                    st.plotly_chart(fig, use_container_width=True)

            # Patient value vs population median, for numeric features
            numeric_feats = [f for f in features if not feature_meta[f]["binary"]]
            comp_df = pd.DataFrame({
                "feature": numeric_feats,
                "patient": [inputs[f] for f in numeric_feats],
                "population median": [feature_meta[f]["median"] for f in numeric_feats],
            })
            comp_long = comp_df.melt(id_vars="feature", var_name="series", value_name="value")
            fig2 = px.bar(
                comp_long, x="feature", y="value", color="series", barmode="group",
                title="Patient values vs. population median",
                color_discrete_map={"patient": "#6c5ce7", "population median": "#00cec9"},
            )
            fig2.update_layout(
                template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)", height=320,
                margin=dict(l=10, r=10, t=50, b=10),
            )
            st.plotly_chart(fig2, use_container_width=True)

    with tab_info:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Held-out test set performance")
        metric_row([
            ("Accuracy", f"{metrics['accuracy']:.1%}"),
            ("ROC-AUC", f"{metrics['roc_auc']:.3f}"),
            ("Positive rate", f"{metrics['positive_rate_in_data']:.1%}"),
        ])
        st.caption(f"Best params: {metrics.get('best_params', {})}")
        st.markdown("</div>", unsafe_allow_html=True)


# ==========================================================================
# 2. HOUSE PRICE PREDICTION
# ==========================================================================

def house_price_page():
    st.title("🏠 Bengaluru House Price Prediction")
    artifact = load_artifact("house_price_model.joblib")
    if artifact is None:
        st.error("`models/house_price_model.joblib` not found. Run `train_house_price.py` first.")
        return

    model = artifact["model"]
    locations = artifact["locations"]
    ranges = artifact["ranges"]
    metrics = artifact["metrics"]

    tab_predict, tab_info = st.tabs(["🔮 Predict", "📊 Model Info"])

    with tab_predict:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Property details")
        c1, c2 = st.columns(2)
        with c1:
            location = st.selectbox("Location", locations)
            sqft_lo, sqft_hi = ranges["total_sqft"]
            total_sqft = st.slider(
                "Total sqft", min_value=float(sqft_lo), max_value=float(sqft_hi),
                value=float((sqft_lo + sqft_hi) / 2),
            )
        with c2:
            bath_lo, bath_hi = ranges["bath"]
            bath = st.slider("Bathrooms", min_value=int(bath_lo), max_value=int(bath_hi), value=int((bath_lo + bath_hi) // 2))
            bed_lo, bed_hi = ranges["bedrooms"]
            bedrooms = st.slider("Bedrooms", min_value=int(bed_lo), max_value=int(bed_hi), value=int((bed_lo + bed_hi) // 2))
        st.markdown("</div>", unsafe_allow_html=True)

        predict_clicked = st.button("Predict Price", key="hp_predict")

    if predict_clicked:
        X = pd.DataFrame([{
            "location": location, "total_sqft": total_sqft, "bath": bath, "bedrooms": bedrooms,
        }])
        pred_price = float(model.predict(X)[0])

        with tab_predict:
            st.markdown("---")
            st.markdown(
                f'<h3>Estimated Price: <span class="result-good">₹ {pred_price:,.2f} Lakhs</span></h3>',
                unsafe_allow_html=True,
            )

            c1, c2 = st.columns([1, 1])
            with c1:
                # Sensitivity curve: price vs sqft, holding other inputs fixed
                sqft_range = np.linspace(sqft_lo, sqft_hi, 30)
                sweep_df = pd.DataFrame({
                    "location": location, "total_sqft": sqft_range,
                    "bath": bath, "bedrooms": bedrooms,
                })
                sweep_price = model.predict(sweep_df)
                fig = px.line(
                    x=sqft_range, y=sweep_price,
                    labels={"x": "Total sqft", "y": "Predicted price (Lakhs)"},
                    title=f"Price sensitivity to size — {location}",
                )
                fig.add_scatter(
                    x=[total_sqft], y=[pred_price], mode="markers",
                    marker=dict(size=12, color="#00cec9"), name="Your input",
                )
                fig.update_traces(line_color="#6c5ce7", selector=dict(mode="lines"))
                fig.update_layout(
                    template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", height=320,
                    margin=dict(l=10, r=10, t=50, b=10), showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

            with c2:
                # Effect of bedroom count, holding size/location/bath fixed
                bed_range = list(range(int(bed_lo), int(bed_hi) + 1))
                bed_df = pd.DataFrame({
                    "location": location, "total_sqft": total_sqft,
                    "bath": bath, "bedrooms": bed_range,
                })
                bed_price = model.predict(bed_df)
                fig2 = px.bar(
                    x=bed_range, y=bed_price,
                    labels={"x": "Bedrooms (BHK)", "y": "Predicted price (Lakhs)"},
                    title="Price by bedroom count (same size/location)",
                    color=bed_price, color_continuous_scale="Purples",
                )
                fig2.update_layout(
                    template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", height=320,
                    margin=dict(l=10, r=10, t=50, b=10), coloraxis_showscale=False,
                )
                st.plotly_chart(fig2, use_container_width=True)

    with tab_info:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Held-out test set performance")
        metric_row([
            ("MAE", f"₹{metrics['mae_lakhs']:.2f}L"),
            ("MAPE", f"{metrics['mape']:.1%}"),
            ("R²", f"{metrics['r2']:.3f}"),
            ("Rows used", f"{metrics['n_rows_after_cleaning']:,}"),
        ])
        st.markdown("</div>", unsafe_allow_html=True)


# ==========================================================================
# 3. EMPLOYEE ATTRITION RISK
# ==========================================================================

def attrition_page():
    st.title("🧑‍💼 Employee Attrition Risk")
    artifact = load_artifact("attrition_model.joblib")
    if artifact is None:
        st.error("`models/attrition_model.joblib` not found. Run `train_employee_attrition.py` first.")
        return

    model = artifact["model"]
    categorical_cols = artifact["categorical_cols"]
    numerical_cols = artifact["numerical_cols"]
    categorical_options = artifact["categorical_options"]
    numerical_ranges = artifact["numerical_ranges"]
    metrics = artifact["metrics"]

    tab_predict, tab_info = st.tabs(["🔮 Predict", "📊 Model Info"])

    with tab_predict:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Employee profile")
        inputs = {}

        st.markdown("**Categorical attributes**")
        cat_cols_ui = st.columns(3)
        for i, col in enumerate(categorical_cols):
            with cat_cols_ui[i % 3]:
                inputs[col] = st.selectbox(col, categorical_options[col], key=f"att_{col}")

        st.markdown("**Numerical attributes**")
        num_cols_ui = st.columns(3)
        for i, col in enumerate(numerical_cols):
            rng = numerical_ranges[col]
            with num_cols_ui[i % 3]:
                lo, hi, med = rng["min"], rng["max"], rng["median"]
                is_int_like = float(lo).is_integer() and float(hi).is_integer() and float(med).is_integer()
                if is_int_like:
                    inputs[col] = st.slider(col, int(lo), int(hi), int(med), key=f"att_{col}")
                else:
                    inputs[col] = st.slider(col, float(lo), float(hi), float(med), key=f"att_{col}")
        st.markdown("</div>", unsafe_allow_html=True)

        predict_clicked = st.button("Predict Attrition Risk", key="att_predict")

    if predict_clicked:
        X = pd.DataFrame([inputs])[categorical_cols + numerical_cols]
        proba = float(model.predict_proba(X)[0, 1])
        pred = int(proba >= 0.5)

        with tab_predict:
            st.markdown("---")
            result_class = "result-bad" if pred else "result-good"
            result_text = "Likely to Leave" if pred else "Likely to Stay"
            st.markdown(
                f'<h3>Result: <span class="{result_class}">{result_text}</span></h3>',
                unsafe_allow_html=True,
            )

            c1, c2 = st.columns([1, 1])
            with c1:
                st.plotly_chart(gauge(round(proba * 100, 1), "Attrition Probability"), use_container_width=True)

            with c2:
                # Global feature importance from logistic regression coefficients
                try:
                    preprocessor = model.named_steps["preprocessor"]
                    classifier = model.named_steps["classifier"]
                    feat_names = preprocessor.get_feature_names_out()
                    coefs = classifier.coef_[0]
                    coef_df = pd.DataFrame({"feature": feat_names, "coef": coefs})
                    coef_df["abs_coef"] = coef_df["coef"].abs()
                    top = coef_df.sort_values("abs_coef", ascending=True).tail(10)
                    fig = px.bar(
                        top, x="coef", y="feature", orientation="h",
                        title="Top factors driving attrition (model-wide)",
                        color="coef", color_continuous_scale="RdBu", color_continuous_midpoint=0,
                    )
                    fig.update_layout(
                        template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)", height=320,
                        margin=dict(l=10, r=10, t=50, b=10), coloraxis_showscale=False,
                    )
                    st.plotly_chart(fig, use_container_width=True)
                except Exception:
                    st.info("Feature importance unavailable for this model version.")

            # Employee's numeric values vs population median
            comp_df = pd.DataFrame({
                "feature": numerical_cols,
                "employee": [inputs[c] for c in numerical_cols],
                "population median": [numerical_ranges[c]["median"] for c in numerical_cols],
            })
            comp_long = comp_df.melt(id_vars="feature", var_name="series", value_name="value")
            fig2 = px.bar(
                comp_long, x="feature", y="value", color="series", barmode="group",
                title="Employee values vs. population median",
                color_discrete_map={"employee": "#6c5ce7", "population median": "#00cec9"},
            )
            fig2.update_layout(
                template=PLOTLY_TEMPLATE, paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)", height=340,
                margin=dict(l=10, r=10, t=50, b=10), xaxis_tickangle=-30,
            )
            st.plotly_chart(fig2, use_container_width=True)

    with tab_info:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Held-out test set performance")
        metric_row([
            ("Accuracy", f"{metrics['accuracy']:.1%}"),
            ("ROC-AUC", f"{metrics['roc_auc']:.3f}"),
            ("Positive rate", f"{metrics['positive_rate_in_data']:.1%}"),
        ])
        st.markdown("</div>", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------

if page == "Heart Disease Risk":
    heart_disease_page()
elif page == "House Price Prediction":
    house_price_page()
else:
    attrition_page()
