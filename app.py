"""Streamlit app for Diamond Dynamics: INR price prediction + K-Means segments."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
except ImportError:  # Plotly is listed in requirements.txt; this fallback keeps predictions usable.
    px = None

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = PROJECT_DIR / "artifacts"

NUMERIC_FEATURES = [
    "carat", "depth", "table", "x", "y", "z", "volume", "dimension_ratio",
    "carat_log1p", "x_log1p", "y_log1p", "z_log1p",
]
CATEGORICAL_FEATURES = ["cut", "color", "clarity", "carat_category"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CLUSTER_NUMERIC_FEATURES = NUMERIC_FEATURES
CLUSTER_CATEGORICAL_FEATURES = CATEGORICAL_FEATURES
CLUSTER_FEATURES = CLUSTER_NUMERIC_FEATURES + CLUSTER_CATEGORICAL_FEATURES

CUT_OPTIONS = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_OPTIONS = ["D", "E", "F", "G", "H", "I", "J"]
CLARITY_OPTIONS = ["IF", "VVS1", "VVS2", "VS1", "VS2", "SI1", "SI2", "I1"]

st.set_page_config(page_title="Diamond Dynamics", page_icon="💎", layout="wide")
st.title("💎 Diamond Dynamics")
st.subheader("Diamond price prediction and market segmentation")
st.caption(
    "An educational decision-support demo. Predictions are estimates based on the supplied dataset, "
    "not certified appraisals or financial advice."
)


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Engineer the same prediction-time features used in the Colab notebook."""
    out = frame.copy()
    out["volume"] = out["x"] * out["y"] * out["z"]
    denom = 2 * out["z"].replace(0, np.nan)
    out["dimension_ratio"] = (out["x"] + out["y"]) / denom
    out["dimension_ratio"] = out["dimension_ratio"].replace([np.inf, -np.inf], np.nan)
    out["dimension_ratio"] = out["dimension_ratio"].fillna(1.0)
    out["carat_category"] = np.select(
        [out["carat"] < 0.5, out["carat"] <= 1.5],
        ["Light", "Medium"],
        default="Heavy",
    )
    for col in ["carat", "x", "y", "z"]:
        out[f"{col}_log1p"] = np.log1p(np.maximum(out[col], 0))
    return out


@st.cache_resource(show_spinner="Loading trained models...")
def load_artifacts():
    required = [
        ARTIFACT_DIR / "best_price_model.pkl",
        ARTIFACT_DIR / "cluster_model_bundle.pkl",
        ARTIFACT_DIR / "best_model_overall.json",
        ARTIFACT_DIR / "cluster_names.json",
        ARTIFACT_DIR / "cluster_profiles.csv",
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        return None, missing

    price_bundle = joblib.load(ARTIFACT_DIR / "best_price_model.pkl")
    cluster_bundle = joblib.load(ARTIFACT_DIR / "cluster_model_bundle.pkl")
    with open(ARTIFACT_DIR / "best_model_overall.json", "r", encoding="utf-8") as f:
        overall_meta = json.load(f)
    with open(ARTIFACT_DIR / "cluster_names.json", "r", encoding="utf-8") as f:
        cluster_names = json.load(f)
    with open(ARTIFACT_DIR / "project_config.json", "r", encoding="utf-8") as f:
        project_config = json.load(f)
    profiles = pd.read_csv(ARTIFACT_DIR / "cluster_profiles.csv")

    ann_model = None
    ann_prep_bundle = None
    overall_is_ann = str(overall_meta.get("model_type", "")).lower() == "ann"
    if overall_is_ann:
        ann_path = ARTIFACT_DIR / "ann_model.keras"
        ann_prep_path = ARTIFACT_DIR / "ann_preprocessing_bundle.pkl"
        if ann_path.exists() and ann_prep_path.exists():
            try:
                import tensorflow as tf
                ann_model = tf.keras.models.load_model(ann_path)
                ann_prep_bundle = joblib.load(ann_prep_path)
            except Exception as exc:
                st.warning(f"Could not load the saved ANN ({exc}); using the best scikit-learn model instead.")

    payload = {
        "price_bundle": price_bundle,
        "cluster_bundle": cluster_bundle,
        "overall_meta": overall_meta,
        "cluster_names": cluster_names,
        "project_config": project_config,
        "profiles": profiles,
        "ann_model": ann_model,
        "ann_prep_bundle": ann_prep_bundle,
        "use_ann": ann_model is not None and ann_prep_bundle is not None,
    }
    return payload, []


artifacts, missing_files = load_artifacts()
if artifacts is None:
    st.error("Trained model files are missing. Run the Colab notebook from top to bottom first.")
    st.markdown("The final notebook cells create these required files in `artifacts/`:")
    for filename in missing_files:
        st.markdown(f"- `{filename}`")
    st.info("See README.md for the beginner step-by-step workflow. The notebook's last cells save and package the trained artifacts.")
    st.stop()

price_bundle = artifacts["price_bundle"]
cluster_bundle = artifacts["cluster_bundle"]
overall_meta = artifacts["overall_meta"]
cluster_names = artifacts["cluster_names"]
profiles = artifacts["profiles"]
project_config = artifacts["project_config"]
usd_to_inr = float(project_config.get("usd_to_inr", price_bundle.get("usd_to_inr", 92.88)))

with st.sidebar:
    st.header("About this project")
    st.write("**Price model:**", overall_meta.get("model_name", price_bundle.get("model_name", "Saved model")))
    st.write("**Market segments:**", int(cluster_bundle.get("selected_k", len(cluster_names))))
    st.write(f"**Fixed conversion rate:** 1 USD = ₹{usd_to_inr:,.2f}")
    st.caption("Changing the currency rate requires retraining so the training target and displayed assumptions remain consistent.")

st.markdown("### 1. Describe the diamond")
st.write("Enter the physical measurements and quality grades. Depth and table are included because they are available in the supplied dataset and can improve the prediction.")

with st.form("diamond_input_form"):
    left, middle, right = st.columns(3)
    with left:
        carat = st.number_input("Carat weight", min_value=0.10, max_value=5.10, value=0.70, step=0.01, format="%.2f")
        cut = st.selectbox("Cut quality", CUT_OPTIONS, index=CUT_OPTIONS.index("Ideal"))
        color = st.selectbox("Color grade", COLOR_OPTIONS, index=COLOR_OPTIONS.index("G"))
    with middle:
        clarity = st.selectbox("Clarity grade", CLARITY_OPTIONS, index=CLARITY_OPTIONS.index("VS1"))
        depth = st.number_input("Depth percentage", min_value=40.0, max_value=80.0, value=61.5, step=0.1, format="%.1f")
        table = st.number_input("Table percentage", min_value=40.0, max_value=80.0, value=57.0, step=0.1, format="%.1f")
    with right:
        x = st.number_input("Length x (mm)", min_value=0.1, max_value=15.0, value=5.70, step=0.01, format="%.2f")
        y = st.number_input("Width y (mm)", min_value=0.1, max_value=15.0, value=5.72, step=0.01, format="%.2f")
        z = st.number_input("Depth z (mm)", min_value=0.1, max_value=15.0, value=3.51, step=0.01, format="%.2f")

    price_clicked, cluster_clicked = st.columns(2)
    with price_clicked:
        predict_price = st.form_submit_button("Predict price in INR", type="primary", use_container_width=True)
    with cluster_clicked:
        predict_cluster = st.form_submit_button("Predict market segment", use_container_width=True)

input_row = pd.DataFrame([{
    "carat": float(carat),
    "cut": cut,
    "color": color,
    "clarity": clarity,
    "depth": float(depth),
    "table": float(table),
    "x": float(x),
    "y": float(y),
    "z": float(z),
}])
feature_row = add_engineered_features(input_row)

if predict_price:
    try:
        if artifacts["use_ann"]:
            ann_prep = artifacts["ann_prep_bundle"]
            ann_matrix = ann_prep["preprocessor"].transform(feature_row[ann_prep["model_features"]])
            ann_matrix = np.asarray(ann_matrix[:, ann_prep["selected_indices"]], dtype=np.float32)
            log_prediction = float(artifacts["ann_model"].predict(ann_matrix, verbose=0).reshape(-1)[0])
            estimate_inr = max(0.0, float(np.expm1(log_prediction)))
            model_used = overall_meta.get("model_name", "ANN (TensorFlow/Keras)")
        else:
            bundle = price_bundle
            matrix = bundle["preprocessor"].transform(feature_row[bundle["model_features"]])
            matrix = np.asarray(matrix[:, bundle["selected_indices"]], dtype=np.float32)
            log_prediction = float(bundle["estimator"].predict(matrix).reshape(-1)[0])
            estimate_inr = max(0.0, float(np.expm1(log_prediction)))
            model_used = bundle.get("model_name", "Best scikit-learn model")
        st.markdown("### Price prediction")
        c1, c2 = st.columns([2, 1])
        c1.metric("Estimated diamond price", f"₹{estimate_inr:,.0f}")
        c2.metric("Estimated price per carat", f"₹{estimate_inr / carat:,.0f}")
        st.caption(f"Model: {model_used}. Target prices were converted from USD to INR using the project's fixed rate of ₹{usd_to_inr:.2f}/USD.")
        st.caption("This is a model estimate; actual retail prices also depend on certification, seller, origin, fluorescence, and market conditions not represented in the input data.")
    except Exception as exc:
        st.error(f"Price prediction failed: {exc}")

if predict_cluster:
    try:
        cluster_matrix = cluster_bundle["preprocessor"].transform(feature_row[cluster_bundle["cluster_features"]])
        cluster_id = int(cluster_bundle["kmeans"].predict(cluster_matrix)[0])
        cluster_name = cluster_names.get(str(cluster_id), f"Market Segment {cluster_id}")
        st.markdown("### Market segment prediction")
        st.metric("Predicted cluster", f"Cluster {cluster_id}")
        st.subheader(cluster_name)
        match = profiles.loc[profiles["cluster_id"].astype(int) == cluster_id]
        if not match.empty:
            row = match.iloc[0]
            a, b, c = st.columns(3)
            a.metric("Diamonds in this segment", f"{int(row['diamond_count']):,}")
            b.metric("Mean historical price", f"₹{float(row['mean_price_inr']):,.0f}")
            c.metric("Median carat", f"{float(row['median_carat']):.2f}")
            st.write(
                f"Typical profile in the training data: most common cut **{row['most_common_cut']}**, "
                f"color **{row['most_common_color']}**, clarity **{row['most_common_clarity']}**."
            )
        st.caption("Cluster names are descriptive summaries derived from the training profiles; the numeric cluster IDs themselves are arbitrary.")
    except Exception as exc:
        st.error(f"Cluster prediction failed: {exc}")

st.divider()
st.markdown("### 2. Market insights from the training data")
if not profiles.empty:
    chart_profiles = profiles.copy()
    chart_profiles["cluster_id"] = chart_profiles["cluster_id"].astype(int)
    if px is not None:
        fig = px.bar(
            chart_profiles,
            x="cluster_name",
            y="mean_price_inr",
            hover_data=["diamond_count", "median_carat", "most_common_cut", "most_common_color", "most_common_clarity"],
            title="Mean price by market segment (profile only; price was not used to fit K-Means)",
            labels={"cluster_name": "Market segment", "mean_price_inr": "Mean price (INR)"},
        )
        fig.update_layout(xaxis_tickangle=-25)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(chart_profiles.set_index("cluster_name")["mean_price_inr"])
    display_columns = [c for c in [
        "cluster_id", "cluster_name", "diamond_count", "mean_price_inr", "median_price_inr",
        "mean_carat", "median_carat", "most_common_cut", "most_common_color", "most_common_clarity",
    ] if c in chart_profiles.columns]
    st.dataframe(chart_profiles[display_columns].round(2), use_container_width=True, hide_index=True)

pca_path = ARTIFACT_DIR / "cluster_pca_sample.csv"
if pca_path.exists() and px is not None:
    pca_sample = pd.read_csv(pca_path)
    st.markdown("#### PCA view of discovered segments")
    fig_pca = px.scatter(
        pca_sample,
        x="PC1", y="PC2", color="cluster_name",
        title="Two-dimensional PCA projection (sample of training diamonds)",
        opacity=0.65,
    )
    st.plotly_chart(fig_pca, use_container_width=True)

with st.expander("Model evaluation results"):
    comparison_path = ARTIFACT_DIR / "model_comparison.csv"
    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
        st.dataframe(comparison.round(3), use_container_width=True, hide_index=True)
    else:
        st.info("Run the notebook's model-training cells to generate model_comparison.csv.")

st.caption("Built for the Diamond Dynamics educational assignment. Source dataset: the supplied diamonds.csv file.")
