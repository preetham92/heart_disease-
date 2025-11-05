# app.py
# Streamlit prediction-only UI. No training UI.
# Reads artifacts via backend.py (no external API calls required).

import streamlit as st
import backend as be

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️", layout="wide")
st.title("❤️ Heart Disease: Prediction Web App")
st.caption("Prediction-Model.")

art = be.get_artifacts()
if art["model"] is None or art["scaler"] is None or art["feature_cols"] is None:
    st.error(
        "Artifacts not found. Place your saved files here:\n"
        "- best_heart_disease_model.pkl (or artifacts/best_heart_disease_model.pkl)\n"
        "- scaler.pkl (or artifacts/scaler.pkl)\n"
        "Optional: artifacts/feature_columns.json (only needed if scaler.feature_names_in_ is missing)"
    )
    st.stop()

feature_cols = art["feature_cols"]
defaults = art.get("numeric_defaults", {})

st.subheader("Enter features")
with st.form("predict_form"):
    user_input = {}
    cols = st.columns(2)
    for i, col in enumerate(feature_cols):
        default_val = float(defaults.get(col, 0.0))
        user_input[col] = cols[i % 2].number_input(col, value=default_val, step=0.1, format="%.4f")
    threshold = st.slider("Decision threshold (probability ≥ threshold -> predict 1)", 0.0, 1.0, 0.5, 0.01)
    submitted = st.form_submit_button("Predict")

if submitted:
    try:
        X = be.preprocess_for_inference(user_input)
        X_scaled = art["scaler"].transform(X)
        if hasattr(art["model"], "predict_proba"):
            proba = float(art["model"].predict_proba(X_scaled)[0][1])
        else:
            # Fallback if predict_proba is unavailable
            pred_raw = art["model"].decision_function(X_scaled) if hasattr(art["model"], "decision_function") else art["model"].predict(X_scaled)
            proba = float(1 / (1 + 2.718281828**(-pred_raw)) if hasattr(art["model"], "decision_function") else (pred_raw if hasattr(pred_raw, "__float__") else float(pred_raw[0])))
        pred = int(proba >= threshold)
        st.success(f"Probability of heart disease: {proba:.3f}")
        st.info(f"Prediction (threshold {threshold:.2f}): {'1 (disease)' if pred == 1 else '0 (no disease)'}")
    except Exception as e:
        st.error(f"Prediction error: {e}")

st.markdown("---")
m = art.get("metrics", {})
if m:
    st.subheader("Training metrics (if provided)")
    st.json(m)