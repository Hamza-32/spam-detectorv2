from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from sms_spam_pipeline import (
    classify_with_gemini,
    gemini_api_key_available,
    load_model_artifacts,
    predict_with_cnn_lstm_artifact,
    predict_with_local_model,
)


OUT_DIR = Path("results_updated")
MODEL_DIR = OUT_DIR / "models"
RESULTS_CSV = OUT_DIR / "results_summary.csv"
CHARTS = [
    ("Class Distribution", OUT_DIR / "01_class_distribution.png"),
    ("CNN-LSTM Training", OUT_DIR / "02_cnn_lstm_training.png"),
    ("Confusion Matrices", OUT_DIR / "03_confusion_matrices.png"),
    ("Performance Heatmap", OUT_DIR / "04_performance_heatmap.png"),
    ("Comparison Dashboard", OUT_DIR / "05_comparison_dashboard.png"),
]


def format_prediction_label(label: str | None) -> str:
    if label == "spam":
        return "Spam"
    if label == "ham":
        return "Ham"
    return "Unavailable"


def select_model_name(
    selected: str,
    models: dict[str, Any],
    metadata: dict[str, Any],
    cnn_available: bool,
) -> str | None:
    if selected != "Best available":
        return selected

    best = metadata.get("best_model")
    if best in models:
        return best
    if best == "CNN-LSTM" and cnn_available:
        return "CNN-LSTM"
    if models:
        return next(iter(models))
    if cnn_available:
        return "CNN-LSTM"
    return None


def load_results() -> pd.DataFrame | None:
    if not RESULTS_CSV.exists():
        return None
    return pd.read_csv(RESULTS_CSV)


def model_options(models: dict[str, Any], cnn_available: bool) -> list[str]:
    options = ["Best available"]
    options.extend(models.keys())
    if cnn_available:
        options.append("CNN-LSTM")
    options.append("Zero-Shot Gemini")
    return options


def predict_message(
    selected: str,
    message: str,
    models: dict[str, Any],
    metadata: dict[str, Any],
    cnn_available: bool,
) -> dict[str, Any]:
    model_name = select_model_name(selected, models, metadata, cnn_available)
    if not model_name:
        return {
            "label": None,
            "confidence": None,
            "status": "No saved model artifacts found.",
            "model": None,
        }

    if model_name == "Zero-Shot Gemini":
        result = classify_with_gemini(
            message,
            model=metadata.get("gemini_model", "gemini-2.5-flash-lite"),
        )
        result["model"] = model_name
        return result

    if model_name == "CNN-LSTM":
        result = predict_with_cnn_lstm_artifact(MODEL_DIR, message)
        result["model"] = model_name
        result["status"] = "Classified with saved CNN-LSTM artifact."
        return result

    result = predict_with_local_model(models[model_name], message)
    result["model"] = model_name
    result["status"] = "Classified with saved local model."
    return result


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="SMS Spam Detection", layout="wide")
    st.title("SMS Spam Detection Dashboard")

    try:
        models, metadata = load_model_artifacts(MODEL_DIR)
    except FileNotFoundError:
        models, metadata = {}, {}

    cnn_available = (MODEL_DIR / "cnn_lstm_torch.pt").exists()
    gemini_ready = gemini_api_key_available()

    status_cols = st.columns(3)
    status_cols[0].metric("Local models", "Ready" if models else "Missing")
    status_cols[1].metric("CNN-LSTM", "Ready" if cnn_available else "Missing")
    status_cols[2].metric("Gemini key", "Ready" if gemini_ready else "Missing")

    left, right = st.columns([0.9, 1.4], gap="large")

    with left:
        st.subheader("Live Prediction")
        message = st.text_area(
            "SMS message",
            value="Congratulations! You have won a free prize. Call now to claim your reward.",
            height=150,
        )
        selected = st.selectbox(
            "Model",
            model_options(models, cnn_available),
            index=0,
        )

        if st.button("Predict", type="primary", use_container_width=True):
            if not message.strip():
                st.warning("Enter an SMS message.")
            else:
                try:
                    result = predict_message(selected, message, models, metadata, cnn_available)
                    label = result.get("label")
                    confidence = result.get("confidence")
                    if label == "spam":
                        st.error(f"Prediction: {format_prediction_label(label)}")
                    elif label == "ham":
                        st.success(f"Prediction: {format_prediction_label(label)}")
                    else:
                        st.warning(format_prediction_label(label))

                    if confidence is not None:
                        st.metric("Confidence", f"{confidence * 100:.1f}%")
                    if result.get("probability_spam") is not None:
                        st.metric("Spam probability", f"{result['probability_spam'] * 100:.1f}%")
                    if result.get("model"):
                        st.caption(f"Model: {result['model']}")
                    if result.get("status"):
                        st.info(result["status"])
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

    with right:
        st.subheader("Model Results")
        results = load_results()
        if results is None:
            st.warning("No results CSV found. Run `python train_models.py --skip-gemini` first.")
        else:
            st.dataframe(results, use_container_width=True, hide_index=True)

    st.subheader("Saved Charts")
    available_charts = [(title, path) for title, path in CHARTS if path.exists()]
    if not available_charts:
        st.warning("No saved chart images found yet.")
    else:
        cols = st.columns(2)
        for idx, (title, path) in enumerate(available_charts):
            with cols[idx % 2]:
                st.image(str(path), caption=title, use_container_width=True)


if __name__ == "__main__":
    main()
