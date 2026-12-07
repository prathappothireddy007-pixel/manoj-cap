"""Main Streamlit Application — Student Placement Prediction Using Naive Bayes Classifier.

Course: UBA5312 – Probabilistic Methods and Linear Algebra (SIMATS Engineering)
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    ALL_FEATURES,
    CLEAN_CSV_PATH,
    DATASET_SOURCE_LABELS,
    METRICS_JSON_PATH,
    MODEL_BUNDLE_PATH,
    MODEL_VERSION,
    RAW_CSV_PATH,
)
from src.data_collection import collect_and_store_data, load_collected_data
from src.database import init_database
from src.evaluation import evaluate_model
from src.model import load_model_bundle, train_naive_bayes_model
from src.preprocessing import clean_dataset
from src.ui_pages_analysis import (
    render_about_project_page,
    render_model_training_page,
    render_performance_analysis_page,
    render_prediction_history_page,
    render_skill_recommendations_page,
)
from src.ui_pages_core import (
    render_dataset_management_page,
    render_overview_page,
    render_prediction_page,
    render_student_data_page,
)
from src.ui_styles import apply_custom_theme

st.set_page_config(
    page_title="Student Placement Prediction | Naive Bayes (UBA5312)",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def bootstrap_application_assets() -> tuple[pd.DataFrame, pd.DataFrame, dict | None, dict | None]:
    """Ensure SQLite DB, demonstration dataset, trained Naive Bayes model, and metrics exist."""
    init_database()

    needs_rebuild = (
        not MODEL_BUNDLE_PATH.exists()
        or not CLEAN_CSV_PATH.exists()
        or not RAW_CSV_PATH.exists()
        or not METRICS_JSON_PATH.exists()
    )

    bundle = None
    metrics = None
    if not needs_rebuild:
        try:
            bundle = load_model_bundle(MODEL_BUNDLE_PATH)
            cleaned_df = pd.read_csv(CLEAN_CSV_PATH)
            if bundle.get("model_version") != MODEL_VERSION or not all(
                c in cleaned_df.columns for c in ALL_FEATURES
            ):
                needs_rebuild = True
        except Exception:
            needs_rebuild = True

    if needs_rebuild:
        raw_df = collect_and_store_data(n_samples=1000)
        cleaned_df, clean_report = clean_dataset(raw_df)
        bundle = train_naive_bayes_model(
            cleaned_df,
            dataset_name=RAW_CSV_PATH.name,
            dataset_source="synthetic_demo",
            clean_report=clean_report,
        )
        metrics = evaluate_model(bundle, cleaned_df=cleaned_df)
    else:
        active_path = Path(st.session_state.get("active_dataset_path", str(RAW_CSV_PATH)))
        raw_df = pd.read_csv(active_path) if active_path.exists() else load_collected_data(source="csv")
        cleaned_df = pd.read_csv(CLEAN_CSV_PATH)
        with open(METRICS_JSON_PATH, encoding="utf-8") as f:
            metrics = json.load(f)

    # Prefer fresh session-state model if retrained during current session
    if "bundle_cache" in st.session_state:
        bundle = st.session_state["bundle_cache"]
    if "metrics_cache" in st.session_state:
        metrics = st.session_state["metrics_cache"]
    if "cleaned_cache" in st.session_state:
        cleaned_df = st.session_state["cleaned_cache"]

    return raw_df, cleaned_df, bundle, metrics


NAV_ITEMS = [
    ("Overview", "📊"),
    ("Student Data", "🗂️"),
    ("Placement Prediction", "🔮"),
    ("Dataset Management", "📁"),
    ("Model Training", "⚙️"),
    ("Performance Analysis", "📈"),
    ("Skill Recommendations", "🎯"),
    ("Prediction History", "🕒"),
    ("About Project", "📘"),
]


def main() -> None:
    dark_mode = st.sidebar.toggle("Dark Mode", value=False, key="ui_dark_mode")
    apply_custom_theme(dark_mode=dark_mode)

    st.sidebar.markdown("## 🎓 Placement AI")
    st.sidebar.caption("UBA5312 • Naive Bayes Classifier")

    labels = [f"{icon}  {name}" for name, icon in NAV_ITEMS]
    selected_label = st.sidebar.radio(
        "Navigation",
        labels,
        label_visibility="collapsed",
    )
    selected_page = selected_label.split("  ", 1)[1]

    raw_df, cleaned_df, bundle, metrics = bootstrap_application_assets()

    st.sidebar.divider()
    if bundle:
        src = bundle.get("dataset_source", "synthetic_demo")
        st.sidebar.success(f"Model Ready: **{bundle.get('model_version', MODEL_VERSION)}**")
        st.sidebar.caption(f"Data: {DATASET_SOURCE_LABELS.get(src, src)}")
        if metrics:
            st.sidebar.caption(f"Test Accuracy: **{metrics['accuracy']*100:.2f}%** | AUC: **{metrics['roc_auc']:.3f}**")
    else:
        st.sidebar.warning("Model Not Trained")

    st.sidebar.caption(
        "Educational decision-support tool. Predictions are statistical estimates, not employment guarantees."
    )

    ctx = {
        "dark_mode": dark_mode,
        "raw_df": raw_df,
        "cleaned_df": cleaned_df,
        "bundle": bundle,
        "metrics": metrics,
    }

    page_handlers = {
        "Overview": render_overview_page,
        "Student Data": render_student_data_page,
        "Placement Prediction": render_prediction_page,
        "Dataset Management": render_dataset_management_page,
        "Model Training": render_model_training_page,
        "Performance Analysis": render_performance_analysis_page,
        "Skill Recommendations": render_skill_recommendations_page,
        "Prediction History": render_prediction_history_page,
        "About Project": render_about_project_page,
    }
    page_handlers[selected_page](ctx)


if __name__ == "__main__":
    main()
