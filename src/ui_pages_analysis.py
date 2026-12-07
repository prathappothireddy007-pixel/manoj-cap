"""Analysis & Academic Streamlit UI pages: Model Training, Performance, Recommendations, History, About."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import (
    ALL_FEATURES,
    DATASET_SOURCE_LABELS,
    FEATURE_METADATA,
    MODEL_BUNDLE_PATH,
    MODEL_VERSION,
    RAW_CSV_PATH,
)
from src.database import (
    delete_prediction_record,
    get_latest_model_run,
    list_prediction_history,
    list_student_records,
)
from src.evaluation import evaluate_model
from src.model import train_naive_bayes_model
from src.predictor import format_prediction_report_markdown
from src.preprocessing import clean_dataset, validate_dataset_for_training
from src.recommendations import generate_personalized_recommendations
from src.ui_charts import (
    chart_confusion_matrix,
    chart_evaluation_metrics_bar,
    chart_feature_factors,
    chart_gaussian_pdf_curves,
    chart_roc_curve,
)
from src.ui_styles import render_hero, render_kpi_card


def render_model_training_page(ctx: dict[str, Any]) -> None:
    """Module 2: Interactive Preprocessing, Model Training & Gaussian Curve Explorer."""
    dark_mode = ctx["dark_mode"]
    bundle: dict[str, Any] | None = ctx["bundle"]
    latest_run = get_latest_model_run()

    render_hero(
        "Module 2 — Interactive Preprocessing & Naive Bayes Training",
        "Select features, adjust stratified train/test splits, run live training, and inspect learned Gaussian probability distributions.",
    )

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_kpi_card(
            "Model Persistence",
            "Saved" if MODEL_BUNDLE_PATH.exists() else "Not Saved",
            MODEL_BUNDLE_PATH.name,
        )
    with s2:
        render_kpi_card("Model Version", (bundle or {}).get("model_version", "N/A"), "GaussianNB")
    with s3:
        trained_at = (latest_run or {}).get("trained_at") or (bundle or {}).get("trained_at") or "Never"
        render_kpi_card("Latest Training", trained_at.split(" ")[0], trained_at)
    with s4:
        src = (bundle or {}).get("dataset_source", "synthetic_demo")
        render_kpi_card("Dataset Source", DATASET_SOURCE_LABELS.get(src, src), (bundle or {}).get("dataset_name", ""))

    st.markdown("### 1. Interactive Training Configuration")
    c_left, c_right = st.columns(2)
    dataset_choice = c_left.selectbox(
        "Training Data Source",
        [
            "Active Dataset (Raw / Imported CSV)",
            "Student Records Database (SQLite)",
        ],
    )
    test_pct = c_right.slider("Test Split Size (%)", min_value=15, max_value=40, value=20, step=5)

    if dataset_choice == "Student Records Database (SQLite)":
        source_df = list_student_records()
        dataset_name = "student_records (SQLite)"
        dataset_source = "student_db"
    else:
        active_path = Path(st.session_state.get("active_dataset_path", str(RAW_CSV_PATH)))
        source_df = pd.read_csv(active_path) if active_path.exists() else ctx["raw_df"]
        dataset_name = st.session_state.get("active_dataset_name", active_path.name)
        dataset_source = st.session_state.get("active_dataset_source", "synthetic_demo")

    usable_features = [c for c in ALL_FEATURES if c in source_df.columns]

    f_col1, f_col2 = st.columns(2)
    sel_mode_label = f_col1.selectbox(
        "Feature Selection Strategy (Training Split Only)",
        ["Auto (ANOVA p < 0.05)", "All Selected Features", "Top-K Features"],
    )
    sel_mode = {"Auto (ANOVA p < 0.05)": "auto", "All Selected Features": "all", "Top-K Features": "top_k"}[sel_mode_label]
    top_k = f_col2.slider("Top-K (when Top-K selected)", 3, max(3, len(usable_features)), min(8, max(3, len(usable_features))))

    chosen_candidates = st.multiselect(
        "Candidate Features Included in Pipeline",
        usable_features,
        default=usable_features,
        format_func=lambda c: FEATURE_METADATA[c]["label"] if c in FEATURE_METADATA else c,
    )

    is_valid, issues = validate_dataset_for_training(source_df, feature_cols=chosen_candidates)
    _, clean_report = clean_dataset(source_df, feature_cols=chosen_candidates, save_path=None)

    st.markdown("### 2. Live Preprocessing Audit")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Original Dataset Size", clean_report.initial_rows)
    p2.metric("Missing Values Detected", clean_report.missing_values_detected)
    p3.metric("Duplicates Removed", clean_report.duplicates_removed)
    p4.metric("Invalid Values Flagged", clean_report.out_of_range_values_detected)

    p5, p6, p7, p8 = st.columns(4)
    p5.metric("Cleaned Dataset Size", clean_report.final_rows)
    est_test = int(round(clean_report.final_rows * (test_pct / 100.0)))
    p6.metric("Training Split Size", clean_report.final_rows - est_test)
    p7.metric("Testing Split Size", est_test)
    p8.metric("Dataset Readiness", clean_report.readiness_status)

    if not is_valid:
        for err in issues:
            st.error(err)

    b1, b2 = st.columns(2)
    train_clicked = b1.button(
        "Train Model",
        type="primary",
        use_container_width=True,
        disabled=(not is_valid) or st.session_state.get("is_training", False),
    )
    retrain_clicked = b2.button(
        "Retrain Model",
        type="secondary",
        use_container_width=True,
        disabled=(not is_valid) or st.session_state.get("is_training", False),
    )

    if train_clicked or retrain_clicked:
        st.session_state["is_training"] = True
        progress = st.progress(0, text="Step 1/4: Executing structural data cleaning...")
        try:
            cleaned_df, final_report = clean_dataset(source_df, feature_cols=chosen_candidates)
            progress.progress(35, text="Step 2/4: Stratified split & training-only feature selection...")
            new_bundle = train_naive_bayes_model(
                cleaned_df,
                feature_cols=chosen_candidates,
                test_size=test_pct / 100.0,
                selection_mode=sel_mode,
                top_k_features=top_k if sel_mode == "top_k" else None,
                dataset_name=dataset_name,
                dataset_source=dataset_source,
                clean_report=final_report,
            )
            progress.progress(75, text="Step 3/4: Evaluating Gaussian Naive Bayes on unseen test set...")
            new_metrics = evaluate_model(new_bundle, cleaned_df=cleaned_df)
            progress.progress(100, text="Step 4/4: Model bundle & metrics persisted.")

            st.session_state["bundle_cache"] = new_bundle
            st.session_state["metrics_cache"] = new_metrics
            st.session_state["cleaned_cache"] = cleaned_df
            st.success(
                f"Trained **{MODEL_VERSION}** on {new_bundle['train_size']} rows! "
                f"Unseen Test Accuracy: **{new_metrics['accuracy']*100:.2f}%** | "
                f"ROC-AUC: **{new_metrics['roc_auc']:.3f}**."
            )
        except Exception as exc:
            st.error(f"Training failed: {exc}")
        finally:
            st.session_state["is_training"] = False

    active_bundle = st.session_state.get("bundle_cache", bundle)
    if active_bundle:
        st.divider()
        st.markdown("### 3. Probabilistic Methods & Interactive Gaussian Distribution Explorer")
        st.latex(r"P(C \mid \mathbf{x}) = \frac{P(\mathbf{x} \mid C)\,P(C)}{P(\mathbf{x})}")

        # Interactive Gaussian PDF curve selector
        trained_feats = active_bundle["selected_features"]
        selected_curve_feat = st.selectbox(
            "Inspect Learned Gaussian Probability Density Curves N(mu, sigma^2) for Feature:",
            trained_feats,
            format_func=lambda c: FEATURE_METADATA[c]["label"] if c in FEATURE_METADATA else c,
        )
        last_stu_val = (
            float(st.session_state["last_prediction_input"][selected_curve_feat])
            if "last_prediction_input" in st.session_state
            and selected_curve_feat in st.session_state["last_prediction_input"]
            else None
        )
        st.plotly_chart(
            chart_gaussian_pdf_curves(
                active_bundle["gaussian_params"],
                selected_curve_feat,
                student_val=last_stu_val,
                dark_mode=dark_mode,
            ),
            use_container_width=True,
        )

        with st.expander("Mathematical Concepts, Vectors & Matrices (UBA5312)", expanded=False):
            m_c1, m_c2 = st.columns(2)
            with m_c1:
                st.markdown(
                    """
                    - **Prior Probability $P(C)$**: Baseline class proportion learned from training data.
                    - **Likelihood $P(\\mathbf{x} \\mid C)$**: Product of class-conditional feature densities assuming conditional independence.
                    - **Posterior Probability $P(C \\mid \\mathbf{x})$**: Normalized class probability given observed student vector $\\mathbf{x}$.
                    """
                )
            with m_c2:
                st.markdown(
                    f"""
                    - **Feature Vector $\\mathbf{{x}} \\in \\mathbb{{R}}^{{{len(trained_feats)}}}$**: Single student's attribute vector.
                    - **Dataset Matrix $\\mathbf{{X}} \\in \\mathbb{{R}}^{{{active_bundle['train_size']} \\times {len(trained_feats)}}}$**: Training feature matrix (identifiers excluded).
                    - **Log-Sum-Exp Stability**: Computations run in log-space to avoid floating-point underflow.
                    """
                )

        pr1, pr2, pr3 = st.columns(3)
        pr1.metric("Prior P(Placed)", f"{active_bundle['priors']['Placed']:.4f}")
        pr2.metric("Prior P(Not Placed)", f"{active_bundle['priors']['Not Placed']:.4f}")
        pr3.metric("5-Fold CV Accuracy", f"{active_bundle['cv_accuracy_mean']*100:.2f}%")

        st.markdown("**Learned Class-Specific Means & Variances**")
        st.dataframe(active_bundle["gaussian_params"], use_container_width=True, hide_index=True)


def render_performance_analysis_page(ctx: dict[str, Any]) -> None:
    """Module 3: Unseen Test Evaluation & Live Decision Threshold Explorer."""
    dark_mode = ctx["dark_mode"]
    bundle: dict[str, Any] | None = ctx["bundle"]
    metrics: dict[str, Any] | None = ctx["metrics"]

    render_hero(
        "Performance Analysis — Unseen Test Set & Threshold Explorer",
        "Inspect held-out test metrics and interactively adjust the classification probability threshold to explore Precision vs. Recall trade-offs.",
    )

    if not bundle or not metrics:
        st.warning("No evaluation results found. Please train the Naive Bayes model first.")
        return

    src = metrics.get("dataset_source", "synthetic_demo")
    if src == "synthetic_demo":
        st.info(
            "Demonstration Data Notice: Metrics are evaluated on a held-out split of the "
            "**Synthetic Demonstration Dataset**. Upload real institutional records in Dataset Management to evaluate real cohorts."
        )

    # Interactive Decision Threshold Explorer using actual unseen X_test probabilities
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]
    y_prob = bundle["pipeline"].predict_proba(X_test)[:, 1]

    t_col1, t_col2 = st.columns([2.5, 1])
    threshold = t_col1.slider(
        "Interactive Decision Threshold P(Placed | X) >= Threshold",
        min_value=0.15,
        max_value=0.85,
        value=0.50,
        step=0.05,
        help="Default Bayes classification threshold is 0.50. Adjust to inspect Precision vs. Recall trade-offs.",
    )
    if t_col2.button("Reset to 0.50 Default", use_container_width=True):
        threshold = 0.50

    y_pred_thresh = (y_prob >= threshold).astype(int)
    cm_live = confusion_matrix(y_test, y_pred_thresh, labels=[0, 1])
    tn, fp, fn, tp = (int(cm_live[0, 0]), int(cm_live[0, 1]), int(cm_live[1, 0]), int(cm_live[1, 1]))
    acc_live = float(accuracy_score(y_test, y_pred_thresh))
    prec_live = float(precision_score(y_test, y_pred_thresh, zero_division=0))
    rec_live = float(recall_score(y_test, y_pred_thresh, zero_division=0))
    f1_live = float(f1_score(y_test, y_pred_thresh, zero_division=0))

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Accuracy", f"{acc_live*100:.2f}%", f"Test n = {len(y_test)}")
    with k2:
        render_kpi_card("Precision", f"{prec_live*100:.2f}%", f"Threshold = {threshold:.2f}")
    with k3:
        render_kpi_card("Recall", f"{rec_live*100:.2f}%", f"Threshold = {threshold:.2f}")
    with k4:
        render_kpi_card("F1-Score", f"{f1_live*100:.2f}%", "Harmonic mean")
    with k5:
        render_kpi_card("ROC-AUC", f"{metrics['roc_auc']:.3f}", f"5-Fold CV: {metrics['cv_accuracy_mean']*100:.1f}%")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(chart_confusion_matrix(cm_live.tolist(), dark_mode), use_container_width=True)
    with c2:
        st.plotly_chart(chart_roc_curve(metrics, dark_mode), use_container_width=True)

    cm1, cm2, cm3, cm4 = st.columns(4)
    cm1.metric("True Positives (TP)", tp, "Placed correctly predicted")
    cm2.metric("True Negatives (TN)", tn, "Not Placed correctly predicted")
    cm3.metric("False Positives (FP)", fp, "Not Placed predicted Placed")
    cm4.metric("False Negatives (FN)", fn, "Placed predicted Not Placed")

    live_metrics_chart = dict(
        metrics,
        accuracy=acc_live,
        precision=prec_live,
        recall=rec_live,
        f1_score=f1_live,
    )
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(chart_evaluation_metrics_bar(live_metrics_chart, dark_mode), use_container_width=True)
    with c4:
        st.plotly_chart(chart_feature_factors(bundle["feature_ranking"], dark_mode), use_container_width=True)

    st.markdown("### Classification Report (Default 0.50 Threshold)")
    rep = metrics.get("classification_report", {})
    rep_rows = []
    for label in ["Not Placed", "Placed", "macro avg", "weighted avg"]:
        if label in rep:
            rep_rows.append(
                {
                    "Class / Average": label,
                    "Precision": round(rep[label]["precision"], 4),
                    "Recall": round(rep[label]["recall"], 4),
                    "F1-Score": round(rep[label]["f1-score"], 4),
                    "Support": int(rep[label]["support"]),
                }
            )
    st.dataframe(pd.DataFrame(rep_rows), use_container_width=True, hide_index=True)


def render_skill_recommendations_page(ctx: dict[str, Any]) -> None:
    """Personalized Skill Recommendations & Interactive Preparation Checklist."""
    render_hero(
        "Personalized Skill Recommendations & Preparation Advisor",
        "Actionable, priority-ranked preparation advice and an interactive progress checklist tailored to the student profile.",
    )

    history_df = list_prediction_history()
    db_df = list_student_records()

    source_opt = st.radio(
        "Choose Student Profile Source",
        ["Latest Prediction Profile", "Existing Student from Database", "Custom Profile Sliders"],
        horizontal=True,
    )

    profile: dict[str, Any] = {f: FEATURE_METADATA[f]["default"] for f in ALL_FEATURES}
    profile_label = "Default Profile"

    if source_opt == "Latest Prediction Profile":
        if "last_prediction_input" in st.session_state:
            profile.update(st.session_state["last_prediction_input"])
            stu = st.session_state.get("last_prediction_student", {})
            profile_label = f"Latest Session Prediction ({stu.get('student_name') or stu.get('student_id') or 'Anonymous'})"
        elif not history_df.empty:
            row = history_df.iloc[0]
            profile.update(json.loads(row["input_features_json"]))
            profile_label = f"{row['prediction_id']} ({row['student_name']})"
        else:
            st.info("No recent prediction found; showing default profile.")

    elif source_opt == "Existing Student from Database":
        if db_df.empty:
            st.info("Student database is empty.")
        else:
            sel_id = st.selectbox("Select Student ID", db_df["student_id"].astype(str).tolist())
            row = db_df[db_df["student_id"].astype(str) == sel_id].iloc[0]
            for f in ALL_FEATURES:
                if f in row and pd.notna(row[f]):
                    profile[f] = float(row[f])
            profile_label = f"{sel_id} ({row.get('student_name', '')})"

    else:
        c1, c2, c3, c4 = st.columns(4)
        profile["cgpa"] = c1.slider("CGPA", 0.0, 10.0, float(profile["cgpa"]), 0.1, key="rec_cgpa")
        profile["active_backlogs"] = c2.number_input("Active Backlogs", 0, 15, int(profile["active_backlogs"]), key="rec_back")
        profile["aptitude_score"] = c3.slider("Aptitude Score", 0.0, 100.0, float(profile["aptitude_score"]), 1.0, key="rec_apt")
        profile["attendance"] = c4.slider("Attendance (%)", 0.0, 100.0, float(profile["attendance"]), 1.0, key="rec_att")

        c5, c6, c7, c8 = st.columns(4)
        profile["technical_skills"] = c5.slider("Technical Skills", 1, 10, int(profile["technical_skills"]), key="rec_tech")
        profile["programming_skills"] = c6.slider("Programming Skills", 1, 10, int(profile["programming_skills"]), key="rec_prog")
        profile["communication_skills"] = c7.slider("Communication Skills", 1, 10, int(profile["communication_skills"]), key="rec_comm")
        profile["problem_solving"] = c8.slider("Problem Solving", 1, 10, int(profile["problem_solving"]), key="rec_ps")

        c9, c10, c11, c12 = st.columns(4)
        profile["academic_marks"] = c9.slider("Academic Marks (%)", 0.0, 100.0, float(profile["academic_marks"]), 1.0, key="rec_marks")
        profile["internships"] = c10.number_input("Internships", 0, 6, int(profile["internships"]), key="rec_int")
        profile["certifications"] = c11.number_input("Certifications", 0, 12, int(profile["certifications"]), key="rec_cert")
        profile["projects"] = c12.number_input("Projects", 0, 15, int(profile["projects"]), key="rec_proj")
        profile_label = "Custom Interactive Profile"

    st.markdown(f"### Recommendations for: **{profile_label}**")
    advisor = generate_personalized_recommendations(profile)
    st.info(advisor["disclaimer"])

    for rec in advisor["recommendations"]:
        badge_cls = f"badge-{rec['priority'].lower()}"
        st.markdown(
            f"""
            <div class="kpi-card">
                <span class="{badge_cls}">{rec['priority']} Priority</span>
                <strong style="margin-left: 8px; font-size: 1.05rem;">{rec['area']}</strong>
                <div class="kpi-sub">Current: <b>{rec['current']}</b> &rarr; Recommended Target: <b>{rec['target']}</b></div>
                <p style="margin: 0.45rem 0 0 0;">{rec['action']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Interactive Placement Preparation Checklist")
    checked_count = 0
    for idx, item in enumerate(advisor["checklist"]):
        if st.checkbox(item, key=f"prep_chk_{idx}"):
            checked_count += 1
    pct = int(round(checked_count / len(advisor["checklist"]) * 100))
    st.progress(pct / 100.0, text=f"Checklist Completion: {checked_count}/{len(advisor['checklist'])} ({pct}%)")


def render_prediction_history_page(ctx: dict[str, Any]) -> None:
    """Persistent Prediction History with Search, Filter, Delete, CSV Export, and Report Download."""
    render_hero(
        "Prediction History — Persistent Audit Log",
        "Search, filter, inspect, export, or download formatted reports for all stored student placement predictions.",
    )

    f1, f2 = st.columns([2, 1])
    search_q = f1.text_input("Search by Prediction ID, Student ID, or Name", placeholder="e.g. PRED- or 1924")
    status_filter = f2.selectbox("Filter by Predicted Outcome", ["All", "Likely Placed", "Likely Not Placed"])

    history_df = list_prediction_history(search=search_q, status_filter=status_filter)
    st.caption(f"Found {len(history_df)} stored prediction record(s) in SQLite.")

    if history_df.empty:
        st.info("No prediction history records match your filter. Click **Predict Placement** on the Prediction page to save a record.")
        return

    display_df = history_df.copy()
    display_df["placed_prob_%"] = (display_df["placed_probability"] * 100.0).round(2)
    display_df["not_placed_prob_%"] = (display_df["not_placed_probability"] * 100.0).round(2)

    st.dataframe(
        display_df[
            [
                "prediction_id",
                "student_id",
                "student_name",
                "predicted_status",
                "placed_prob_%",
                "not_placed_prob_%",
                "model_version",
                "created_at",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Export Prediction History (CSV)",
        data=history_df.to_csv(index=False).encode("utf-8"),
        file_name="prediction_history_export.csv",
        mime="text/csv",
    )

    st.divider()
    st.markdown("### Inspect Individual Prediction & Download Report")
    selected_pid = st.selectbox("Select Prediction ID", history_df["prediction_id"].tolist())
    sel_row = history_df[history_df["prediction_id"] == selected_pid].iloc[0]
    features_dict = json.loads(sel_row["input_features_json"])

    d1, d2, d3 = st.columns(3)
    d1.metric("Predicted Outcome", sel_row["predicted_status"])
    d2.metric("P(Placed | X)", f"{sel_row['placed_probability']*100:.2f}%")
    d3.metric("Timestamp", sel_row["created_at"])

    st.json(features_dict)

    report_md = format_prediction_report_markdown(
        prediction_id=sel_row["prediction_id"],
        student_id=sel_row["student_id"],
        student_name=sel_row["student_name"],
        input_features=features_dict,
        predicted_status=sel_row["predicted_status"],
        placed_prob=float(sel_row["placed_probability"]),
        not_placed_prob=float(sel_row["not_placed_probability"]),
        model_version=sel_row["model_version"],
        timestamp=sel_row["created_at"],
    )

    act1, act2 = st.columns(2)
    with act1:
        st.download_button(
            "Download Individual Report (.md)",
            data=report_md.encode("utf-8"),
            file_name=f"{selected_pid}_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with act2:
        if st.button("Delete This Prediction Record", type="secondary", use_container_width=True):
            if delete_prediction_record(selected_pid):
                st.success(f"Deleted {selected_pid}.")
                st.rerun()


def render_about_project_page(ctx: dict[str, Any]) -> None:
    """Academic Project Documentation, Aligned Architecture, Literature Review & Ethics."""
    render_hero(
        "About Project — UBA5312 Probabilistic Methods & Linear Algebra",
        "Predicting Student Placement Success Using a Naive Bayes Classifier | SIMATS Engineering",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            ### Project Details
            - **Title:** Predicting Student Placement Success Using a Naive Bayes Classifier
            - **Course:** UBA5312 – Probabilistic Methods and Linear Algebra
            - **Institution:** SIMATS Engineering (Saveetha Institute of Medical And Technical Sciences)
            - **Guided by:** Dr. N. Balamurugan
            - **Presented by:** B. Sai Manoj Kumar (192411251)
            """
        )
    with c2:
        st.markdown(
            """
            ### Core Objectives
            1. Predict student placement outcomes using a genuine Naive Bayes Classifier.
            2. Analyze academic performance, aptitude, technical, and communication skills.
            3. Identify statistically significant factors associated with placement outcomes.
            4. Classify students into **Placed** and **Not Placed** categories with posterior probabilities.
            5. Highlight strengths and provide structured preparation recommendations.
            """
        )

    st.markdown("### System Architecture (Matches Live Application Pipeline)")
    arch_steps = [
        ("1. Student Data Input", "Academic, Skill, and Experience records via interactive forms, SQLite DB, or CSV upload."),
        ("2. Data Validation", "Range checks, schema verification, duplicate detection, and non-feature identifier exclusion."),
        ("3. Data Preprocessing", "Target normalization, out-of-range flagging, leakage-free training-only median imputation, stratified splitting."),
        ("4. Feature Selection", "Training-split ANOVA F-test, Mutual Information, and Pearson correlation ranking."),
        ("5. Naive Bayes Model", "Gaussian Naive Bayes estimating class priors P(C) and class-conditional Gaussian densities N(mu, sigma^2)."),
        ("6. Probability Calculation", "Numerically stable log-posterior summation and log-sum-exp normalization."),
        ("7. Placement Prediction", "Classification into Likely Placed / Likely Not Placed with posterior probabilities and What-If simulation."),
        ("8. Result Analysis & Recommendations", "Evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix), Why This Result?, and prioritized skill guidance."),
    ]
    for title, desc in arch_steps:
        st.markdown(
            f'<div class="arch-box"><strong>{title}:</strong> {desc}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Academic Modules Overview")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            """
            **Module 1: Student Data Collection**
            Collects CGPA, academic marks, attendance, active backlogs, aptitude, technical, programming,
            communication, problem-solving, internships, certifications, and projects into structured CSV and SQLite storage.
            """
        )
    with m2:
        st.markdown(
            """
            **Module 2: Data Preprocessing & Model Training**
            Removes duplicates, handles missing and out-of-range values without data leakage, selects key features,
            and trains the Gaussian Naive Bayes classifier to learn class priors and conditional distributions.
            """
        )
    with m3:
        st.markdown(
            """
            **Module 3: Placement Prediction & Result Analysis**
            Accepts student attributes, computes Bayes posterior probabilities, explains feature contributions,
            evaluates test performance, simulates improvements, and logs prediction history.
            """
        )

    st.markdown("### Literature Review Summary (From Project Report)")
    lit_df = pd.DataFrame(
        [
            ("Sahu & Tiwari (2020)", "Student Placement Possibility Prediction Using Naive Bayes Algorithm", "Naive Bayes Classifier", "Predicts student placement possibilities using academic performance (IJARIIT)."),
            ("Maurya et al. (2021)", "Developing Classifiers Through Machine Learning Algorithms for Student Placement Prediction", "Machine Learning Classification", "Analyzes student performance and predicts placement outcomes (Taylor & Francis Online)."),
            ("Archana et al. (2023)", "Student Placement Prediction Using Machine Learning", "Naive Bayes and KNN", "Predicts placement status and identifies students' skill requirements (sifisheriessciences.com)."),
            ("Ruparel & Swaminarayan (2025)", "Enhanced Student Placement Prediction Using Machine Learning", "Comparative Machine Learning Algorithms", "Compares different algorithms for predicting student placement (Seventh Sense Research Group)."),
            ("Kulkarni et al. (2025)", "Student Placement Prediction Using Optimised Ensemble Machine Learning Approach", "Ensemble Learning and Naive Bayes Comparison", "Uses historical student data to predict placement outcomes."),
        ],
        columns=["Authors & Year", "Title", "Methodology", "Key Findings / Relevance"],
    )
    st.dataframe(lit_df, use_container_width=True, hide_index=True)

    st.warning(
        "**Ethical Use & Educational Limitations:** This system is an educational decision-support tool. "
        "It excludes sensitive demographic attributes, avoids using identifiers in ML training, and must "
        "never be used to automatically reject students from placement opportunities. Synthetic demonstration "
        "data reflects simulated statistical patterns rather than real institutional placement records."
    )
