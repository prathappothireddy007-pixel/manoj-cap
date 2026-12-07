"""Core Streamlit UI pages: Overview, Student Data, Placement Prediction, Dataset Management."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.config import (
    ALL_FEATURES,
    DATASET_SOURCE_LABELS,
    FEATURE_GROUPS,
    FEATURE_METADATA,
    IMPORTS_DIR,
    RAW_CSV_PATH,
    TARGET_COLUMN,
)
from src.data_collection import (
    generate_student_dataset,
    get_sample_csv_template,
    save_collected_data,
)
from src.database import (
    delete_student_record,
    get_latest_model_run,
    list_prediction_history,
    list_student_records,
    register_dataset,
    save_prediction_record,
    upsert_student_record,
)
from src.predictor import predict_student_placement
from src.preprocessing import (
    clean_dataset,
    inspect_dataset,
    normalize_target_series,
    validate_dataset_for_training,
)
from src.ui_charts import (
    chart_academic_vs_placement,
    chart_cgpa_band_trend,
    chart_cgpa_distribution,
    chart_class_distribution,
    chart_dataset_quality,
    chart_feature_factors,
    chart_interactive_feature_explorer,
    chart_likelihood_contributions,
    chart_prediction_probabilities,
    chart_probability_gauge,
    chart_skill_comparison,
    chart_student_vs_placed_radar,
)
from src.ui_styles import render_hero, render_kpi_card

SAMPLE_PROFILES = {
    "Strong Candidate": {
        "student_id": "192411251",
        "student_name": "Sample Strong Profile",
        "cgpa": 8.75,
        "academic_marks": 85.0,
        "attendance": 91.0,
        "active_backlogs": 0,
        "aptitude_score": 84.0,
        "technical_skills": 8,
        "programming_skills": 9,
        "communication_skills": 8,
        "problem_solving": 8,
        "internships": 2,
        "certifications": 3,
        "projects": 4,
    },
    "Average / Borderline Candidate": {
        "student_id": "192411252",
        "student_name": "Sample Borderline Profile",
        "cgpa": 7.1,
        "academic_marks": 69.0,
        "attendance": 78.0,
        "active_backlogs": 0,
        "aptitude_score": 61.0,
        "technical_skills": 6,
        "programming_skills": 6,
        "communication_skills": 6,
        "problem_solving": 6,
        "internships": 1,
        "certifications": 1,
        "projects": 2,
    },
    "Needs Preparation Candidate": {
        "student_id": "192411253",
        "student_name": "Sample At-Risk Profile",
        "cgpa": 5.6,
        "academic_marks": 56.0,
        "attendance": 64.0,
        "active_backlogs": 2,
        "aptitude_score": 41.0,
        "technical_skills": 4,
        "programming_skills": 3,
        "communication_skills": 4,
        "problem_solving": 4,
        "internships": 0,
        "certifications": 0,
        "projects": 1,
    },
}


def render_overview_page(ctx: dict[str, Any]) -> None:
    """Render interactive dashboard with live cohort filters, KPIs, and Plotly analytics."""
    dark_mode = ctx["dark_mode"]
    cleaned_df: pd.DataFrame = ctx["cleaned_df"]
    bundle: dict[str, Any] | None = ctx["bundle"]
    metrics: dict[str, Any] | None = ctx["metrics"]
    history_df = list_prediction_history()
    latest_run = get_latest_model_run()

    render_hero(
        "Overview Dashboard — Student Placement Analytics",
        "Filter student cohorts interactively to explore placement rates, skill patterns, and Gaussian Naive Bayes insights.",
        badge='<span class="live-dot"></span> LIVE ANALYTICS & NAIVE BAYES ENGINE',
    )

    if cleaned_df.empty:
        st.warning("No student records available yet. Visit Dataset Management or Student Data to add records.")
        return

    # Interactive Cohort Filter Bar
    with st.expander("Interactive Cohort Filters (Updates All KPIs & Charts Live)", expanded=True):
        fc1, fc2, fc3, fc4 = st.columns([1.4, 1.1, 1.1, 1.0])
        cgpa_min = float(cleaned_df["cgpa"].min()) if "cgpa" in cleaned_df else 0.0
        cgpa_max = float(cleaned_df["cgpa"].max()) if "cgpa" in cleaned_df else 10.0
        cgpa_range = fc1.slider(
            "CGPA Range",
            min_value=round(cgpa_min, 1),
            max_value=round(cgpa_max, 1),
            value=(round(cgpa_min, 1), round(cgpa_max, 1)),
            step=0.1,
        )
        max_backlogs_avail = int(cleaned_df["active_backlogs"].max()) if "active_backlogs" in cleaned_df else 5
        max_backlogs = fc2.slider(
            "Max Active Backlogs",
            min_value=0,
            max_value=max(1, max_backlogs_avail),
            value=max(1, max_backlogs_avail),
        )
        min_internships = fc3.slider("Min Internships", min_value=0, max_value=3, value=0)
        status_opt = fc4.selectbox("Cohort Status", ["All", "Placed", "Not Placed"])

    filtered_df = cleaned_df.copy()
    if "cgpa" in filtered_df.columns:
        filtered_df = filtered_df[
            (filtered_df["cgpa"] >= cgpa_range[0]) & (filtered_df["cgpa"] <= cgpa_range[1])
        ]
    if "active_backlogs" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["active_backlogs"] <= max_backlogs]
    if "internships" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["internships"] >= min_internships]
    if status_opt != "All":
        filtered_df = filtered_df[filtered_df[TARGET_COLUMN] == status_opt]

    source_key = (bundle or {}).get("dataset_source", "synthetic_demo")
    st.caption(
        f"**Active Dataset:** {DATASET_SOURCE_LABELS.get(source_key, source_key)} | "
        f"Showing **{len(filtered_df)}** of **{len(cleaned_df)}** cleaned records."
    )

    total_records = len(filtered_df)
    placed_count = int((filtered_df[TARGET_COLUMN] == "Placed").sum()) if total_records > 0 else 0
    not_placed_count = int((filtered_df[TARGET_COLUMN] == "Not Placed").sum()) if total_records > 0 else 0
    placement_rate = (placed_count / total_records * 100.0) if total_records > 0 else 0.0
    model_acc = f"{metrics['accuracy'] * 100:.2f}%" if metrics else "Not Trained"
    trained_at = (latest_run or {}).get("trained_at") or (bundle or {}).get("trained_at") or "N/A"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Filtered Records", f"{total_records:,}", f"Out of {len(cleaned_df):,} total")
    with c2:
        render_kpi_card("Placed Students", f"{placed_count:,}", f"{placement_rate:.1f}% cohort placement rate")
    with c3:
        render_kpi_card("Not Placed Students", f"{not_placed_count:,}", f"{100 - placement_rate:.1f}% of cohort")
    with c4:
        render_kpi_card("Model Accuracy", model_acc, f"Trained: {trained_at.split(' ')[0]}")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_kpi_card("Predictions Logged", f"{len(history_df):,}", "Saved in SQLite history")
    with c6:
        roc_val = f"{metrics['roc_auc']:.3f}" if metrics else "N/A"
        render_kpi_card("Test ROC-AUC", roc_val, "Unseen test split")
    with c7:
        avg_cgpa = f"{filtered_df['cgpa'].mean():.2f}" if total_records > 0 else "N/A"
        render_kpi_card("Cohort Avg CGPA", avg_cgpa, "Filtered selection")
    with c8:
        avg_apt = f"{filtered_df['aptitude_score'].mean():.1f}" if total_records > 0 else "N/A"
        render_kpi_card("Cohort Avg Aptitude", avg_apt, "Out of 100")

    if filtered_df.empty:
        st.info("No records match the current filter combination. Widen your cohort sliders above.")
        return

    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        st.plotly_chart(chart_class_distribution(filtered_df, dark_mode), use_container_width=True)
    with r1_c2:
        st.plotly_chart(chart_cgpa_distribution(filtered_df, dark_mode), use_container_width=True)

    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        st.plotly_chart(chart_academic_vs_placement(filtered_df, dark_mode), use_container_width=True)
    with r2_c2:
        st.plotly_chart(chart_skill_comparison(filtered_df, dark_mode), use_container_width=True)

    r3_c1, r3_c2 = st.columns(2)
    with r3_c1:
        st.plotly_chart(chart_cgpa_band_trend(filtered_df, dark_mode), use_container_width=True)
    with r3_c2:
        if bundle and "feature_ranking" in bundle:
            st.plotly_chart(chart_feature_factors(bundle["feature_ranking"], dark_mode), use_container_width=True)

    # Interactive Feature Comparison Explorer
    st.markdown("### Interactive Feature Explorer")
    avail_feats = [f for f in ALL_FEATURES if f in filtered_df.columns]
    chosen_feat = st.selectbox(
        "Select any attribute to compare Placed vs. Not Placed distributions",
        avail_feats,
        format_func=lambda c: FEATURE_METADATA[c]["label"] if c in FEATURE_METADATA else c,
    )
    st.plotly_chart(
        chart_interactive_feature_explorer(filtered_df, chosen_feat, dark_mode),
        use_container_width=True,
    )

    st.subheader("Recent Prediction History")
    if history_df.empty:
        st.caption("No predictions logged yet. Try the interactive Placement Prediction page.")
    else:
        st.dataframe(
            history_df[
                [
                    "prediction_id",
                    "student_id",
                    "student_name",
                    "predicted_status",
                    "placed_probability",
                    "model_version",
                    "created_at",
                ]
            ].head(8),
            use_container_width=True,
            hide_index=True,
        )


def render_student_data_page(ctx: dict[str, Any]) -> None:
    """Module 1: Full CRUD Student Data Collection & Database Explorer."""
    render_hero(
        "Module 1 — Student Data Collection & Management",
        "Create, search, filter, edit, delete, import, and export persistent student records. Identifiers are excluded from ML features.",
    )

    tab_browse, tab_form, tab_io = st.tabs(
        ["📋 Browse & Manage Records", "➕ Add / Edit Student Record", "📥 CSV Import / Export"]
    )

    with tab_browse:
        f_col1, f_col2 = st.columns([2, 1])
        search_q = f_col1.text_input("Search by Student ID or Name", placeholder="e.g. 192410001 or Aarav")
        status_filter = f_col2.selectbox("Filter by Placement Status", ["All", "Placed", "Not Placed"])

        records_df = list_student_records(search=search_q, status_filter=status_filter)
        st.caption(f"Showing {len(records_df)} student record(s) from persistent SQLite database.")

        if records_df.empty:
            st.info("No matching student records found.")
        else:
            display_cols = [
                "student_id",
                "student_name",
                "cgpa",
                "academic_marks",
                "attendance",
                "active_backlogs",
                "aptitude_score",
                "technical_skills",
                "programming_skills",
                "communication_skills",
                "internships",
                "certifications",
                "projects",
                TARGET_COLUMN,
                "data_source",
            ]
            st.dataframe(
                records_df[[c for c in display_cols if c in records_df.columns]].head(250),
                use_container_width=True,
                hide_index=True,
            )

            del_c1, del_c2 = st.columns([2, 1])
            selected_del = del_c1.selectbox(
                "Select Student ID to Delete",
                options=records_df["student_id"].astype(str).tolist(),
                key="delete_student_select",
            )
            if del_c2.button("Delete Selected Student", type="secondary", use_container_width=True):
                if delete_student_record(selected_del):
                    st.success(f"Deleted student record '{selected_del}'.")
                    st.rerun()
                else:
                    st.error("Failed to delete selected student record.")

    with tab_form:
        existing_df = list_student_records()
        mode = st.radio(
            "Operation Mode",
            ["Create New Student", "Edit Existing Student"],
            horizontal=True,
        )
        prefill: dict[str, Any] = {
            "student_id": "",
            "student_name": "",
            **{f: FEATURE_METADATA[f]["default"] for f in ALL_FEATURES},
            TARGET_COLUMN: "Placed",
        }
        if mode == "Edit Existing Student" and not existing_df.empty:
            edit_id = st.selectbox(
                "Choose Student ID to Edit",
                existing_df["student_id"].astype(str).tolist(),
            )
            match = existing_df[existing_df["student_id"].astype(str) == edit_id].iloc[0]
            for k in prefill:
                if k in match and pd.notna(match[k]):
                    prefill[k] = match[k]

        with st.form("student_crud_form"):
            id_c1, id_c2, id_c3 = st.columns(3)
            student_id = id_c1.text_input(
                "Student ID *",
                value=str(prefill["student_id"]),
                help="Unique registration or roll number (never used as ML feature).",
            )
            student_name = id_c2.text_input(
                "Student Name (Optional)",
                value=str(prefill["student_name"]),
                help="Student name for display only (never used as ML feature).",
            )
            placement_status = id_c3.selectbox(
                "Placement Status *",
                ["Placed", "Not Placed"],
                index=0 if str(prefill[TARGET_COLUMN]) == "Placed" else 1,
            )

            values: dict[str, Any] = {}
            for group_name, feats in FEATURE_GROUPS.items():
                st.markdown(f"**{group_name}**")
                cols = st.columns(len(feats))
                for col_ui, feat in zip(cols, feats):
                    meta = FEATURE_METADATA[feat]
                    val_default = float(prefill.get(feat, meta["default"]))
                    val_default = min(max(val_default, float(meta["min"])), float(meta["max"]))
                    if meta["kind"] == "discrete" and isinstance(meta["min"], int):
                        values[feat] = col_ui.number_input(
                            meta["label"],
                            min_value=int(meta["min"]),
                            max_value=int(meta["max"]),
                            value=int(round(val_default)),
                            step=int(meta["step"]),
                            help=meta["description"],
                        )
                    else:
                        values[feat] = col_ui.number_input(
                            meta["label"],
                            min_value=float(meta["min"]),
                            max_value=float(meta["max"]),
                            value=float(val_default),
                            step=float(meta["step"]),
                            help=meta["description"],
                        )

            submitted = st.form_submit_button("Save Student Record", type="primary", use_container_width=True)
            if submitted:
                if not student_id.strip():
                    st.error("Student ID is required.")
                elif mode == "Create New Student" and not existing_df.empty and (
                    student_id.strip() in existing_df["student_id"].astype(str).values
                ):
                    st.warning(
                        f"Duplicate detected: Student ID '{student_id.strip()}' already exists. "
                        "Switch to 'Edit Existing Student' to modify it."
                    )
                else:
                    ok, msg = upsert_student_record(
                        {
                            "student_id": student_id.strip(),
                            "student_name": student_name.strip(),
                            **values,
                            TARGET_COLUMN: placement_status,
                            "data_source": "user_entered",
                        }
                    )
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

    with tab_io:
        io1, io2 = st.columns(2)
        with io1:
            st.markdown("#### Export Database Records")
            all_db = list_student_records()
            st.download_button(
                "Download All Student Records (CSV)",
                data=all_db.to_csv(index=False).encode("utf-8"),
                file_name="student_database_export.csv",
                mime="text/csv",
                use_container_width=True,
                disabled=all_db.empty,
            )
        with io2:
            st.markdown("#### Import Student Records from CSV")
            up = st.file_uploader("Upload CSV to append/update Student Database", type=["csv"], key="db_import_csv")
            if up is not None:
                imp_df = pd.read_csv(up)
                st.write(f"Preview ({len(imp_df)} rows):")
                st.dataframe(imp_df.head(5), use_container_width=True)
                if st.button("Import Valid Records into Database", type="primary"):
                    required_min = {"student_id", "cgpa", TARGET_COLUMN}
                    if not required_min.issubset(imp_df.columns):
                        st.error(f"CSV must contain at least columns: {sorted(required_min)}")
                    else:
                        imported_count = 0
                        for _, row in imp_df.iterrows():
                            norm_t = normalize_target_series(pd.Series([row[TARGET_COLUMN]])).iloc[0]
                            if pd.isna(norm_t):
                                continue
                            rec = {
                                "student_id": str(row.get("student_id", "")),
                                "student_name": str(row.get("student_name", "")),
                                TARGET_COLUMN: norm_t,
                                "data_source": "user_provided",
                            }
                            for f in ALL_FEATURES:
                                val = row.get(f, FEATURE_METADATA[f]["default"])
                                rec[f] = FEATURE_METADATA[f]["default"] if pd.isna(val) else val
                            ok, _ = upsert_student_record(rec)
                            if ok:
                                imported_count += 1
                        st.success(f"Imported/updated {imported_count} student records in SQLite.")


def _apply_preset_to_widget_state(preset: dict[str, Any]) -> None:
    """Sync preset values directly into live slider/input widget keys."""
    st.session_state["pred_sid"] = str(preset.get("student_id", ""))
    st.session_state["pred_sname"] = str(preset.get("student_name", ""))
    for f in ALL_FEATURES:
        meta = FEATURE_METADATA[f]
        val = preset.get(f, meta["default"])
        if meta["kind"] == "discrete" and isinstance(meta["min"], int):
            st.session_state[f"pred_{f}"] = int(round(float(val)))
        else:
            st.session_state[f"pred_{f}"] = float(val)


def render_prediction_page(ctx: dict[str, Any]) -> None:
    """Module 3: Real-Time Interactive Prediction, Radar Benchmark, Bayes Math & Simulator."""
    dark_mode = ctx["dark_mode"]
    bundle: dict[str, Any] | None = ctx["bundle"]

    render_hero(
        "Module 3 — Real-Time Placement Prediction & Simulator",
        "Adjust any slider below to see the Naive Bayes probability gauge, radar benchmark, and log-likelihood explanation update live.",
        badge='<span class="live-dot"></span> REAL-TIME BAYES INFERENCE',
    )

    if not bundle:
        st.error("No trained Naive Bayes model is available. Please train a model on the Model Training page first.")
        return

    selected_features: list[str] = bundle["selected_features"]

    # Ensure widget defaults exist once
    if "pred_cgpa" not in st.session_state:
        _apply_preset_to_widget_state(SAMPLE_PROFILES["Average / Borderline Candidate"])

    # Quick Preset Bar + Action Buttons
    p_col1, p_col2, p_col3, p_col4 = st.columns([1.8, 1, 1, 1.2])
    sample_choice = p_col1.selectbox(
        "Preset Student Profiles",
        list(SAMPLE_PROFILES.keys()),
        label_visibility="collapsed",
    )
    if p_col2.button("Fill Sample Data", use_container_width=True):
        _apply_preset_to_widget_state(SAMPLE_PROFILES[sample_choice])
        st.rerun()
    if p_col3.button("Reset Form", use_container_width=True):
        _apply_preset_to_widget_state(
            {"student_id": "", "student_name": "", **{f: FEATURE_METADATA[f]["default"] for f in ALL_FEATURES}}
        )
        st.session_state.pop("last_saved_pid", None)
        st.rerun()
    predict_save_btn = p_col4.button("Predict Placement", type="primary", use_container_width=True)

    # Interactive Two-Column Split: Left = Controls, Right = Live Gauge & Verdict
    left_col, right_col = st.columns([1.15, 1.15], gap="large")

    with left_col:
        id1, id2 = st.columns(2)
        s_id = id1.text_input(
            "Student ID (Optional)",
            key="pred_sid",
            placeholder="e.g. 192411251",
            help="Identifier for history logs; never used as an ML prediction feature.",
        )
        s_name = id2.text_input(
            "Student Name (Optional)",
            key="pred_sname",
            placeholder="e.g. B. Sai Manoj Kumar",
            help="Display name for reports; never used as an ML prediction feature.",
        )

        input_vals: dict[str, Any] = {}
        for group_name, group_feats in FEATURE_GROUPS.items():
            active_group = [f for f in group_feats if f in selected_features]
            if not active_group:
                continue
            with st.expander(group_name, expanded=True):
                cols = st.columns(2)
                for idx, feat in enumerate(active_group):
                    meta = FEATURE_METADATA[feat]
                    ui_col = cols[idx % 2]
                    if meta["kind"] == "discrete" and isinstance(meta["min"], int):
                        input_vals[feat] = ui_col.slider(
                            meta["label"],
                            min_value=int(meta["min"]),
                            max_value=int(meta["max"]),
                            step=int(meta["step"]),
                            key=f"pred_{feat}",
                            help=meta["description"],
                        )
                    else:
                        input_vals[feat] = ui_col.slider(
                            meta["label"],
                            min_value=float(meta["min"]),
                            max_value=float(meta["max"]),
                            step=float(meta["step"]),
                            key=f"pred_{feat}",
                            help=meta["description"],
                        )

        for f in ALL_FEATURES:
            if f not in input_vals:
                input_vals[f] = FEATURE_METADATA[f]["default"]

    # Live Genuine Naive Bayes Inference on Every Slider Change
    result = predict_student_placement(bundle, input_vals)
    st.session_state["last_prediction_result"] = result
    st.session_state["last_prediction_input"] = dict(input_vals)
    st.session_state["last_prediction_student"] = {"student_id": s_id, "student_name": s_name}

    if predict_save_btn:
        pred_id = save_prediction_record(
            student_id=s_id,
            student_name=s_name,
            input_features=input_vals,
            predicted_status=result["display_prediction"],
            placed_probability=result["placed_probability"],
            not_placed_probability=result["not_placed_probability"],
            model_version=result["model_version"],
        )
        st.session_state["last_saved_pid"] = pred_id
        st.toast(f"Saved prediction {pred_id} to Prediction History!")

    with right_col:
        verdict_cls = "verdict-placed" if result["prediction"] == "Placed" else "verdict-not-placed"
        saved_note = (
            f"Saved ID: `{st.session_state['last_saved_pid']}` • "
            if "last_saved_pid" in st.session_state
            else "Drag any slider for instant updates • Click **Predict Placement** to log to history • "
        )
        st.markdown(
            f"""
            <div class="verdict-card {verdict_cls}">
                <div class="verdict-title">{result['display_prediction']}</div>
                <p class="verdict-sub">
                    Placed Probability: <b>{result['placed_probability']*100:.2f}%</b> &nbsp;|&nbsp;
                    Not Placed Probability: <b>{result['not_placed_probability']*100:.2f}%</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"{saved_note}Model: `{result['model_version']}` • `{result['predicted_at']}`")

        st.plotly_chart(
            chart_probability_gauge(
                result["placed_probability"],
                title="Real-Time Placed Probability (%)",
                dark_mode=dark_mode,
            ),
            use_container_width=True,
        )

        st.plotly_chart(
            chart_student_vs_placed_radar(input_vals, bundle["gaussian_params"], dark_mode),
            use_container_width=True,
        )

        st.info(result["statistical_disclaimer"])

    # Tabbed Interactive Analysis Below
    tab_why, tab_math, tab_sim, tab_tips = st.tabs(
        [
            "🔍 Why This Result?",
            "🧮 How This Prediction Was Calculated",
            "🚀 Placement Improvement Simulator",
            "🎯 Strengths & Action Plan",
        ]
    )

    with tab_why:
        st.caption(
            "Model-based log-likelihood contributions from the trained Gaussian Naive Bayes classifier. "
            "Statistical association does not imply causation."
        )
        st.plotly_chart(
            chart_likelihood_contributions(result["bayes_breakdown"], dark_mode),
            use_container_width=True,
        )
        w1, w2 = st.columns(2)
        with w1:
            st.markdown("**Supporting Predicted Class**")
            for item in result["supporting_predicted"][:5]:
                st.write(
                    f"- **{item['label']}** ({item['value']:g} {item['unit']}): "
                    f"Placed avg `{item['placed_mean']}` vs Not Placed avg `{item['not_placed_mean']}` "
                    f"(`{item['log_likelihood_contribution']:+.3f}`)"
                )
        with w2:
            st.markdown("**Supporting Opposite Class**")
            if result["supporting_opposite"]:
                for item in result["supporting_opposite"][:5]:
                    st.write(
                        f"- **{item['label']}** ({item['value']:g} {item['unit']}): "
                        f"Placed avg `{item['placed_mean']}` vs Not Placed avg `{item['not_placed_mean']}` "
                        f"(`{item['log_likelihood_contribution']:+.3f}`)"
                    )
            else:
                st.write("All active features aligned with the predicted class.")

    with tab_math:
        bm = result["bayes_math"]
        st.latex(r"P(C_k \mid \mathbf{x}) = \frac{P(C_k) \prod_{j=1}^{d} P(x_j \mid C_k)}{P(\mathbf{x})}")
        st.latex(
            r"\log P(C_k, \mathbf{x}) = \log P(C_k) + \sum_{j=1}^{d} "
            r"\left[-\frac{1}{2}\ln(2\pi\sigma_{k,j}^2) - \frac{(x_j - \mu_{k,j})^2}{2\sigma_{k,j}^2}\right]"
        )
        b1, b2, b3 = st.columns(3)
        b1.metric("log P(Placed, x)", f"{bm['joint_log_placed']:.3f}")
        b2.metric("log P(Not Placed, x)", f"{bm['joint_log_not_placed']:.3f}")
        b3.metric("Log-Sum-Exp log P(x)", f"{bm['log_evidence']:.3f}")
        st.dataframe(
            bm["feature_breakdown"][
                [
                    "label",
                    "student_value",
                    "placed_mean",
                    "not_placed_mean",
                    "log_p_x_given_placed",
                    "log_p_x_given_not_placed",
                    "log_likelihood_contribution",
                    "supports",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    with tab_sim:
        st.warning(
            "Hypothetical Simulation Notice: Adjust key metrics below to see real-time probability delta "
            "from the trained Naive Bayes model. Simulated gains do not guarantee future placement."
        )
        sim_input = dict(input_vals)
        sc1, sc2, sc3 = st.columns(3)
        if "cgpa" in selected_features:
            sim_input["cgpa"] = sc1.slider("Simulated CGPA", 0.0, 10.0, float(input_vals["cgpa"]), 0.05, key="sim_cgpa")
        if "aptitude_score" in selected_features:
            sim_input["aptitude_score"] = sc2.slider("Simulated Aptitude", 0.0, 100.0, float(input_vals["aptitude_score"]), 0.5, key="sim_apt")
        if "technical_skills" in selected_features:
            sim_input["technical_skills"] = sc3.slider("Simulated Technical", 1, 10, int(round(float(input_vals["technical_skills"]))), key="sim_tech")
        sc4, sc5, sc6 = st.columns(3)
        if "communication_skills" in selected_features:
            sim_input["communication_skills"] = sc4.slider("Simulated Communication", 1, 10, int(round(float(input_vals["communication_skills"]))), key="sim_comm")
        if "internships" in selected_features:
            sim_input["internships"] = sc5.slider("Simulated Internships", 0, 6, int(round(float(input_vals["internships"]))), key="sim_intern")
        if "certifications" in selected_features:
            sim_input["certifications"] = sc6.slider("Simulated Certifications", 0, 12, int(round(float(input_vals["certifications"]))), key="sim_cert")

        sim_res = predict_student_placement(bundle, sim_input)
        prob_delta = (sim_res["placed_probability"] - result["placed_probability"]) * 100.0

        g_col1, g_col2 = st.columns([1.2, 1.0])
        with g_col1:
            st.plotly_chart(
                chart_probability_gauge(
                    sim_res["placed_probability"],
                    title="Simulated Placed Probability (Delta vs. Original)",
                    delta_ref=result["placed_probability"],
                    dark_mode=dark_mode,
                ),
                use_container_width=True,
            )
        with g_col2:
            render_kpi_card("Original Prediction", result["display_prediction"], f"{result['placed_probability']*100:.2f}% Placed")
            render_kpi_card("Simulated Prediction", sim_res["display_prediction"], f"{sim_res['placed_probability']*100:.2f}% Placed ({prob_delta:+.2f}%)")

    with tab_tips:
        s_col, i_col = st.columns(2)
        with s_col:
            st.markdown("#### Identified Strengths")
            if result["strengths"]:
                for item in result["strengths"]:
                    st.write(f"- {item}")
            else:
                st.caption("No metrics currently exceed the placed cohort average.")
        with i_col:
            st.markdown("#### Priority Improvement Recommendations")
            for rec in result["recommendations"]:
                badge_cls = f"badge-{rec['priority'].lower()}"
                st.markdown(
                    f'<div class="kpi-card"><span class="{badge_cls}">{rec["priority"]}</span> '
                    f'<strong>{rec["area"]}</strong><br><small>{rec["action"]}</small></div>',
                    unsafe_allow_html=True,
                )


def render_dataset_management_page(ctx: dict[str, Any]) -> None:
    """Dedicated Dataset Management & Validation UI."""
    dark_mode = ctx["dark_mode"]
    raw_df: pd.DataFrame = ctx["raw_df"]
    cleaned_df: pd.DataFrame = ctx["cleaned_df"]
    bundle: dict[str, Any] | None = ctx["bundle"]

    render_hero(
        "Dataset Management & Validation",
        "Inspect active datasets, upload custom CSV files with column mapping, audit data quality, or generate a reproducible demonstration dataset.",
    )

    source_key = st.session_state.get("active_dataset_source") or (bundle or {}).get("dataset_source", "synthetic_demo")
    st.info(
        f"**Current Active Dataset Type:** {DATASET_SOURCE_LABELS.get(source_key, source_key)} | "
        f"Path: `{st.session_state.get('active_dataset_path', str(RAW_CSV_PATH))}`"
    )

    tab_audit, tab_upload, tab_demo = st.tabs(
        ["🔍 Inspect & Export Active Dataset", "📤 Upload & Map CSV Dataset", "🧪 Demonstration Dataset Generator"]
    )

    with tab_audit:
        summary = inspect_dataset(raw_df)
        q1, q2, q3, q4 = st.columns(4)
        with q1:
            render_kpi_card("Total Raw Records", f"{summary['total_rows']:,}")
        with q2:
            render_kpi_card("Missing Values", f"{summary['total_missing']:,}")
        with q3:
            render_kpi_card("Duplicate Rows", f"{summary['duplicate_rows']:,}")
        with q4:
            render_kpi_card("Invalid/Out-of-Range", f"{summary['total_out_of_range']:,}")

        a1, a2 = st.columns(2)
        with a1:
            st.plotly_chart(chart_dataset_quality(summary, dark_mode), use_container_width=True)
        with a2:
            st.markdown("**Column Names & Data Types**")
            dtype_df = pd.DataFrame(
                {
                    "Column": list(summary["dtypes"].keys()),
                    "Data Type": list(summary["dtypes"].values()),
                    "Missing": [summary["missing_values"].get(c, 0) for c in summary["dtypes"]],
                    "Out of Range": [summary["out_of_range_values"].get(c, 0) for c in summary["dtypes"]],
                }
            )
            st.dataframe(dtype_df, use_container_width=True, hide_index=True)

        st.markdown("**Preview of Active Dataset (First 20 Rows)**")
        st.dataframe(raw_df.head(20), use_container_width=True, hide_index=True)

        d1, d2 = st.columns(2)
        with d1:
            tmpl = get_sample_csv_template()
            st.download_button(
                "Download Sample CSV Template",
                data=tmpl.to_csv(index=False).encode("utf-8"),
                file_name="student_placement_template.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with d2:
            st.download_button(
                "Export Cleaned Dataset (CSV)",
                data=cleaned_df.to_csv(index=False).encode("utf-8"),
                file_name="student_placement_cleaned.csv",
                mime="text/csv",
                use_container_width=True,
                disabled=cleaned_df.empty,
            )

    with tab_upload:
        st.markdown("Upload your own CSV dataset and map its columns to the model's expected schema.")
        uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="dataset_mgmt_upload")
        if uploaded is not None:
            up_df = pd.read_csv(uploaded)
            st.success(f"Loaded `{uploaded.name}` ({len(up_df)} rows, {len(up_df.columns)} columns).")
            st.dataframe(up_df.head(10), use_container_width=True)

            up_cols = ["(Not Provided)"] + list(up_df.columns)
            st.markdown("#### Column Mapping")
            m_cols = st.columns(3)
            mapping: dict[str, str] = {}

            default_target_idx = up_cols.index(TARGET_COLUMN) if TARGET_COLUMN in up_cols else 0
            target_mapped = m_cols[0].selectbox("Target Column (Placed / Not Placed) *", up_cols, index=default_target_idx)

            for idx, feat in enumerate([*ALL_FEATURES], start=1):
                col_ui = m_cols[idx % 3]
                default_idx = up_cols.index(feat) if feat in up_cols else 0
                choice = col_ui.selectbox(
                    f"{FEATURE_METADATA[feat]['label']}",
                    up_cols,
                    index=default_idx,
                    key=f"map_{feat}",
                )
                if choice != "(Not Provided)":
                    mapping[feat] = choice

            if st.button("Validate & Activate Uploaded Dataset", type="primary"):
                if target_mapped == "(Not Provided)":
                    st.error("Please map the Target Column (`placement_status`).")
                elif len(mapping) < 2:
                    st.error("Please map at least 2 predictive features.")
                else:
                    mapped_df = pd.DataFrame()
                    mapped_df[TARGET_COLUMN] = up_df[target_mapped]
                    for expected_col, source_col in mapping.items():
                        mapped_df[expected_col] = up_df[source_col]
                    if "student_id" in up_df.columns:
                        mapped_df["student_id"] = up_df["student_id"]
                    else:
                        mapped_df["student_id"] = [f"UP{10001 + i}" for i in range(len(mapped_df))]

                    is_valid, issues = validate_dataset_for_training(
                        mapped_df, feature_cols=list(mapping.keys())
                    )
                    if not is_valid:
                        for err in issues:
                            st.error(err)
                    else:
                        IMPORTS_DIR.mkdir(parents=True, exist_ok=True)
                        save_file = IMPORTS_DIR / uploaded.name
                        mapped_df.to_csv(save_file, index=False)
                        register_dataset(uploaded.name, "user_provided", save_file, len(mapped_df))
                        st.session_state["active_dataset_path"] = str(save_file)
                        st.session_state["active_dataset_name"] = uploaded.name
                        st.session_state["active_dataset_source"] = "user_provided"
                        cleaned_up, _ = clean_dataset(mapped_df, feature_cols=list(mapping.keys()))
                        st.success(
                            f"Validated and activated `{uploaded.name}` ({len(cleaned_up)} clean rows). "
                            "Proceed to **Model Training** to train Naive Bayes on this dataset."
                        )

    with tab_demo:
        st.warning(
            "Demonstration Data Notice: This generator creates synthetic student placement records using "
            "a reproducible random seed for academic testing and presentation. It is not real historical student data."
        )
        g1, g2 = st.columns(2)
        n_rows = g1.slider("Number of Base Records", 200, 3000, 1000, 100)
        seed_val = g2.number_input("Reproducible Random Seed", min_value=1, max_value=99999, value=42)
        if st.button("Regenerate Synthetic Demonstration Dataset", type="primary"):
            df_new = generate_student_dataset(n_samples=int(n_rows), seed=int(seed_val), include_noise_issues=True)
            save_collected_data(df_new, data_source="synthetic_demo")
            clean_dataset(df_new)
            st.session_state["active_dataset_path"] = str(RAW_CSV_PATH)
            st.session_state["active_dataset_name"] = RAW_CSV_PATH.name
            st.session_state["active_dataset_source"] = "synthetic_demo"
            st.success(f"Generated {len(df_new)} synthetic demonstration records (seed={seed_val}).")
            st.rerun()
