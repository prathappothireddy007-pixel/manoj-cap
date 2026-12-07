"""Interactive Plotly visualization builders for the Streamlit application."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import FEATURE_METADATA, TARGET_COLUMN

COLOR_MAP = {"Placed": "#16a34a", "Not Placed": "#dc2626"}


def _template(dark_mode: bool) -> str:
    return "plotly_dark" if dark_mode else "plotly_white"


def chart_class_distribution(df: pd.DataFrame, dark_mode: bool = False) -> go.Figure:
    counts = df[TARGET_COLUMN].value_counts().reset_index()
    counts.columns = ["Placement Status", "Students"]
    fig = px.pie(
        counts,
        names="Placement Status",
        values="Students",
        hole=0.55,
        color="Placement Status",
        color_discrete_map=COLOR_MAP,
        title="Placement Class Distribution",
        template=_template(dark_mode),
    )
    fig.update_traces(textinfo="label+percent+value", pull=[0.02, 0.02])
    fig.update_layout(margin=dict(t=48, b=16, l=16, r=16), legend_title_text="", paper_bgcolor="rgba(0,0,0,0)")
    return fig


def chart_cgpa_distribution(df: pd.DataFrame, dark_mode: bool = False) -> go.Figure:
    fig = px.histogram(
        df,
        x="cgpa",
        color=TARGET_COLUMN,
        barmode="overlay",
        nbins=24,
        opacity=0.72,
        color_discrete_map=COLOR_MAP,
        title="CGPA Distribution by Placement Outcome",
        labels={"cgpa": "CGPA (out of 10)", TARGET_COLUMN: "Status"},
        template=_template(dark_mode),
    )
    fig.update_layout(margin=dict(t=48, b=24, l=24, r=16), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def chart_academic_vs_placement(df: pd.DataFrame, dark_mode: bool = False) -> go.Figure:
    sample_df = df.sample(min(450, len(df)), random_state=42) if len(df) > 450 else df
    fig = px.scatter(
        sample_df,
        x="cgpa",
        y="aptitude_score",
        color=TARGET_COLUMN,
        color_discrete_map=COLOR_MAP,
        opacity=0.78,
        hover_data=[c for c in ["academic_marks", "technical_skills", "communication_skills"] if c in sample_df.columns],
        title="CGPA vs. Aptitude Score by Placement Outcome",
        labels={"cgpa": "CGPA", "aptitude_score": "Aptitude Score", TARGET_COLUMN: "Status"},
        template=_template(dark_mode),
    )
    fig.update_layout(margin=dict(t=48, b=24, l=24, r=16), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def chart_skill_comparison(df: pd.DataFrame, dark_mode: bool = False) -> go.Figure:
    skill_cols = [
        c
        for c in [
            "technical_skills",
            "programming_skills",
            "communication_skills",
            "problem_solving",
        ]
        if c in df.columns
    ]
    if not skill_cols:
        return go.Figure()

    grouped = df.groupby(TARGET_COLUMN)[skill_cols].mean().reset_index()
    melted = grouped.melt(id_vars=TARGET_COLUMN, var_name="Skill", value_name="Average Score")
    melted["Skill"] = melted["Skill"].map(
        lambda c: FEATURE_METADATA[c]["label"] if c in FEATURE_METADATA else c
    )
    fig = px.bar(
        melted,
        x="Skill",
        y="Average Score",
        color=TARGET_COLUMN,
        barmode="group",
        color_discrete_map=COLOR_MAP,
        title="Average Skill Scores: Placed vs. Not Placed",
        template=_template(dark_mode),
    )
    fig.update_layout(margin=dict(t=48, b=24, l=24, r=16), yaxis_range=[0, 10.5], paper_bgcolor="rgba(0,0,0,0)")
    return fig


def chart_cgpa_band_trend(df: pd.DataFrame, dark_mode: bool = False) -> go.Figure:
    if "cgpa" not in df.columns or df["cgpa"].dropna().empty:
        return go.Figure()
    temp = df[["cgpa", TARGET_COLUMN]].dropna().copy()
    temp["CGPA Band"] = pd.cut(
        temp["cgpa"],
        bins=[0, 6.0, 7.0, 8.0, 9.0, 10.1],
        labels=["< 6.0", "6.0 - 7.0", "7.0 - 8.0", "8.0 - 9.0", "9.0 - 10.0"],
    )
    trend = (
        temp.groupby("CGPA Band", observed=False)[TARGET_COLUMN]
        .apply(lambda s: (s == "Placed").mean() * 100.0 if len(s) > 0 else 0.0)
        .reset_index(name="Placement Rate (%)")
    )
    fig = px.line(
        trend,
        x="CGPA Band",
        y="Placement Rate (%)",
        markers=True,
        title="Placement Rate Trend Across CGPA Bands",
        template=_template(dark_mode),
    )
    fig.update_traces(line=dict(color="#2563eb", width=3.5), marker=dict(size=10))
    fig.update_layout(margin=dict(t=48, b=24, l=24, r=16), yaxis_range=[0, 105], paper_bgcolor="rgba(0,0,0,0)")
    return fig


def chart_feature_factors(feature_ranking: pd.DataFrame, dark_mode: bool = False) -> go.Figure:
    df_plot = feature_ranking.sort_values("anova_f_score", ascending=True)
    fig = px.bar(
        df_plot,
        x="anova_f_score",
        y="label",
        orientation="h",
        text="anova_f_score",
        title="Factors Associated with Placement Success (ANOVA F-Score)",
        labels={"anova_f_score": "ANOVA F-Score", "label": "Student Feature"},
        template=_template(dark_mode),
    )
    fig.update_traces(marker_color="#0ea5e9", texttemplate="%{text:.1f}", textposition="outside")
    fig.update_layout(margin=dict(t=48, b=24, l=24, r=36), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def chart_dataset_quality(raw_summary: dict[str, Any], dark_mode: bool = False) -> go.Figure:
    quality_df = pd.DataFrame(
        {
            "Category": [
                "Total Raw Records",
                "Missing Values",
                "Out-of-Range Values",
                "Duplicate Rows",
            ],
            "Count": [
                raw_summary["total_rows"],
                raw_summary["total_missing"],
                raw_summary["total_out_of_range"],
                raw_summary["duplicate_rows"],
            ],
        }
    )
    fig = px.bar(
        quality_df,
        x="Category",
        y="Count",
        text="Count",
        color="Category",
        title="Dataset Quality Audit",
        template=_template(dark_mode),
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, margin=dict(t=48, b=24, l=24, r=16), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def chart_confusion_matrix(cm: list[list[int]], dark_mode: bool = False) -> go.Figure:
    z = np.array(cm)
    labels = ["Not Placed", "Placed"]
    text = [
        [f"TN: {z[0, 0]}", f"FP: {z[0, 1]}"],
        [f"FN: {z[1, 0]}", f"TP: {z[1, 1]}"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 15},
            colorscale="Blues",
            showscale=True,
        )
    )
    fig.update_layout(
        title="Interactive Confusion Matrix (Unseen Test Set)",
        xaxis_title="Predicted Outcome",
        yaxis_title="Actual Outcome",
        yaxis_autorange="reversed",
        template=_template(dark_mode),
        margin=dict(t=48, b=32, l=32, r=16),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_roc_curve(metrics: dict[str, Any], dark_mode: bool = False) -> go.Figure:
    fpr = metrics.get("roc_fpr", [0.0, 1.0])
    tpr = metrics.get("roc_tpr", [0.0, 1.0])
    auc_val = metrics.get("roc_auc", 0.0)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"Gaussian Naive Bayes (AUC = {auc_val:.3f})",
            line=dict(color="#2563eb", width=3),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color="#94a3b8", dash="dash"),
        )
    )
    fig.update_layout(
        title="ROC Curve (Test Set)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template=_template(dark_mode),
        margin=dict(t=48, b=32, l=32, r=16),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_evaluation_metrics_bar(metrics: dict[str, Any], dark_mode: bool = False) -> go.Figure:
    df_m = pd.DataFrame(
        {
            "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "5-Fold CV"],
            "Score (%)": [
                metrics["accuracy"] * 100,
                metrics["precision"] * 100,
                metrics["recall"] * 100,
                metrics["f1_score"] * 100,
                metrics["roc_auc"] * 100,
                metrics["cv_accuracy_mean"] * 100,
            ],
        }
    )
    fig = px.bar(
        df_m,
        x="Metric",
        y="Score (%)",
        text="Score (%)",
        title="Model Evaluation Summary (%)",
        template=_template(dark_mode),
    )
    fig.update_traces(marker_color="#0ea5e9", texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(yaxis_range=[0, 114], margin=dict(t=48, b=24, l=24, r=16), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def chart_probability_gauge(
    placed_prob: float,
    title: str = "Estimated Placement Likelihood",
    delta_ref: float | None = None,
    dark_mode: bool = False,
) -> go.Figure:
    """Interactive radial gauge for real-time Naive Bayes placement probability."""
    val_pct = round(placed_prob * 100.0, 2)
    bar_color = "#16a34a" if val_pct >= 50.0 else "#dc2626"

    indicator_kwargs: dict[str, Any] = {
        "mode": "gauge+number+delta" if delta_ref is not None else "gauge+number",
        "value": val_pct,
        "number": {"suffix": "%", "font": {"size": 34}},
        "title": {"text": title, "font": {"size": 15}},
        "gauge": {
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": bar_color, "thickness": 0.3},
            "steps": [
                {"range": [0, 40], "color": "rgba(220, 38, 38, 0.18)"},
                {"range": [40, 60], "color": "rgba(245, 158, 11, 0.18)"},
                {"range": [60, 100], "color": "rgba(22, 163, 74, 0.18)"},
            ],
            "threshold": {
                "line": {"color": "#38bdf8", "width": 3},
                "thickness": 0.78,
                "value": 50.0,
            },
        },
    }
    if delta_ref is not None:
        indicator_kwargs["delta"] = {
            "reference": round(delta_ref * 100.0, 2),
            "suffix": "%",
            "increasing": {"color": "#16a34a"},
            "decreasing": {"color": "#dc2626"},
        }

    fig = go.Figure(go.Indicator(**indicator_kwargs))
    fig.update_layout(
        template=_template(dark_mode),
        height=265,
        margin=dict(t=46, b=16, l=24, r=24),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_student_vs_placed_radar(
    student_input: dict[str, Any],
    gaussian_params: pd.DataFrame,
    dark_mode: bool = False,
) -> go.Figure:
    """Radar chart comparing student profile against learned Placed & Not Placed averages."""
    radar_feats = [
        f
        for f in [
            "cgpa",
            "academic_marks",
            "attendance",
            "aptitude_score",
            "technical_skills",
            "programming_skills",
            "communication_skills",
            "problem_solving",
        ]
        if f in gaussian_params["feature"].values
    ]
    if not radar_feats:
        return go.Figure()

    labels = []
    student_norm = []
    placed_norm = []
    not_placed_norm = []

    param_map = gaussian_params.set_index("feature")
    for f in radar_feats:
        max_v = float(FEATURE_METADATA[f]["max"])
        labels.append(FEATURE_METADATA[f]["label"].replace(" (%)", ""))
        student_norm.append(round(float(student_input.get(f, 0.0)) / max_v * 100.0, 1))
        placed_norm.append(round(float(param_map.loc[f, "placed_mean"]) / max_v * 100.0, 1))
        not_placed_norm.append(round(float(param_map.loc[f, "not_placed_mean"]) / max_v * 100.0, 1))

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=student_norm + [student_norm[0]],
            theta=labels + [labels[0]],
            fill="toself",
            name="Current Student",
            line=dict(color="#2563eb", width=2.8),
            fillcolor="rgba(37, 99, 235, 0.22)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=placed_norm + [placed_norm[0]],
            theta=labels + [labels[0]],
            name="Placed Avg (Trained)",
            line=dict(color="#16a34a", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=not_placed_norm + [not_placed_norm[0]],
            theta=labels + [labels[0]],
            name="Not Placed Avg (Trained)",
            line=dict(color="#dc2626", width=1.8, dash="dash"),
        )
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title="Profile vs. Learned Cohort Benchmarks (% of Max Scale)",
        template=_template(dark_mode),
        height=350,
        margin=dict(t=52, b=24, l=36, r=36),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_gaussian_pdf_curves(
    gaussian_params: pd.DataFrame,
    feature_name: str,
    student_val: float | None = None,
    dark_mode: bool = False,
) -> go.Figure:
    """Plot learned Gaussian probability density curves N(mu, sigma^2) for Placed vs Not Placed."""
    row = gaussian_params[gaussian_params["feature"] == feature_name].iloc[0]
    mu_p, std_p = float(row["placed_mean"]), max(float(row["placed_std"]), 1e-4)
    mu_n, std_n = float(row["not_placed_mean"]), max(float(row["not_placed_std"]), 1e-4)

    x_min = min(mu_p - 3.5 * std_p, mu_n - 3.5 * std_n)
    x_max = max(mu_p + 3.5 * std_p, mu_n + 3.5 * std_n)
    if feature_name in FEATURE_METADATA:
        x_min = max(float(FEATURE_METADATA[feature_name]["min"]), x_min)
        x_max = min(float(FEATURE_METADATA[feature_name]["max"]), x_max)

    xs = np.linspace(x_min, x_max, 240)
    pdf_p = (1.0 / (std_p * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((xs - mu_p) / std_p) ** 2)
    pdf_n = (1.0 / (std_n * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((xs - mu_n) / std_n) ** 2)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs, y=pdf_p, mode="lines", name=f"Placed N({mu_p:.2f}, {std_p:.2f}²)",
            line=dict(color="#16a34a", width=2.8), fill="tozeroy", fillcolor="rgba(22,163,74,0.16)"
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs, y=pdf_n, mode="lines", name=f"Not Placed N({mu_n:.2f}, {std_n:.2f}²)",
            line=dict(color="#dc2626", width=2.8), fill="tozeroy", fillcolor="rgba(220,38,38,0.14)"
        )
    )
    if student_val is not None:
        fig.add_vline(
            x=student_val, line_width=2.5, line_dash="dash", line_color="#38bdf8",
            annotation_text=f"Student: {student_val:g}", annotation_position="top"
        )

    fig.update_layout(
        title=f"Learned Gaussian Likelihood Curves — {row['label']}",
        xaxis_title=row["label"],
        yaxis_title="Probability Density P(x | Class)",
        template=_template(dark_mode),
        height=340,
        margin=dict(t=52, b=24, l=24, r=24),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_interactive_feature_explorer(
    df: pd.DataFrame,
    feature_name: str,
    dark_mode: bool = False,
) -> go.Figure:
    label = FEATURE_METADATA[feature_name]["label"] if feature_name in FEATURE_METADATA else feature_name
    fig = px.box(
        df,
        x=TARGET_COLUMN,
        y=feature_name,
        color=TARGET_COLUMN,
        color_discrete_map=COLOR_MAP,
        points="outliers",
        title=f"{label} Comparison Across Placement Outcomes",
        labels={feature_name: label, TARGET_COLUMN: "Placement Status"},
        template=_template(dark_mode),
    )
    fig.update_layout(showlegend=False, height=340, margin=dict(t=48, b=24, l=24, r=16), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def chart_prediction_probabilities(
    placed_prob: float,
    not_placed_prob: float,
    dark_mode: bool = False,
) -> go.Figure:
    prob_df = pd.DataFrame(
        {
            "Outcome": ["Likely Placed", "Likely Not Placed"],
            "Probability (%)": [placed_prob * 100.0, not_placed_prob * 100.0],
        }
    )
    fig = px.bar(
        prob_df,
        x="Probability (%)",
        y="Outcome",
        orientation="h",
        text="Probability (%)",
        color="Outcome",
        color_discrete_map={
            "Likely Placed": "#16a34a",
            "Likely Not Placed": "#dc2626",
        },
        title="Posterior Probability Breakdown",
        template=_template(dark_mode),
    )
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_layout(
        showlegend=False,
        xaxis_range=[0, 118],
        margin=dict(t=44, b=20, l=20, r=24),
        height=210,
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_likelihood_contributions(breakdown_df: pd.DataFrame, dark_mode: bool = False) -> go.Figure:
    plot_df = breakdown_df.sort_values("log_likelihood_contribution", ascending=True).copy()
    plot_df["Direction"] = plot_df["log_likelihood_contribution"].apply(
        lambda v: "Supports Placed" if v >= 0 else "Supports Not Placed"
    )
    fig = px.bar(
        plot_df,
        x="log_likelihood_contribution",
        y="label",
        orientation="h",
        color="Direction",
        color_discrete_map={
            "Supports Placed": "#16a34a",
            "Supports Not Placed": "#dc2626",
        },
        title="Log-Likelihood Contribution by Feature (Why This Result?)",
        labels={
            "log_likelihood_contribution": "Log-Likelihood Difference [log P(x|Placed) - log P(x|Not Placed)]",
            "label": "Feature",
        },
        template=_template(dark_mode),
    )
    fig.add_vline(x=0, line_width=1.5, line_dash="dash", line_color="#64748b")
    fig.update_layout(margin=dict(t=48, b=24, l=24, r=24), legend_title_text="", paper_bgcolor="rgba(0,0,0,0)")
    return fig
