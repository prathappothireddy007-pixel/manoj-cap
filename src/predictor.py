"""Module 3 (Part 2): Explainable Placement Prediction & Report Generation.

Validates student inputs, applies the trained Naive Bayes pipeline, computes
exact posterior probabilities and log-likelihood explanations ("Why This Result?"),
and supports batch scoring and downloadable prediction reports.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.config import CLASS_NAMES, DISPLAY_CLASS_NAMES, FEATURE_METADATA
from src.model import explain_bayes_prediction
from src.recommendations import generate_personalized_recommendations


def validate_student_input(
    student_input: dict[str, Any],
    required_features: list[str],
) -> tuple[bool, list[str]]:
    """Validate student feature inputs against defined schema bounds."""
    errors: list[str] = []
    for feat in required_features:
        if feat not in student_input or student_input[feat] is None:
            errors.append(f"Missing required field '{feat}'.")
            continue
        try:
            val = float(student_input[feat])
        except (TypeError, ValueError):
            errors.append(f"Invalid numeric value for '{feat}'.")
            continue
        if feat in FEATURE_METADATA:
            meta = FEATURE_METADATA[feat]
            if val < meta["min"] or val > meta["max"]:
                errors.append(
                    f"{meta['label']} must be between {meta['min']} and {meta['max']} (got {val})."
                )
    return len(errors) == 0, errors


def predict_student_placement(
    bundle: dict[str, Any],
    student_input: dict[str, Any],
) -> dict[str, Any]:
    """Predict placement status and generate genuine Naive Bayes explanations."""
    if not bundle or "pipeline" not in bundle or "selected_features" not in bundle:
        raise ValueError("Trained Naive Bayes model bundle is unavailable or invalid.")

    selected_features: list[str] = bundle["selected_features"]
    is_valid, errors = validate_student_input(student_input, selected_features)
    if not is_valid:
        raise ValueError("Input validation failed: " + "; ".join(errors))

    pipeline = bundle["pipeline"]
    row_df = pd.DataFrame([{feat: float(student_input[feat]) for feat in selected_features}])

    probs = pipeline.predict_proba(row_df)[0]
    pred_idx = int(probs[1] >= 0.5)
    raw_label = CLASS_NAMES[pred_idx]
    display_label = DISPLAY_CLASS_NAMES[raw_label]

    bayes_math = explain_bayes_prediction(bundle, student_input)
    breakdown_df: pd.DataFrame = bayes_math["feature_breakdown"]

    supporting_predicted = []
    supporting_opposite = []
    strengths = []
    improvement_factors = []

    for _, row in breakdown_df.iterrows():
        feat = row["feature"]
        label = row["label"]
        val = row["student_value"]
        placed_mean = row["placed_mean"]
        not_placed_mean = row["not_placed_mean"]
        log_contrib = float(row["log_likelihood_contribution"])
        unit = FEATURE_METADATA[feat]["unit"] if feat in FEATURE_METADATA else ""

        entry = {
            "feature": feat,
            "label": label,
            "value": val,
            "unit": unit,
            "placed_mean": placed_mean,
            "not_placed_mean": not_placed_mean,
            "log_likelihood_contribution": log_contrib,
            "likelihood_ratio": row["likelihood_ratio_placed_vs_not"],
        }

        if (raw_label == "Placed" and log_contrib >= 0) or (
            raw_label == "Not Placed" and log_contrib < 0
        ):
            supporting_predicted.append(entry)
        else:
            supporting_opposite.append(entry)

        # Compare against placed cohort mean (inverted for active_backlogs where lower is better)
        if feat == "active_backlogs":
            is_strong = val <= placed_mean
        else:
            is_strong = val >= placed_mean

        if is_strong or log_contrib > 0.15:
            strengths.append(
                f"{label}: {val:g} {unit} (Trained Placed avg: {placed_mean:g} {unit})"
            )
        else:
            improvement_factors.append(
                f"{label}: {val:g} {unit} (Trained Placed avg: {placed_mean:g} {unit})"
            )

    supporting_predicted.sort(
        key=lambda x: abs(x["log_likelihood_contribution"]), reverse=True
    )
    supporting_opposite.sort(
        key=lambda x: abs(x["log_likelihood_contribution"]), reverse=True
    )

    advisor = generate_personalized_recommendations(student_input)
    predicted_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    return {
        "prediction": raw_label,
        "display_prediction": display_label,
        "placed_probability": round(float(probs[1]), 4),
        "not_placed_probability": round(float(probs[0]), 4),
        "predicted_at": predicted_at,
        "model_version": bundle.get("model_version", "GNB-v2.0"),
        "bayes_math": bayes_math,
        "bayes_breakdown": breakdown_df,
        "supporting_predicted": supporting_predicted,
        "supporting_opposite": supporting_opposite,
        "strengths": strengths,
        "improvement_factors": improvement_factors,
        "recommendations": advisor["recommendations"],
        "checklist": advisor["checklist"],
        "statistical_disclaimer": (
            "Statistical Estimate Notice: This output is a posterior probability estimate "
            "computed by the trained Gaussian Naive Bayes model from historical/demonstration "
            "patterns. It indicates statistical association, not causation or a guarantee of employment."
        ),
    }


def predict_batch(
    bundle: dict[str, Any],
    students_df: pd.DataFrame,
) -> pd.DataFrame:
    """Predict placement outcomes for a batch DataFrame of student records."""
    selected_features: list[str] = bundle["selected_features"]
    missing = [c for c in selected_features if c not in students_df.columns]
    if missing:
        raise ValueError(f"Batch input is missing required model features: {missing}")

    pipeline = bundle["pipeline"]
    X = students_df[selected_features].apply(pd.to_numeric, errors="coerce")
    probs = pipeline.predict_proba(X)
    preds = (probs[:, 1] >= 0.5).astype(int)

    result = students_df.copy()
    result["predicted_status"] = [DISPLAY_CLASS_NAMES[CLASS_NAMES[int(p)]] for p in preds]
    result["placed_probability_%"] = (probs[:, 1] * 100.0).round(2)
    result["not_placed_probability_%"] = (probs[:, 0] * 100.0).round(2)
    return result


def format_prediction_report_markdown(
    prediction_id: str,
    student_id: str,
    student_name: str,
    input_features: dict[str, Any],
    predicted_status: str,
    placed_prob: float,
    not_placed_prob: float,
    model_version: str,
    timestamp: str,
) -> str:
    """Create a readable, printable Markdown report for an individual prediction."""
    advisor = generate_personalized_recommendations(input_features)
    lines = [
        "# Student Placement Prediction Report",
        "",
        f"- **Prediction ID:** {prediction_id}",
        f"- **Student ID:** {student_id}",
        f"- **Student Name:** {student_name}",
        f"- **Predicted Outcome:** {predicted_status}",
        f"- **Estimated Placement Probability:** {placed_prob * 100:.2f}%",
        f"- **Estimated Non-Placement Probability:** {not_placed_prob * 100:.2f}%",
        f"- **Model Version:** {model_version}",
        f"- **Generated At:** {timestamp}",
        "",
        "## Student Input Profile",
        "",
    ]
    for k, v in input_features.items():
        label = FEATURE_METADATA[k]["label"] if k in FEATURE_METADATA else k
        unit = FEATURE_METADATA[k]["unit"] if k in FEATURE_METADATA else ""
        lines.append(f"- **{label}:** {v} {unit}".strip())

    lines.extend(["", "## Personalized Improvement Recommendations", ""])
    for rec in advisor["recommendations"]:
        lines.append(
            f"- **[{rec['priority']} Priority] {rec['area']}** "
            f"(Current: {rec['current']} -> Target: {rec['target']}): {rec['action']}"
        )

    lines.extend(
        [
            "",
            "---",
            "*Note: This report is generated by an educational decision-support system using "
            "a Gaussian Naive Bayes Classifier. Probabilities represent statistical estimates "
            "and do not guarantee employment.*",
        ]
    )
    return "\n".join(lines)
