"""Module 3 (Part 1): Model Evaluation & Result Visualization.

Evaluates the trained Naive Bayes Classifier strictly on unseen test data and
persists evaluation metrics, model run logs, and static visualization plots.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import CLASS_NAMES, METRICS_JSON_PATH, OUTPUTS_DIR, TARGET_COLUMN
from src.database import save_model_run


def evaluate_model(
    bundle: dict[str, Any],
    cleaned_df: pd.DataFrame | None = None,
    outputs_dir: Path = OUTPUTS_DIR,
    log_to_db: bool = True,
) -> dict[str, Any]:
    """Evaluate trained Naive Bayes pipeline on unseen test split and save outputs."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    pipeline = bundle["pipeline"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    test_dist = {
        "Not Placed": int((y_test == 0).sum()),
        "Placed": int((y_test == 1).sum()),
    }

    metrics = {
        "model_version": bundle.get("model_version", "GNB-v2.0"),
        "trained_at": bundle.get("trained_at", ""),
        "dataset_name": bundle.get("dataset_name", ""),
        "dataset_source": bundle.get("dataset_source", "synthetic_demo"),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "cv_accuracy_mean": round(float(bundle["cv_accuracy_mean"]), 4),
        "cv_accuracy_std": round(float(bundle["cv_accuracy_std"]), 4),
        "train_size": int(bundle["train_size"]),
        "test_size": int(bundle["test_size"]),
        "test_class_distribution": test_dist,
        "confusion_matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "roc_fpr": [round(float(x), 4) for x in fpr],
        "roc_tpr": [round(float(x), 4) for x in tpr],
        "priors": bundle["priors"],
        "selected_features": bundle["selected_features"],
        "classification_report": classification_report(
            y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        ),
    }

    with open(outputs_dir / METRICS_JSON_PATH.name, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if log_to_db:
        save_model_run(
            model_version=metrics["model_version"],
            dataset_name=metrics["dataset_name"],
            dataset_source=metrics["dataset_source"],
            selected_features=metrics["selected_features"],
            metrics=metrics,
        )

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        return metrics

    _plot_confusion_matrix(cm, outputs_dir / "confusion_matrix.png", plt, sns)
    _plot_roc_curve(y_test, y_prob, metrics["roc_auc"], outputs_dir / "roc_curve.png", plt)
    _plot_feature_importance(bundle["feature_ranking"], outputs_dir / "feature_importance.png", plt)

    if cleaned_df is not None:
        _plot_feature_distributions(cleaned_df, outputs_dir / "feature_distributions.png", plt, sns)

    return metrics


def _plot_confusion_matrix(cm: np.ndarray, save_path: Path, plt: Any, sns: Any) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Placement Status", fontsize=11)
    ax.set_ylabel("Actual Placement Status", fontsize=11)
    ax.set_title("Naive Bayes Confusion Matrix", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _plot_roc_curve(
    y_test: pd.Series,
    y_prob: np.ndarray,
    auc_score: float,
    save_path: Path,
    plt: Any,
) -> None:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.plot(fpr, tpr, color="#2563eb", lw=2.2, label=f"Gaussian Naive Bayes (AUC = {auc_score:.3f})")
    ax.plot([0, 1], [0, 1], color="#94a3b8", lw=1.2, linestyle="--", label="Random Baseline")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curve — Student Placement Prediction", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _plot_feature_importance(feature_ranking: pd.DataFrame, save_path: Path, plt: Any) -> None:
    df_plot = feature_ranking.sort_values("anova_f_score", ascending=True)
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    bars = ax.barh(df_plot["label"], df_plot["anova_f_score"], color="#0284c7")
    max_val = max(df_plot["anova_f_score"].max(), 1.0)
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.1f}",
            va="center",
            fontsize=9,
        )
    ax.set_xlabel("ANOVA F-Score (Statistical Association)", fontsize=11)
    ax.set_title("Factors Associated with Placement Success", fontsize=13, fontweight="bold")
    ax.set_xlim(0, max_val * 1.15)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _plot_feature_distributions(
    cleaned_df: pd.DataFrame,
    save_path: Path,
    plt: Any,
    sns: Any,
) -> None:
    candidates = [
        ("cgpa", "CGPA"),
        ("aptitude_score", "Aptitude Score"),
        ("technical_skills", "Technical Skills"),
        ("communication_skills", "Communication Skills"),
    ]
    available = [(c, t) for c, t in candidates if c in cleaned_df.columns]
    if not available:
        return

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    palette = {"Placed": "#16a34a", "Not Placed": "#dc2626"}

    for ax, (col, title) in zip(axes.flat, available):
        sns.kdeplot(
            data=cleaned_df,
            x=col,
            hue=TARGET_COLUMN,
            fill=True,
            common_norm=False,
            alpha=0.35,
            palette=palette,
            ax=ax,
        )
        ax.set_title(f"{title} Distribution by Placement Status", fontsize=11, fontweight="bold")
        ax.set_xlabel(title)

    fig.suptitle(
        "Academic & Skill Distributions: Placed vs. Not Placed",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
