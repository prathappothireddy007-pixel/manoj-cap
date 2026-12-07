"""Module 2 (Part 2): Gaussian Naive Bayes Classifier & Probabilistic Calculations.

Trains a Gaussian Naive Bayes Classifier strictly on preprocessed training splits,
prevents data leakage, exposes exact priors, Gaussian parameters, and performs
numerically stable log-probability Bayes' theorem explanations.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

from src.config import (
    CLASS_NAMES,
    FEATURE_METADATA,
    MODEL_BUNDLE_PATH,
    MODEL_VERSION,
    MODELS_DIR,
    RANDOM_STATE,
)
from src.preprocessing import (
    CleaningReport,
    analyze_and_select_features,
    encode_features_and_target,
)


def train_naive_bayes_model(
    cleaned_df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    test_size: float = 0.2,
    selection_mode: str = "auto",
    top_k_features: int | None = None,
    dataset_name: str = "student_placement_raw.csv",
    dataset_source: str = "synthetic_demo",
    clean_report: CleaningReport | None = None,
    save_path: Path | None = MODEL_BUNDLE_PATH,
) -> dict[str, Any]:
    """Train a Gaussian Naive Bayes model with stratified split and zero data leakage."""
    X_all, y_all = encode_features_and_target(cleaned_df, features=feature_cols)

    X_train_full, X_test_full, y_train, y_test = train_test_split(
        X_all,
        y_all,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y_all,
    )

    selected_features, feature_ranking = analyze_and_select_features(
        X_train_full,
        y_train,
        top_k=top_k_features,
        selection_mode=selection_mode,
    )

    X_train = X_train_full[selected_features]
    X_test = X_test_full[selected_features]

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", GaussianNB()),
        ]
    )
    pipeline.fit(X_train, y_train)

    n_splits = min(5, int(y_train.value_counts().min()))
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())
    else:
        cv_mean = float(pipeline.score(X_train, y_train))
        cv_std = 0.0

    nb: GaussianNB = pipeline.named_steps["classifier"]
    priors = {
        CLASS_NAMES[i]: float(nb.class_prior_[i]) for i in range(len(CLASS_NAMES))
    }

    gaussian_params = []
    for idx, feat in enumerate(selected_features):
        label = FEATURE_METADATA[feat]["label"] if feat in FEATURE_METADATA else feat
        gaussian_params.append(
            {
                "feature": feat,
                "label": label,
                "not_placed_mean": float(nb.theta_[0, idx]),
                "not_placed_var": float(nb.var_[0, idx]),
                "not_placed_std": float(np.sqrt(nb.var_[0, idx])),
                "placed_mean": float(nb.theta_[1, idx]),
                "placed_var": float(nb.var_[1, idx]),
                "placed_std": float(np.sqrt(nb.var_[1, idx])),
            }
        )

    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    bundle = {
        "model_version": MODEL_VERSION,
        "trained_at": trained_at,
        "dataset_name": dataset_name,
        "dataset_source": dataset_source,
        "preprocessing_summary": clean_report.to_dict() if clean_report else None,
        "pipeline": pipeline,
        "selected_features": selected_features,
        "feature_ranking": feature_ranking,
        "priors": priors,
        "gaussian_params": pd.DataFrame(gaussian_params),
        "cv_accuracy_mean": cv_mean,
        "cv_accuracy_std": cv_std,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "test_size_ratio": float(test_size),
        "selection_mode": selection_mode,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }

    if save_path is not None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, save_path)

    return bundle


def load_model_bundle(path: Path = MODEL_BUNDLE_PATH) -> dict[str, Any]:
    """Load a persisted Naive Bayes model bundle safely."""
    if not path.exists():
        raise FileNotFoundError(
            f"No trained Naive Bayes model found at '{path}'. Please train the model first."
        )
    bundle = joblib.load(path)
    required_keys = {"pipeline", "selected_features", "priors", "gaussian_params"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle.keys()):
        raise ValueError("Saved model bundle is corrupted or incompatible.")
    return bundle


def explain_bayes_prediction(
    bundle: dict[str, Any],
    student_input: dict[str, float],
) -> dict[str, Any]:
    """Compute numerically stable Gaussian log-likelihoods and Bayes posterior breakdown.

    Uses log-space summation and logsumexp normalization to match sklearn GaussianNB
    without floating-point underflow.
    """
    pipeline: Pipeline = bundle["pipeline"]
    selected_features: list[str] = bundle["selected_features"]
    imputer: SimpleImputer = pipeline.named_steps["imputer"]
    nb: GaussianNB = pipeline.named_steps["classifier"]

    row_df = pd.DataFrame([{feat: float(student_input[feat]) for feat in selected_features}])
    x_transformed = imputer.transform(row_df)[0]

    log_prior_0 = float(np.log(nb.class_prior_[0]))
    log_prior_1 = float(np.log(nb.class_prior_[1]))

    total_log_like_0 = 0.0
    total_log_like_1 = 0.0
    rows = []

    for idx, feat in enumerate(selected_features):
        val = float(x_transformed[idx])
        mu_0, var_0 = float(nb.theta_[0, idx]), float(nb.var_[0, idx])
        mu_1, var_1 = float(nb.theta_[1, idx]), float(nb.var_[1, idx])

        log_p_0 = float(-0.5 * np.log(2.0 * np.pi * var_0) - ((val - mu_0) ** 2) / (2.0 * var_0))
        log_p_1 = float(-0.5 * np.log(2.0 * np.pi * var_1) - ((val - mu_1) ** 2) / (2.0 * var_1))

        total_log_like_0 += log_p_0
        total_log_like_1 += log_p_1

        log_diff = log_p_1 - log_p_0
        likelihood_ratio = float(np.exp(np.clip(log_diff, -50.0, 50.0)))
        label = FEATURE_METADATA[feat]["label"] if feat in FEATURE_METADATA else feat

        rows.append(
            {
                "feature": feat,
                "label": label,
                "student_value": val,
                "placed_mean": round(mu_1, 3),
                "placed_var": round(var_1, 4),
                "not_placed_mean": round(mu_0, 3),
                "not_placed_var": round(var_0, 4),
                "log_p_x_given_placed": round(log_p_1, 4),
                "log_p_x_given_not_placed": round(log_p_0, 4),
                "log_likelihood_contribution": round(log_diff, 4),
                "likelihood_ratio_placed_vs_not": round(likelihood_ratio, 3),
                "supports": "Likely Placed" if log_diff >= 0.0 else "Likely Not Placed",
            }
        )

    joint_log_0 = log_prior_0 + total_log_like_0
    joint_log_1 = log_prior_1 + total_log_like_1
    log_evidence = float(logsumexp([joint_log_0, joint_log_1]))

    post_0 = float(np.exp(joint_log_0 - log_evidence))
    post_1 = float(np.exp(joint_log_1 - log_evidence))

    return {
        "feature_breakdown": pd.DataFrame(rows),
        "log_prior_not_placed": log_prior_0,
        "log_prior_placed": log_prior_1,
        "total_log_likelihood_not_placed": total_log_like_0,
        "total_log_likelihood_placed": total_log_like_1,
        "joint_log_not_placed": joint_log_0,
        "joint_log_placed": joint_log_1,
        "log_evidence": log_evidence,
        "posterior_not_placed": post_0,
        "posterior_placed": post_1,
    }
