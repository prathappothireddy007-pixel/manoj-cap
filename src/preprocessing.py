"""Module 2 (Part 1): Data Preprocessing, Validation & Feature Selection.

Implements dataset inspection, validation, duplicate removal, inconsistent format
normalization, out-of-range detection, and training-only statistical feature selection
without data leakage.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif, mutual_info_classif

from src.config import (
    ALL_FEATURES,
    CLEAN_CSV_PATH,
    DATA_DIR,
    FEATURE_METADATA,
    IDENTIFIER_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
)

TARGET_NORMALIZATION_MAP = {
    "placed": "Placed",
    "1": "Placed",
    "1.0": "Placed",
    "yes": "Placed",
    "true": "Placed",
    "y": "Placed",
    "not placed": "Not Placed",
    "not_placed": "Not Placed",
    "unplaced": "Not Placed",
    "0": "Not Placed",
    "0.0": "Not Placed",
    "no": "Not Placed",
    "false": "Not Placed",
    "n": "Not Placed",
}


@dataclass
class CleaningReport:
    """Summary of preprocessing actions executed on a dataset."""

    initial_rows: int
    duplicates_removed: int
    invalid_target_rows_removed: int
    out_of_range_values_detected: int
    missing_values_detected: int
    final_rows: int
    class_distribution: dict[str, int]
    readiness_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_target_series(series: pd.Series) -> pd.Series:
    """Normalize inconsistent target label strings into 'Placed' / 'Not Placed'."""
    cleaned = series.astype(str).str.strip().str.lower()
    return cleaned.map(TARGET_NORMALIZATION_MAP)


def inspect_dataset(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Inspect a raw or uploaded DataFrame for schema, missing, duplicate, and invalid values."""
    cols_to_check = feature_cols or [c for c in ALL_FEATURES if c in df.columns]
    missing_by_col = {col: int(df[col].isna().sum()) for col in df.columns}
    out_of_range_by_col: dict[str, int] = {}

    for col in cols_to_check:
        if col in FEATURE_METADATA and col in df.columns:
            meta = FEATURE_METADATA[col]
            series = pd.to_numeric(df[col], errors="coerce")
            invalid = (series < meta["min"]) | (series > meta["max"])
            out_of_range_by_col[col] = int(invalid.sum())

    dup_rows = int(df.duplicated().sum())
    dup_ids = (
        int(df["student_id"].duplicated().sum())
        if "student_id" in df.columns
        else 0
    )

    target_counts: dict[str, int] = {}
    if TARGET_COLUMN in df.columns:
        norm = normalize_target_series(df[TARGET_COLUMN])
        target_counts = {
            str(k): int(v) for k, v in norm.fillna("Invalid/Missing").value_counts().items()
        }

    return {
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "duplicate_rows": dup_rows,
        "duplicate_student_ids": dup_ids,
        "missing_values": missing_by_col,
        "total_missing": int(sum(missing_by_col.values())),
        "out_of_range_values": out_of_range_by_col,
        "total_out_of_range": int(sum(out_of_range_by_col.values())),
        "target_counts": target_counts,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }


def validate_dataset_for_training(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Validate whether a dataset satisfies requirements for Naive Bayes training."""
    issues: list[str] = []
    if df is None or df.empty:
        return False, ["Dataset is empty."]

    if len(df) < 20:
        issues.append(f"At least 20 records are required for reliable training (found {len(df)}).")

    if TARGET_COLUMN not in df.columns:
        issues.append(f"Missing target column '{TARGET_COLUMN}'.")
    else:
        norm_target = normalize_target_series(df[TARGET_COLUMN]).dropna()
        unique_classes = set(norm_target.unique())
        if unique_classes != {"Placed", "Not Placed"}:
            issues.append(
                f"Target column must contain both 'Placed' and 'Not Placed' classes (found: {sorted(unique_classes)})."
            )
        else:
            counts = norm_target.value_counts()
            if counts.min() < 5:
                issues.append("Each placement class must have at least 5 valid samples.")

    candidate_cols = feature_cols or [c for c in ALL_FEATURES if c in df.columns]
    if len(candidate_cols) < 2:
        issues.append("At least 2 valid predictive feature columns are required.")

    return len(issues) == 0, issues


def clean_dataset(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    save_path: Path | None = CLEAN_CSV_PATH,
    impute_for_export: bool = True,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Perform structural data cleaning without leaking split statistics.

    - Removes duplicate rows and duplicate student_ids.
    - Normalizes target labels and removes invalid targets.
    - Coerces numeric features and replaces out-of-range values with NaN.
    - Optionally writes an imputed export CSV for inspection; the ML pipeline
      still fits its own imputer strictly on X_train to guarantee zero leakage.
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)
    cols = feature_cols or [c for c in ALL_FEATURES if c in cleaned.columns]

    # 1. Remove exact duplicates and duplicate student IDs
    cleaned = cleaned.drop_duplicates()
    if "student_id" in cleaned.columns:
        cleaned["student_id"] = cleaned["student_id"].astype(str).str.strip()
        cleaned = cleaned.drop_duplicates(subset=["student_id"], keep="first")
    duplicates_removed = initial_rows - len(cleaned)

    # 2. Normalize and validate target column
    before_target = len(cleaned)
    cleaned[TARGET_COLUMN] = normalize_target_series(cleaned[TARGET_COLUMN])
    cleaned = cleaned[cleaned[TARGET_COLUMN].isin(["Placed", "Not Placed"])].copy()
    invalid_target_rows_removed = before_target - len(cleaned)

    # 3. Coerce numeric features and flag out-of-range values as NaN
    out_of_range_detected = 0
    missing_detected = 0
    for col in cols:
        if col not in cleaned.columns:
            continue
        raw_missing = int(cleaned[col].isna().sum())
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        coerced_missing = int(cleaned[col].isna().sum())
        missing_detected += coerced_missing

        if col in FEATURE_METADATA:
            meta = FEATURE_METADATA[col]
            invalid_mask = (cleaned[col] < meta["min"]) | (cleaned[col] > meta["max"])
            out_of_range_detected += int(invalid_mask.sum())
            cleaned.loc[invalid_mask, col] = np.nan

        # Ensure raw_missing tracked cleanly
        _ = raw_missing

    cleaned = cleaned.reset_index(drop=True)

    # 4. Prepare clean export DataFrame if requested (kept separate from ML leakage-free split)
    export_df = cleaned.copy()
    if impute_for_export:
        for col in cols:
            if col in export_df.columns and export_df[col].isna().any():
                med = float(export_df[col].median()) if not export_df[col].dropna().empty else 0.0
                if col in FEATURE_METADATA and FEATURE_METADATA[col]["kind"] == "discrete":
                    med = round(med)
                export_df[col] = export_df[col].fillna(med)

    if save_path is not None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        export_df.to_csv(save_path, index=False)

    class_dist = {str(k): int(v) for k, v in cleaned[TARGET_COLUMN].value_counts().items()}
    is_ready, _ = validate_dataset_for_training(export_df, feature_cols=cols)
    readiness = "Ready for Training" if is_ready else "Needs Attention"

    report = CleaningReport(
        initial_rows=initial_rows,
        duplicates_removed=duplicates_removed,
        invalid_target_rows_removed=invalid_target_rows_removed,
        out_of_range_values_detected=out_of_range_detected,
        missing_values_detected=missing_detected,
        final_rows=len(cleaned),
        class_distribution=class_dist,
        readiness_status=readiness,
    )
    return cleaned, report


def encode_features_and_target(
    df: pd.DataFrame,
    features: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictive features X (excluding identifiers) and binary target y."""
    cols = features or [c for c in ALL_FEATURES if c in df.columns]
    cols = [c for c in cols if c not in IDENTIFIER_COLUMNS and c != TARGET_COLUMN]
    X = df[cols].copy()
    y = df[TARGET_COLUMN].map({"Not Placed": 0, "Placed": 1}).astype(int)
    return X, y


def analyze_and_select_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    top_k: int | None = None,
    selection_mode: str = "auto",
) -> tuple[list[str], pd.DataFrame]:
    """Rank and select predictive features strictly using training split data."""
    # Temporary training-only median fill for statistical scoring
    X_filled = X_train.copy()
    for col in X_filled.columns:
        med = float(X_filled[col].median()) if not X_filled[col].dropna().empty else 0.0
        X_filled[col] = X_filled[col].fillna(med)

    f_scores, p_values = f_classif(X_filled, y_train)
    f_scores = np.nan_to_num(f_scores, nan=0.0)
    p_values = np.nan_to_num(p_values, nan=1.0)
    mi_scores = mutual_info_classif(X_filled, y_train, random_state=RANDOM_STATE)
    correlations = [
        float(X_filled[col].corr(y_train)) if X_filled[col].std() > 0 else 0.0
        for col in X_filled.columns
    ]

    ranking = pd.DataFrame(
        {
            "feature": X_filled.columns,
            "label": [
                FEATURE_METADATA[c]["label"] if c in FEATURE_METADATA else c
                for c in X_filled.columns
            ],
            "anova_f_score": np.round(f_scores, 4),
            "p_value": np.round(p_values, 6),
            "mutual_info": np.round(mi_scores, 4),
            "pearson_corr": np.round(correlations, 4),
        }
    ).sort_values(by=["anova_f_score", "mutual_info"], ascending=False)
    ranking = ranking.reset_index(drop=True)

    if selection_mode == "all":
        selected = ranking["feature"].tolist()
    elif selection_mode == "top_k" and top_k is not None:
        selected = ranking["feature"].head(max(2, top_k)).tolist()
    else:
        significant = ranking[ranking["p_value"] < 0.05]["feature"].tolist()
        selected = significant if len(significant) >= 2 else ranking["feature"].tolist()

    return selected, ranking
