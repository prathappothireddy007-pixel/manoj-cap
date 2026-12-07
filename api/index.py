"""FastAPI Serverless Backend for Vercel & Local Deployment.

Reuses the genuine Gaussian Naive Bayes pipeline, preprocessing, evaluation,
SQLite persistence, and recommendation modules from src/.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import (
    ALL_FEATURES,
    BASE_DIR,
    CLEAN_CSV_PATH,
    DATASET_SOURCE_LABELS,
    FEATURE_GROUPS,
    FEATURE_METADATA,
    IMPORTS_DIR,
    IS_VERCEL,
    METRICS_JSON_PATH,
    MODEL_BUNDLE_PATH,
    MODEL_VERSION,
    RAW_CSV_PATH,
    TARGET_COLUMN,
)
from src.data_collection import (
    collect_and_store_data,
    generate_student_dataset,
    get_sample_csv_template,
    load_collected_data,
    save_collected_data,
)
from src.database import (
    delete_prediction_record,
    delete_student_record,
    get_latest_model_run,
    init_database,
    list_prediction_history,
    list_student_records,
    register_dataset,
    save_prediction_record,
    upsert_student_record,
)
from src.evaluation import evaluate_model
from src.model import load_model_bundle, train_naive_bayes_model
from src.predictor import (
    format_prediction_report_markdown,
    predict_batch,
    predict_student_placement,
)
from src.preprocessing import (
    clean_dataset,
    inspect_dataset,
    validate_dataset_for_training,
)
from src.recommendations import generate_personalized_recommendations

app = FastAPI(
    title="Student Placement Prediction API (Naive Bayes)",
    version=MODEL_VERSION,
    description="UBA5312 Probabilistic Methods and Linear Algebra — Vercel FastAPI Backend",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATE: dict[str, Any] = {
    "bundle": None,
    "metrics": None,
    "cleaned_df": None,
    "raw_df": None,
    "active_dataset_path": str(RAW_CSV_PATH),
    "active_dataset_name": RAW_CSV_PATH.name,
    "active_dataset_source": "synthetic_demo",
}


def _bootstrap_if_needed(force_retrain: bool = False) -> dict[str, Any]:
    """Load or safely rebuild dataset, trained Naive Bayes model, and metrics."""
    init_database()
    if (
        not force_retrain
        and _STATE["bundle"] is not None
        and _STATE["metrics"] is not None
        and _STATE["cleaned_df"] is not None
    ):
        return _STATE

    bundle = None
    metrics = None
    cleaned_df = None
    raw_df = None

    if not force_retrain and MODEL_BUNDLE_PATH.exists() and CLEAN_CSV_PATH.exists() and METRICS_JSON_PATH.exists():
        try:
            bundle = load_model_bundle(MODEL_BUNDLE_PATH)
            cleaned_df = pd.read_csv(CLEAN_CSV_PATH)
            with open(METRICS_JSON_PATH, encoding="utf-8") as f:
                metrics = json.load(f)
            # Smoke-check compatibility with current sklearn runtime
            sample_row = bundle["X_test"].iloc[[0]]
            _ = bundle["pipeline"].predict_proba(sample_row)
            raw_df = load_collected_data(source="csv") if RAW_CSV_PATH.exists() else cleaned_df.copy()
        except Exception:
            bundle = None

    if bundle is None:
        if RAW_CSV_PATH.exists():
            raw_df = pd.read_csv(RAW_CSV_PATH)
        else:
            raw_df = collect_and_store_data(n_samples=1000)
        cleaned_df, clean_report = clean_dataset(raw_df)
        bundle = train_naive_bayes_model(
            cleaned_df,
            dataset_name=RAW_CSV_PATH.name,
            dataset_source="synthetic_demo",
            clean_report=clean_report,
        )
        metrics = evaluate_model(bundle, cleaned_df=cleaned_df)

    _STATE["bundle"] = bundle
    _STATE["metrics"] = metrics
    _STATE["cleaned_df"] = cleaned_df
    _STATE["raw_df"] = raw_df
    return _STATE


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records"))


class PredictRequest(BaseModel):
    student_id: str = ""
    student_name: str = ""
    save_history: bool = False
    features: dict[str, float]


class TrainRequest(BaseModel):
    data_source: str = "active_csv"
    test_size: float = Field(default=0.2, ge=0.15, le=0.45)
    selection_mode: str = "auto"
    top_k: int | None = None
    feature_cols: list[str] | None = None


class StudentRecordPayload(BaseModel):
    student_id: str
    student_name: str = ""
    cgpa: float
    academic_marks: float
    attendance: float
    active_backlogs: int = 0
    aptitude_score: float
    technical_skills: float
    programming_skills: float
    communication_skills: float
    problem_solving: float
    internships: int = 0
    certifications: int = 0
    projects: int = 0
    placement_status: str


class RegenerateDemoRequest(BaseModel):
    n_samples: int = Field(default=1000, ge=100, le=3000)
    seed: int = Field(default=42, ge=1, le=99999)


class ThresholdRequest(BaseModel):
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)


@app.get("/")
def serve_frontend():
    """Serve static frontend locally (on Vercel CDN serves public/index.html)."""
    index_path = BASE_DIR / "public" / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "Student Placement Prediction API is running."}


@app.get("/api/health")
def health():
    state = _bootstrap_if_needed()
    return {
        "status": "ok",
        "is_vercel": IS_VERCEL,
        "model_version": state["bundle"].get("model_version", MODEL_VERSION),
        "trained_at": state["bundle"].get("trained_at", ""),
    }


@app.get("/api/overview")
def get_overview():
    state = _bootstrap_if_needed()
    bundle = state["bundle"]
    metrics = state["metrics"]
    cleaned_df: pd.DataFrame = state["cleaned_df"]
    history_df = list_prediction_history()
    latest_run = get_latest_model_run()

    # Keep payload fast & clean for interactive client-side filtering/charts
    cohort_cols = [c for c in [*ALL_FEATURES, TARGET_COLUMN] if c in cleaned_df.columns]
    cohort_records = _df_to_records(cleaned_df[cohort_cols])

    return {
        "is_vercel": IS_VERCEL,
        "feature_metadata": FEATURE_METADATA,
        "feature_groups": FEATURE_GROUPS,
        "all_features": ALL_FEATURES,
        "dataset_source": bundle.get("dataset_source", "synthetic_demo"),
        "dataset_source_label": DATASET_SOURCE_LABELS.get(
            bundle.get("dataset_source", "synthetic_demo"), "Synthetic Demonstration Dataset"
        ),
        "dataset_name": bundle.get("dataset_name", RAW_CSV_PATH.name),
        "selected_features": bundle["selected_features"],
        "priors": bundle["priors"],
        "gaussian_params": _df_to_records(bundle["gaussian_params"]),
        "feature_ranking": _df_to_records(bundle["feature_ranking"]),
        "metrics": metrics,
        "latest_run": latest_run,
        "trained_at": (latest_run or {}).get("trained_at") or bundle.get("trained_at", ""),
        "total_predictions": int(len(history_df)),
        "recent_history": _df_to_records(history_df.head(8)),
        "cohort_records": cohort_records,
    }


@app.post("/api/predict")
def api_predict(req: PredictRequest):
    state = _bootstrap_if_needed()
    bundle = state["bundle"]
    try:
        res = predict_student_placement(bundle, req.features)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    prediction_id = None
    if req.save_history:
        prediction_id = save_prediction_record(
            student_id=req.student_id,
            student_name=req.student_name,
            input_features=req.features,
            predicted_status=res["display_prediction"],
            placed_probability=res["placed_probability"],
            not_placed_probability=res["not_placed_probability"],
            model_version=res["model_version"],
        )

    return {
        "prediction_id": prediction_id,
        "prediction": res["prediction"],
        "display_prediction": res["display_prediction"],
        "placed_probability": res["placed_probability"],
        "not_placed_probability": res["not_placed_probability"],
        "predicted_at": res["predicted_at"],
        "model_version": res["model_version"],
        "statistical_disclaimer": res["statistical_disclaimer"],
        "supporting_predicted": res["supporting_predicted"],
        "supporting_opposite": res["supporting_opposite"],
        "strengths": res["strengths"],
        "improvement_factors": res["improvement_factors"],
        "recommendations": res["recommendations"],
        "checklist": res["checklist"],
        "bayes_math": {
            "log_prior_not_placed": res["bayes_math"]["log_prior_not_placed"],
            "log_prior_placed": res["bayes_math"]["log_prior_placed"],
            "total_log_likelihood_not_placed": res["bayes_math"]["total_log_likelihood_not_placed"],
            "total_log_likelihood_placed": res["bayes_math"]["total_log_likelihood_placed"],
            "joint_log_not_placed": res["bayes_math"]["joint_log_not_placed"],
            "joint_log_placed": res["bayes_math"]["joint_log_placed"],
            "log_evidence": res["bayes_math"]["log_evidence"],
            "posterior_not_placed": res["bayes_math"]["posterior_not_placed"],
            "posterior_placed": res["bayes_math"]["posterior_placed"],
            "feature_breakdown": _df_to_records(res["bayes_breakdown"]),
        },
    }


@app.post("/api/threshold-eval")
def api_threshold_eval(req: ThresholdRequest):
    state = _bootstrap_if_needed()
    bundle = state["bundle"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]
    y_prob = bundle["pipeline"].predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= req.threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    return {
        "threshold": req.threshold,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


@app.post("/api/train")
def api_train(req: TrainRequest):
    state = _bootstrap_if_needed()
    if req.data_source == "student_db":
        source_df = list_student_records()
        dataset_name = "student_records (SQLite)"
        dataset_source = "student_db"
    else:
        active_path = Path(state["active_dataset_path"])
        source_df = pd.read_csv(active_path) if active_path.exists() else state["raw_df"]
        dataset_name = state["active_dataset_name"]
        dataset_source = state["active_dataset_source"]

    usable = [c for c in (req.feature_cols or ALL_FEATURES) if c in source_df.columns]
    is_valid, issues = validate_dataset_for_training(source_df, feature_cols=usable)
    if not is_valid:
        raise HTTPException(status_code=400, detail="; ".join(issues))

    cleaned_df, clean_report = clean_dataset(source_df, feature_cols=usable)
    new_bundle = train_naive_bayes_model(
        cleaned_df,
        feature_cols=usable,
        test_size=req.test_size,
        selection_mode=req.selection_mode,
        top_k_features=req.top_k if req.selection_mode == "top_k" else None,
        dataset_name=dataset_name,
        dataset_source=dataset_source,
        clean_report=clean_report,
    )
    new_metrics = evaluate_model(new_bundle, cleaned_df=cleaned_df)

    _STATE["bundle"] = new_bundle
    _STATE["metrics"] = new_metrics
    _STATE["cleaned_df"] = cleaned_df

    return {
        "preprocessing_summary": clean_report.to_dict(),
        "metrics": new_metrics,
        "selected_features": new_bundle["selected_features"],
        "priors": new_bundle["priors"],
        "gaussian_params": _df_to_records(new_bundle["gaussian_params"]),
        "feature_ranking": _df_to_records(new_bundle["feature_ranking"]),
        "trained_at": new_bundle["trained_at"],
    }


@app.get("/api/students")
def api_list_students(
    search: str = Query(default=""),
    status: str = Query(default="All"),
):
    _bootstrap_if_needed()
    df = list_student_records(search=search, status_filter=status)
    return {"total": int(len(df)), "records": _df_to_records(df.head(250))}


@app.post("/api/students")
def api_upsert_student(payload: StudentRecordPayload):
    _bootstrap_if_needed()
    rec = payload.model_dump()
    rec["data_source"] = "user_entered"
    ok, msg = upsert_student_record(rec)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"message": msg}


@app.delete("/api/students/{student_id}")
def api_delete_student(student_id: str):
    _bootstrap_if_needed()
    if not delete_student_record(student_id):
        raise HTTPException(status_code=404, detail=f"Student '{student_id}' not found.")
    return {"message": f"Deleted student '{student_id}'."}


@app.get("/api/dataset/audit")
def api_dataset_audit():
    state = _bootstrap_if_needed()
    raw_df = state["raw_df"]
    cleaned_df = state["cleaned_df"]
    summary = inspect_dataset(raw_df)
    return {
        "dataset_name": state["active_dataset_name"],
        "dataset_source": state["active_dataset_source"],
        "dataset_source_label": DATASET_SOURCE_LABELS.get(
            state["active_dataset_source"], state["active_dataset_source"]
        ),
        "summary": summary,
        "preview": _df_to_records(raw_df.head(20)),
        "cleaned_csv": cleaned_df.to_csv(index=False),
        "template_csv": get_sample_csv_template().to_csv(index=False),
    }


@app.post("/api/dataset/upload")
async def api_dataset_upload(file: UploadFile = File(...)):
    _bootstrap_if_needed()
    raw_bytes = await file.read()
    try:
        up_df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

    usable = [c for c in ALL_FEATURES if c in up_df.columns]
    is_valid, issues = validate_dataset_for_training(up_df, feature_cols=usable)
    if not is_valid:
        raise HTTPException(status_code=400, detail="; ".join(issues))

    IMPORTS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = IMPORTS_DIR / (file.filename or "uploaded_dataset.csv")
    up_df.to_csv(save_path, index=False)
    register_dataset(save_path.name, "user_provided", save_path, len(up_df))

    cleaned_up, report = clean_dataset(up_df, feature_cols=usable)
    _STATE["raw_df"] = up_df
    _STATE["cleaned_df"] = cleaned_up
    _STATE["active_dataset_path"] = str(save_path)
    _STATE["active_dataset_name"] = save_path.name
    _STATE["active_dataset_source"] = "user_provided"

    return {
        "message": f"Uploaded and validated '{save_path.name}' ({len(cleaned_up)} clean rows).",
        "cleaning_report": report.to_dict(),
    }


@app.post("/api/dataset/regenerate")
def api_dataset_regenerate(req: RegenerateDemoRequest):
    _bootstrap_if_needed()
    df_new = generate_student_dataset(
        n_samples=req.n_samples, seed=req.seed, include_noise_issues=True
    )
    save_collected_data(df_new, data_source="synthetic_demo")
    cleaned_df, report = clean_dataset(df_new)
    _STATE["raw_df"] = df_new
    _STATE["cleaned_df"] = cleaned_df
    _STATE["active_dataset_path"] = str(RAW_CSV_PATH)
    _STATE["active_dataset_name"] = RAW_CSV_PATH.name
    _STATE["active_dataset_source"] = "synthetic_demo"
    return {
        "message": f"Generated {len(df_new)} synthetic demonstration records (seed={req.seed}).",
        "cleaning_report": report.to_dict(),
    }


@app.post("/api/batch-predict")
async def api_batch_predict(file: UploadFile = File(...)):
    state = _bootstrap_if_needed()
    raw_bytes = await file.read()
    try:
        batch_df = pd.read_csv(io.BytesIO(raw_bytes))
        scored = predict_batch(state["bundle"], batch_df)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"total": int(len(scored)), "records": _df_to_records(scored), "csv": scored.to_csv(index=False)}


@app.post("/api/recommendations")
def api_recommendations(features: dict[str, Any]):
    return generate_personalized_recommendations(features)


@app.get("/api/history")
def api_list_history(
    search: str = Query(default=""),
    status: str = Query(default="All"),
):
    _bootstrap_if_needed()
    df = list_prediction_history(search=search, status_filter=status)
    return {"total": int(len(df)), "records": _df_to_records(df), "csv": df.to_csv(index=False) if not df.empty else ""}


@app.delete("/api/history/{prediction_id}")
def api_delete_history(prediction_id: str):
    _bootstrap_if_needed()
    if not delete_prediction_record(prediction_id):
        raise HTTPException(status_code=404, detail=f"Prediction '{prediction_id}' not found.")
    return {"message": f"Deleted '{prediction_id}'."}


@app.get("/api/history/{prediction_id}/report")
def api_history_report(prediction_id: str):
    _bootstrap_if_needed()
    df = list_prediction_history(search=prediction_id)
    match = df[df["prediction_id"] == prediction_id]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Prediction '{prediction_id}' not found.")
    row = match.iloc[0]
    md = format_prediction_report_markdown(
        prediction_id=row["prediction_id"],
        student_id=row["student_id"],
        student_name=row["student_name"],
        input_features=json.loads(row["input_features_json"]),
        predicted_status=row["predicted_status"],
        placed_prob=float(row["placed_probability"]),
        not_placed_prob=float(row["not_placed_probability"]),
        model_version=row["model_version"],
        timestamp=row["created_at"],
    )
    return PlainTextResponse(
        content=md,
        headers={"Content-Disposition": f'attachment; filename="{prediction_id}_report.md"'},
    )
