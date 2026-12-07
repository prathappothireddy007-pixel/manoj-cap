"""Comprehensive unit, mathematical, persistence, and UI tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import ALL_FEATURES, TARGET_COLUMN
from src.data_collection import (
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
    save_model_run,
    save_prediction_record,
    upsert_student_record,
)
from src.evaluation import evaluate_model
from src.model import explain_bayes_prediction, load_model_bundle, train_naive_bayes_model
from src.predictor import (
    format_prediction_report_markdown,
    predict_batch,
    predict_student_placement,
)
from src.preprocessing import (
    clean_dataset,
    inspect_dataset,
    normalize_target_series,
    validate_dataset_for_training,
)
from src.recommendations import generate_personalized_recommendations


def test_data_collection_and_sqlite_crud(tmp_path):
    df = generate_student_dataset(n_samples=160, include_noise_issues=True)
    assert len(df) > 160
    csv_path = tmp_path / "raw.csv"
    db_path = tmp_path / "students.db"
    save_collected_data(df, csv_path=csv_path, db_path=db_path)

    loaded_csv = load_collected_data(source="csv", csv_path=csv_path, db_path=db_path)
    loaded_db = load_collected_data(source="sqlite", csv_path=csv_path, db_path=db_path)
    assert len(loaded_csv) == len(df)
    assert len(loaded_db) <= len(df)  # deduplicated unique student_id in operational DB

    # CRUD operations
    new_student = {
        "student_id": "TEST999",
        "student_name": "Test Student",
        "cgpa": 8.5,
        "academic_marks": 83.0,
        "attendance": 90.0,
        "active_backlogs": 0,
        "aptitude_score": 80.0,
        "technical_skills": 8,
        "programming_skills": 8,
        "communication_skills": 8,
        "problem_solving": 8,
        "internships": 1,
        "certifications": 2,
        "projects": 3,
        TARGET_COLUMN: "Placed",
    }
    ok, _ = upsert_student_record(new_student, db_path=db_path)
    assert ok
    found = list_student_records(search="TEST999", db_path=db_path)
    assert len(found) == 1
    assert found.iloc[0]["student_name"] == "Test Student"

    new_student["cgpa"] = 9.0
    ok_upd, _ = upsert_student_record(new_student, db_path=db_path)
    assert ok_upd
    assert float(list_student_records(search="TEST999", db_path=db_path).iloc[0]["cgpa"]) == 9.0

    assert delete_student_record("TEST999", db_path=db_path)
    assert list_student_records(search="TEST999", db_path=db_path).empty

    tmpl = get_sample_csv_template()
    assert set(ALL_FEATURES).issubset(tmpl.columns)


def test_preprocessing_validation_and_format_normalization(tmp_path):
    raw_df = generate_student_dataset(n_samples=200, include_noise_issues=True)
    # Introduce inconsistent target formatting
    raw_df.loc[0, TARGET_COLUMN] = "yes"
    raw_df.loc[1, TARGET_COLUMN] = "0"
    norm = normalize_target_series(raw_df[TARGET_COLUMN])
    assert norm.iloc[0] == "Placed"
    assert norm.iloc[1] == "Not Placed"

    summary = inspect_dataset(raw_df)
    assert summary["duplicate_rows"] > 0
    assert summary["total_missing"] > 0
    assert summary["total_out_of_range"] > 0

    is_valid, issues = validate_dataset_for_training(raw_df)
    assert is_valid, issues

    clean_path = tmp_path / "cleaned.csv"
    cleaned_df, report = clean_dataset(raw_df, save_path=clean_path)
    assert report.duplicates_removed > 0
    assert report.out_of_range_values_detected > 0
    assert report.missing_values_detected > 0
    assert report.readiness_status == "Ready for Training"
    assert clean_path.exists()

    # Empty or tiny dataset fails validation
    bad_ok, bad_issues = validate_dataset_for_training(raw_df.head(5))
    assert not bad_ok
    assert len(bad_issues) > 0


def test_model_math_profiles_evaluation_and_error_handling(tmp_path):
    missing_path = tmp_path / "missing.joblib"
    with pytest.raises(FileNotFoundError):
        load_model_bundle(missing_path)

    raw_df = generate_student_dataset(n_samples=500, include_noise_issues=True)
    cleaned_df, clean_report = clean_dataset(raw_df, save_path=None)

    model_path = tmp_path / "nb_bundle.joblib"
    bundle = train_naive_bayes_model(
        cleaned_df,
        clean_report=clean_report,
        save_path=model_path,
    )
    loaded = load_model_bundle(model_path)
    assert loaded["model_version"] == bundle["model_version"]

    metrics = evaluate_model(
        bundle, cleaned_df=cleaned_df, outputs_dir=tmp_path, log_to_db=False
    )
    assert metrics["accuracy"] >= 0.70
    assert metrics["roc_auc"] >= 0.75
    assert (tmp_path / "confusion_matrix.png").exists()
    assert (tmp_path / "roc_curve.png").exists()
    assert (tmp_path / "feature_importance.png").exists()
    assert (tmp_path / "feature_distributions.png").exists()

    profiles = {
        "strong": {
            "cgpa": 9.2, "academic_marks": 90.0, "attendance": 95.0, "active_backlogs": 0,
            "aptitude_score": 90.0, "technical_skills": 9, "programming_skills": 9,
            "communication_skills": 9, "problem_solving": 9, "internships": 2,
            "certifications": 4, "projects": 4,
        },
        "average": {
            "cgpa": 7.1, "academic_marks": 70.0, "attendance": 79.0, "active_backlogs": 0,
            "aptitude_score": 62.0, "technical_skills": 6, "programming_skills": 6,
            "communication_skills": 6, "problem_solving": 6, "internships": 1,
            "certifications": 1, "projects": 2,
        },
        "weak": {
            "cgpa": 5.2, "academic_marks": 52.0, "attendance": 60.0, "active_backlogs": 3,
            "aptitude_score": 35.0, "technical_skills": 3, "programming_skills": 3,
            "communication_skills": 3, "problem_solving": 3, "internships": 0,
            "certifications": 0, "projects": 0,
        },
        "boundary_min": {
            "cgpa": 0.0, "academic_marks": 0.0, "attendance": 0.0, "active_backlogs": 15,
            "aptitude_score": 0.0, "technical_skills": 1, "programming_skills": 1,
            "communication_skills": 1, "problem_solving": 1, "internships": 0,
            "certifications": 0, "projects": 0,
        },
    }

    strong_res = predict_student_placement(bundle, profiles["strong"])
    avg_res = predict_student_placement(bundle, profiles["average"])
    weak_res = predict_student_placement(bundle, profiles["weak"])
    bmin_res = predict_student_placement(bundle, profiles["boundary_min"])

    assert strong_res["prediction"] == "Placed"
    assert weak_res["prediction"] == "Not Placed"
    assert bmin_res["prediction"] == "Not Placed"
    assert 0.0 <= avg_res["placed_probability"] <= 1.0

    # Verify exact mathematical consistency between logsumexp Bayes explanation and sklearn predict_proba
    for p in profiles.values():
        pred = predict_student_placement(bundle, p)
        bayes = explain_bayes_prediction(bundle, p)
        assert np.isclose(bayes["posterior_placed"], pred["placed_probability"], atol=1e-4)
        assert np.isclose(
            bayes["posterior_placed"] + bayes["posterior_not_placed"], 1.0, atol=1e-6
        )

    # Out-of-range input raises ValueError
    invalid_profile = dict(profiles["strong"], cgpa=12.0)
    with pytest.raises(ValueError):
        predict_student_placement(bundle, invalid_profile)

    # Recommendations check
    rec_out = generate_personalized_recommendations(profiles["weak"])
    assert any(r["priority"] == "High" for r in rec_out["recommendations"])
    assert len(rec_out["checklist"]) >= 3

    # Batch scoring
    batch = predict_batch(bundle, pd.DataFrame([profiles["strong"], profiles["weak"]]))
    assert list(batch["predicted_status"]) == ["Likely Placed", "Likely Not Placed"]


def test_prediction_history_and_model_run_persistence(tmp_path):
    db_path = tmp_path / "hist.db"
    init_database(db_path)

    pid = save_prediction_record(
        student_id="192411251",
        student_name="B. Sai Manoj Kumar",
        input_features={"cgpa": 8.2, "aptitude_score": 76.0},
        predicted_status="Likely Placed",
        placed_probability=0.92,
        not_placed_probability=0.08,
        model_version="GNB-v2.0",
        db_path=db_path,
    )
    hist = list_prediction_history(search="Manoj", status_filter="Likely Placed", db_path=db_path)
    assert len(hist) == 1
    assert hist.iloc[0]["prediction_id"] == pid

    md = format_prediction_report_markdown(
        prediction_id=pid,
        student_id="192411251",
        student_name="B. Sai Manoj Kumar",
        input_features={"cgpa": 8.2, "aptitude_score": 76.0},
        predicted_status="Likely Placed",
        placed_prob=0.92,
        not_placed_prob=0.08,
        model_version="GNB-v2.0",
        timestamp="2026-12-07 09:00:00 UTC",
    )
    assert "Student Placement Prediction Report" in md
    assert "192411251" in md

    assert delete_prediction_record(pid, db_path=db_path)
    assert list_prediction_history(db_path=db_path).empty

    save_model_run(
        model_version="GNB-v2.0",
        dataset_name="demo.csv",
        dataset_source="synthetic_demo",
        selected_features=["cgpa", "aptitude_score"],
        metrics={
            "train_size": 800,
            "test_size": 200,
            "accuracy": 0.85,
            "precision": 0.86,
            "recall": 0.84,
            "f1_score": 0.85,
            "roc_auc": 0.91,
            "cv_accuracy_mean": 0.84,
        },
        db_path=db_path,
    )
    latest = get_latest_model_run(db_path=db_path)
    assert latest is not None
    assert latest["model_version"] == "GNB-v2.0"


def test_streamlit_all_9_pages_render_without_exceptions():
    from streamlit.testing.v1 import AppTest

    nav_pages = [
        "📊  Overview",
        "🗂️  Student Data",
        "🔮  Placement Prediction",
        "📁  Dataset Management",
        "⚙️  Model Training",
        "📈  Performance Analysis",
        "🎯  Skill Recommendations",
        "🕒  Prediction History",
        "📘  About Project",
    ]
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception, f"Initial render failed: {at.exception}"

    for nav in nav_pages:
        at.sidebar.radio[0].set_value(nav).run()
        assert not at.exception, f"Page {nav} raised exception: {at.exception}"


def test_streamlit_prediction_form_and_dark_mode():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    # Toggle dark mode on
    at.sidebar.toggle[0].set_value(True).run()
    assert not at.exception

    # Navigate to Placement Prediction and click Predict Placement
    at.sidebar.radio[0].set_value("🔮  Placement Prediction").run()
    assert not at.exception

    # Submit the prediction form
    predict_buttons = [b for b in at.button if "Predict Placement" in b.label]
    assert len(predict_buttons) == 1
    predict_buttons[0].click().run()
    assert not at.exception

    # Verify Prediction History renders the newly saved record
    at.sidebar.radio[0].set_value("🔮  Placement Prediction").run()
    assert not at.exception
    at.sidebar.radio[0].set_value("🕒  Prediction History").run()
    assert not at.exception


def test_vercel_fastapi_endpoints():
    from fastapi.testclient import TestClient
    from api.index import app

    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Student Placement Prediction" in r_root.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ov = client.get("/api/overview")
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert len(ov["cohort_records"]) > 0
    assert "metrics" in ov

    r_pred = client.post(
        "/api/predict",
        json={
            "student_id": "API101",
            "student_name": "API Test Student",
            "save_history": True,
            "features": {
                "cgpa": 8.6, "academic_marks": 84.0, "attendance": 90.0,
                "active_backlogs": 0, "aptitude_score": 82.0,
                "technical_skills": 8, "programming_skills": 8,
                "communication_skills": 8, "problem_solving": 8,
                "internships": 1, "certifications": 2, "projects": 3,
            },
        },
    )
    assert r_pred.status_code == 200
    pred_data = r_pred.json()
    assert pred_data["prediction"] == "Placed"
    pid = pred_data["prediction_id"]
    assert pid is not None

    r_thresh = client.post("/api/threshold-eval", json={"threshold": 0.6})
    assert r_thresh.status_code == 200
    assert "confusion_matrix" in r_thresh.json()

    r_audit = client.get("/api/dataset/audit")
    assert r_audit.status_code == 200

    # Clean up test prediction from history
    r_del = client.delete(f"/api/history/{pid}")
    assert r_del.status_code == 200
