"""SQLite persistence layer for Student Records, Datasets, Model Runs, and Prediction History."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import ALL_FEATURES, DATA_DIR, DB_PATH, TARGET_COLUMN


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def init_database(db_path: Path = DB_PATH) -> None:
    """Create all application tables if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS student_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT UNIQUE NOT NULL,
                student_name TEXT NOT NULL DEFAULT '',
                cgpa REAL,
                academic_marks REAL,
                attendance REAL,
                active_backlogs INTEGER DEFAULT 0,
                aptitude_score REAL,
                technical_skills REAL,
                programming_skills REAL,
                communication_skills REAL,
                problem_solving REAL,
                internships INTEGER DEFAULT 0,
                certifications INTEGER DEFAULT 0,
                projects INTEGER DEFAULT 0,
                placement_status TEXT NOT NULL,
                data_source TEXT NOT NULL DEFAULT 'synthetic_demo',
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                prediction_id TEXT PRIMARY KEY,
                student_id TEXT,
                student_name TEXT,
                input_features_json TEXT NOT NULL,
                predicted_status TEXT NOT NULL,
                placed_probability REAL NOT NULL,
                not_placed_probability REAL NOT NULL,
                model_version TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_version TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                dataset_source TEXT NOT NULL,
                selected_features_json TEXT NOT NULL,
                train_size INTEGER NOT NULL,
                test_size INTEGER NOT NULL,
                accuracy REAL NOT NULL,
                precision_score REAL NOT NULL,
                recall_score REAL NOT NULL,
                f1_score REAL NOT NULL,
                roc_auc REAL NOT NULL,
                cv_accuracy_mean REAL NOT NULL,
                trained_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS datasets_registry (
                dataset_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                file_path TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _ensure_student_schema_migrated(conn: sqlite3.Connection) -> None:
    """Upgrade legacy student_records table if columns from v1 are missing."""
    existing_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(student_records)").fetchall()
    }
    required_cols = {
        "student_name": "TEXT NOT NULL DEFAULT ''",
        "active_backlogs": "INTEGER DEFAULT 0",
        "programming_skills": "REAL",
        "problem_solving": "REAL",
        "projects": "INTEGER DEFAULT 0",
        "data_source": "TEXT NOT NULL DEFAULT 'synthetic_demo'",
        "updated_at": "TEXT NOT NULL DEFAULT ''",
    }
    for col, col_def in required_cols.items():
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE student_records ADD COLUMN {col} {col_def}")


def replace_student_records(
    df: pd.DataFrame,
    data_source: str = "synthetic_demo",
    db_path: Path = DB_PATH,
) -> int:
    """Replace student_records table contents with a DataFrame."""
    init_database(db_path)
    records = df.copy()
    if "student_name" not in records.columns:
        records["student_name"] = ""
    if "data_source" not in records.columns:
        records["data_source"] = data_source
    if "updated_at" not in records.columns:
        records["updated_at"] = _utc_now()

    if "student_id" not in records.columns:
        records["student_id"] = [f"STU{10001 + i}" for i in range(len(records))]
    records["student_id"] = records["student_id"].astype(str).str.strip()
    records = records.drop_duplicates(subset=["student_id"], keep="first").reset_index(drop=True)

    cols = [
        "student_id",
        "student_name",
        *ALL_FEATURES,
        TARGET_COLUMN,
        "data_source",
        "updated_at",
    ]
    for col in cols:
        if col not in records.columns:
            records[col] = None

    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE IF EXISTS student_records")
        conn.commit()
    init_database(db_path)
    with sqlite3.connect(db_path) as conn:
        records[cols].to_sql("student_records", conn, if_exists="append", index=False)
    return len(records)


def list_student_records(
    search: str = "",
    status_filter: str = "All",
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """Fetch student records with optional search and status filters."""
    init_database(db_path)
    with sqlite3.connect(db_path) as conn:
        _ensure_student_schema_migrated(conn)
        df = pd.read_sql_query("SELECT * FROM student_records ORDER BY id DESC", conn)

    if df.empty:
        return df

    if status_filter in ("Placed", "Not Placed"):
        df = df[df[TARGET_COLUMN] == status_filter]

    if search.strip():
        q = search.strip().lower()
        mask = (
            df["student_id"].astype(str).str.lower().str.contains(q, na=False)
            | df["student_name"].astype(str).str.lower().str.contains(q, na=False)
        )
        df = df[mask]

    return df.reset_index(drop=True)


def upsert_student_record(
    record: dict[str, Any],
    db_path: Path = DB_PATH,
) -> tuple[bool, str]:
    """Insert or update a student record by student_id."""
    init_database(db_path)
    student_id = str(record.get("student_id", "")).strip()
    if not student_id:
        return False, "Student ID is required."

    now = _utc_now()
    with sqlite3.connect(db_path) as conn:
        _ensure_student_schema_migrated(conn)
        existing = conn.execute(
            "SELECT id FROM student_records WHERE student_id = ?", (student_id,)
        ).fetchone()

        values = (
            student_id,
            str(record.get("student_name", "")).strip(),
            float(record["cgpa"]),
            float(record["academic_marks"]),
            float(record["attendance"]),
            int(record["active_backlogs"]),
            float(record["aptitude_score"]),
            float(record["technical_skills"]),
            float(record["programming_skills"]),
            float(record["communication_skills"]),
            float(record["problem_solving"]),
            int(record["internships"]),
            int(record["certifications"]),
            int(record["projects"]),
            str(record[TARGET_COLUMN]),
            str(record.get("data_source", "user_entered")),
            now,
        )

        if existing:
            conn.execute(
                """
                UPDATE student_records
                SET student_name = ?, cgpa = ?, academic_marks = ?, attendance = ?,
                    active_backlogs = ?, aptitude_score = ?, technical_skills = ?,
                    programming_skills = ?, communication_skills = ?, problem_solving = ?,
                    internships = ?, certifications = ?, projects = ?, placement_status = ?,
                    data_source = ?, updated_at = ?
                WHERE student_id = ?
                """,
                values[1:] + (student_id,),
            )
            conn.commit()
            return True, f"Updated student record '{student_id}'."

        conn.execute(
            """
            INSERT INTO student_records (
                student_id, student_name, cgpa, academic_marks, attendance,
                active_backlogs, aptitude_score, technical_skills, programming_skills,
                communication_skills, problem_solving, internships, certifications,
                projects, placement_status, data_source, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            values,
        )
        conn.commit()
        return True, f"Added student record '{student_id}'."


def delete_student_record(student_id: str, db_path: Path = DB_PATH) -> bool:
    """Delete a student record by student_id."""
    init_database(db_path)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("DELETE FROM student_records WHERE student_id = ?", (student_id,))
        conn.commit()
        return cur.rowcount > 0


def save_prediction_record(
    student_id: str,
    student_name: str,
    input_features: dict[str, Any],
    predicted_status: str,
    placed_probability: float,
    not_placed_probability: float,
    model_version: str,
    db_path: Path = DB_PATH,
) -> str:
    """Persist a prediction entry to prediction_history."""
    init_database(db_path)
    prediction_id = f"PRED-{uuid.uuid4().hex[:8].upper()}"
    created_at = _utc_now()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO prediction_history (
                prediction_id, student_id, student_name, input_features_json,
                predicted_status, placed_probability, not_placed_probability,
                model_version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                prediction_id,
                student_id.strip() or "N/A",
                student_name.strip() or "Anonymous",
                json.dumps(input_features),
                predicted_status,
                float(placed_probability),
                float(not_placed_probability),
                model_version,
                created_at,
            ),
        )
        conn.commit()
    return prediction_id


def list_prediction_history(
    search: str = "",
    status_filter: str = "All",
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """Fetch stored prediction history records."""
    init_database(db_path)
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM prediction_history ORDER BY created_at DESC", conn
        )
    if df.empty:
        return df

    if status_filter != "All":
        df = df[df["predicted_status"] == status_filter]

    if search.strip():
        q = search.strip().lower()
        mask = (
            df["prediction_id"].astype(str).str.lower().str.contains(q, na=False)
            | df["student_id"].astype(str).str.lower().str.contains(q, na=False)
            | df["student_name"].astype(str).str.lower().str.contains(q, na=False)
        )
        df = df[mask]

    return df.reset_index(drop=True)


def delete_prediction_record(prediction_id: str, db_path: Path = DB_PATH) -> bool:
    """Delete a prediction history record by prediction_id."""
    init_database(db_path)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM prediction_history WHERE prediction_id = ?", (prediction_id,)
        )
        conn.commit()
        return cur.rowcount > 0


def save_model_run(
    model_version: str,
    dataset_name: str,
    dataset_source: str,
    selected_features: list[str],
    metrics: dict[str, Any],
    db_path: Path = DB_PATH,
) -> None:
    """Log a completed model training run."""
    init_database(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO model_runs (
                model_version, dataset_name, dataset_source, selected_features_json,
                train_size, test_size, accuracy, precision_score, recall_score,
                f1_score, roc_auc, cv_accuracy_mean, trained_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_version,
                dataset_name,
                dataset_source,
                json.dumps(selected_features),
                int(metrics["train_size"]),
                int(metrics["test_size"]),
                float(metrics["accuracy"]),
                float(metrics["precision"]),
                float(metrics["recall"]),
                float(metrics["f1_score"]),
                float(metrics["roc_auc"]),
                float(metrics["cv_accuracy_mean"]),
                _utc_now(),
            ),
        )
        conn.commit()


def get_latest_model_run(db_path: Path = DB_PATH) -> dict[str, Any] | None:
    """Return the most recent model training record, or None."""
    init_database(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM model_runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
    return dict(row) if row else None


def register_dataset(
    name: str,
    source_type: str,
    file_path: Path,
    row_count: int,
    db_path: Path = DB_PATH,
) -> str:
    """Register an imported or generated dataset in datasets_registry."""
    init_database(db_path)
    dataset_id = f"DS-{uuid.uuid4().hex[:8].upper()}"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO datasets_registry (
                dataset_id, name, source_type, file_path, row_count, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (dataset_id, name, source_type, str(file_path), int(row_count), _utc_now()),
        )
        conn.commit()
    return dataset_id


def list_registered_datasets(db_path: Path = DB_PATH) -> pd.DataFrame:
    """List datasets registered in the workspace."""
    init_database(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM datasets_registry ORDER BY created_at DESC", conn
        )
