"""Module 1: Student Data Collection & Demonstration Dataset Generator.

Generates a reproducible, clearly labelled synthetic demonstration student
placement dataset (with Academic, Skill, and Experience attributes) and
persists records in CSV and SQLite formats.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ALL_FEATURES,
    DATA_DIR,
    DB_PATH,
    RANDOM_STATE,
    RAW_CSV_PATH,
    TARGET_COLUMN,
)
from src.database import init_database, register_dataset, replace_student_records

FIRST_NAMES = [
    "Aarav", "Ananya", "Karthik", "Divya", "Rohan", "Sneha", "Vikram", "Priya",
    "Arjun", "Meera", "Siddharth", "Nandini", "Rahul", "Kavya", "Aditya", "Pooja",
    "Nikhil", "Swathi", "Pranav", "Harini", "Manoj", "Deepika", "Surya", "Lakshmi",
]
LAST_INITIALS = ["S.", "K.", "R.", "M.", "V.", "P.", "N.", "B.", "G.", "T."]


def generate_student_dataset(
    n_samples: int = 1000,
    seed: int = RANDOM_STATE,
    include_noise_issues: bool = True,
) -> pd.DataFrame:
    """Create a reproducible synthetic demonstration student placement dataset.

    Note: Records generated here are synthetic demonstration records intended
    for academic verification and should not be represented as real historical
    university records.
    """
    rng = np.random.default_rng(seed)

    student_ids = [f"1924{10001 + i}" for i in range(n_samples)]
    firsts = rng.choice(FIRST_NAMES, size=n_samples)
    lasts = rng.choice(LAST_INITIALS, size=n_samples)
    student_names = [f"{f} {l}" for f, l in zip(firsts, lasts)]

    cgpa = np.clip(rng.normal(7.45, 1.05, n_samples), 4.5, 9.95).round(2)
    academic_marks = np.clip(
        cgpa * 9.2 + rng.normal(4.0, 5.2, n_samples), 45.0, 98.5
    ).round(1)
    attendance = np.clip(rng.normal(82.0, 9.5, n_samples), 50.0, 100.0).round(1)

    # Students with higher CGPA tend to have fewer active backlogs
    backlog_lambda = np.clip(1.6 - (cgpa - 6.0) * 0.42, 0.05, 3.0)
    active_backlogs = np.clip(rng.poisson(backlog_lambda), 0, 8).astype(int)

    aptitude_score = np.clip(
        40.0 + (cgpa - 5.0) * 7.5 + rng.normal(0.0, 11.5, n_samples), 25.0, 99.0
    ).round(1)
    technical_skills = np.clip(
        np.round(3.6 + (cgpa - 5.0) * 0.85 + rng.normal(0.0, 1.4, n_samples)), 1, 10
    ).astype(int)
    programming_skills = np.clip(
        np.round(technical_skills + rng.normal(0.0, 1.1, n_samples)), 1, 10
    ).astype(int)
    communication_skills = np.clip(
        np.round(5.8 + rng.normal(0.0, 1.7, n_samples)), 1, 10
    ).astype(int)
    problem_solving = np.clip(
        np.round(0.5 * technical_skills + 0.04 * aptitude_score + rng.normal(0.0, 1.1, n_samples)),
        1,
        10,
    ).astype(int)

    internships = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.34, 0.40, 0.19, 0.07])
    certifications = rng.choice(
        [0, 1, 2, 3, 4, 5], size=n_samples, p=[0.18, 0.27, 0.25, 0.17, 0.09, 0.04]
    )
    projects = np.clip(
        np.round(1.5 + 0.25 * technical_skills + rng.normal(0.0, 1.0, n_samples)), 0, 8
    ).astype(int)

    logit = (
        1.10 * (cgpa - 7.1)
        + 0.03 * (academic_marks - 70.0)
        + 0.02 * (attendance - 78.0)
        - 0.85 * active_backlogs
        + 0.055 * (aptitude_score - 62.0)
        + 0.42 * (technical_skills - 5.8)
        + 0.40 * (programming_skills - 5.8)
        + 0.42 * (communication_skills - 5.8)
        + 0.30 * (problem_solving - 5.8)
        + 0.55 * (internships - 0.8)
        + 0.20 * (certifications - 1.5)
        + 0.25 * (projects - 2.0)
        + rng.normal(0.0, 0.90, n_samples)
    )
    placement_prob = 1.0 / (1.0 + np.exp(-logit))
    placed_flags = rng.binomial(1, placement_prob)
    placement_status = np.where(placed_flags == 1, "Placed", "Not Placed")

    df = pd.DataFrame(
        {
            "student_id": student_ids,
            "student_name": student_names,
            "cgpa": cgpa,
            "academic_marks": academic_marks,
            "attendance": attendance,
            "active_backlogs": active_backlogs.astype(float),
            "aptitude_score": aptitude_score,
            "technical_skills": technical_skills.astype(float),
            "programming_skills": programming_skills.astype(float),
            "communication_skills": communication_skills.astype(float),
            "problem_solving": problem_solving.astype(float),
            "internships": internships.astype(float),
            "certifications": certifications.astype(float),
            "projects": projects.astype(float),
            TARGET_COLUMN: placement_status,
        }
    )

    if include_noise_issues:
        for col in [
            "cgpa",
            "academic_marks",
            "attendance",
            "aptitude_score",
            "technical_skills",
            "programming_skills",
            "communication_skills",
            "problem_solving",
        ]:
            missing_idx = rng.choice(
                df.index, size=max(3, int(0.01 * n_samples)), replace=False
            )
            df.loc[missing_idx, col] = np.nan

        if n_samples >= 150:
            df.loc[5, "cgpa"] = 12.4
            df.loc[19, "cgpa"] = -1.5
            df.loc[42, "attendance"] = 114.0
            df.loc[77, "aptitude_score"] = -10.0
            df.loc[103, "technical_skills"] = 15.0
            df.loc[144, "communication_skills"] = 0.0

        duplicates = df.iloc[[10, 25, 50, 88, 120]].copy()
        df = pd.concat([df, duplicates], ignore_index=True)

    return df


def save_collected_data(
    df: pd.DataFrame,
    csv_path: Path = RAW_CSV_PATH,
    db_path: Path = DB_PATH,
    data_source: str = "synthetic_demo",
) -> tuple[Path, Path]:
    """Save collected student records to CSV and SQLite database."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    init_database(db_path)
    replace_student_records(df, data_source=data_source, db_path=db_path)
    register_dataset(
        name=csv_path.name,
        source_type=data_source,
        file_path=csv_path,
        row_count=len(df),
        db_path=db_path,
    )
    return csv_path, db_path


def load_collected_data(
    source: str = "csv",
    csv_path: Path = RAW_CSV_PATH,
    db_path: Path = DB_PATH,
    table_name: str = "student_records",
) -> pd.DataFrame:
    """Load student records from CSV or SQLite database."""
    if source == "sqlite":
        init_database(db_path)
        with sqlite3.connect(db_path) as conn:
            return pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
    return pd.read_csv(csv_path)


def collect_and_store_data(n_samples: int = 1000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Run Module 1 end-to-end: generate and persist raw demonstration dataset."""
    df = generate_student_dataset(n_samples=n_samples, seed=seed, include_noise_issues=True)
    save_collected_data(df, data_source="synthetic_demo")
    return df


def get_sample_csv_template() -> pd.DataFrame:
    """Return a clean sample CSV template showing expected columns and ranges."""
    return pd.DataFrame(
        [
            {
                "student_id": "192410001",
                "student_name": "Sample Student A",
                "cgpa": 8.4,
                "academic_marks": 82.0,
                "attendance": 88.0,
                "active_backlogs": 0,
                "aptitude_score": 78.0,
                "technical_skills": 8,
                "programming_skills": 8,
                "communication_skills": 7,
                "problem_solving": 8,
                "internships": 1,
                "certifications": 2,
                "projects": 3,
                "placement_status": "Placed",
            },
            {
                "student_id": "192410002",
                "student_name": "Sample Student B",
                "cgpa": 5.8,
                "academic_marks": 59.0,
                "attendance": 68.0,
                "active_backlogs": 2,
                "aptitude_score": 45.0,
                "technical_skills": 4,
                "programming_skills": 3,
                "communication_skills": 4,
                "problem_solving": 4,
                "internships": 0,
                "certifications": 0,
                "projects": 1,
                "placement_status": "Not Placed",
            },
        ]
    )[["student_id", "student_name", *ALL_FEATURES, TARGET_COLUMN]]
