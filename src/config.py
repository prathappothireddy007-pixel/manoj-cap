"""Project configuration, paths, feature definitions, and validation schemas."""

import os
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
BUNDLED_DATA_DIR = BASE_DIR / "data"
BUNDLED_MODELS_DIR = BASE_DIR / "models"
BUNDLED_OUTPUTS_DIR = BASE_DIR / "outputs"

IS_VERCEL = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))

if IS_VERCEL:
    _ROOT = Path("/tmp/manoj_cap")
    DATA_DIR = _ROOT / "data"
    MODELS_DIR = _ROOT / "models"
    OUTPUTS_DIR = _ROOT / "outputs"
    for _src_dir, _dst_dir in (
        (BUNDLED_DATA_DIR, DATA_DIR),
        (BUNDLED_MODELS_DIR, MODELS_DIR),
        (BUNDLED_OUTPUTS_DIR, OUTPUTS_DIR),
    ):
        _dst_dir.mkdir(parents=True, exist_ok=True)
        if _src_dir.exists():
            for _item in _src_dir.iterdir():
                if _item.is_file():
                    _target = _dst_dir / _item.name
                    if not _target.exists():
                        shutil.copy2(_item, _target)
else:
    DATA_DIR = BUNDLED_DATA_DIR
    MODELS_DIR = BUNDLED_MODELS_DIR
    OUTPUTS_DIR = BUNDLED_OUTPUTS_DIR

IMPORTS_DIR = DATA_DIR / "imports"

RAW_CSV_PATH = DATA_DIR / "student_placement_raw.csv"
CLEAN_CSV_PATH = DATA_DIR / "student_placement_cleaned.csv"
DB_PATH = DATA_DIR / "student_placement.db"
MODEL_BUNDLE_PATH = MODELS_DIR / "naive_bayes_bundle.joblib"
METRICS_JSON_PATH = OUTPUTS_DIR / "evaluation_metrics.json"

IDENTIFIER_COLUMNS = ["student_id", "student_name"]

# Continuous and discrete numeric features supported across Academic, Skill, and Experience groups
ALL_FEATURES = [
    "cgpa",
    "academic_marks",
    "attendance",
    "active_backlogs",
    "aptitude_score",
    "technical_skills",
    "programming_skills",
    "communication_skills",
    "problem_solving",
    "internships",
    "certifications",
    "projects",
]

FEATURE_GROUPS = {
    "Academic Information": [
        "cgpa",
        "academic_marks",
        "attendance",
        "active_backlogs",
    ],
    "Skill Information": [
        "aptitude_score",
        "technical_skills",
        "programming_skills",
        "communication_skills",
        "problem_solving",
    ],
    "Experience & Achievements": [
        "internships",
        "certifications",
        "projects",
    ],
}

FEATURE_METADATA = {
    "cgpa": {
        "label": "CGPA",
        "min": 0.0,
        "max": 10.0,
        "default": 7.8,
        "step": 0.05,
        "unit": "/ 10",
        "kind": "continuous",
        "description": "Cumulative Grade Point Average on a 10-point scale.",
    },
    "academic_marks": {
        "label": "Academic Marks (%)",
        "min": 0.0,
        "max": 100.0,
        "default": 76.0,
        "step": 0.5,
        "unit": "%",
        "kind": "continuous",
        "description": "Aggregate academic percentage across semesters.",
    },
    "attendance": {
        "label": "Attendance (%)",
        "min": 0.0,
        "max": 100.0,
        "default": 84.0,
        "step": 0.5,
        "unit": "%",
        "kind": "continuous",
        "description": "Overall class and laboratory attendance percentage.",
    },
    "active_backlogs": {
        "label": "Active Backlogs",
        "min": 0,
        "max": 15,
        "default": 0,
        "step": 1,
        "unit": "subjects",
        "kind": "discrete",
        "description": "Number of current uncleared backlog subjects.",
    },
    "aptitude_score": {
        "label": "Aptitude Score",
        "min": 0.0,
        "max": 100.0,
        "default": 72.0,
        "step": 0.5,
        "unit": "/ 100",
        "kind": "continuous",
        "description": "Quantitative and logical reasoning test score out of 100.",
    },
    "technical_skills": {
        "label": "Technical Skills",
        "min": 1.0,
        "max": 10.0,
        "default": 7.0,
        "step": 1.0,
        "unit": "/ 10",
        "kind": "discrete",
        "description": "Core domain & computer science technical proficiency (1-10).",
    },
    "programming_skills": {
        "label": "Programming Skills",
        "min": 1.0,
        "max": 10.0,
        "default": 7.0,
        "step": 1.0,
        "unit": "/ 10",
        "kind": "discrete",
        "description": "Coding, data structures, and algorithm implementation ability (1-10).",
    },
    "communication_skills": {
        "label": "Communication Skills",
        "min": 1.0,
        "max": 10.0,
        "default": 7.0,
        "step": 1.0,
        "unit": "/ 10",
        "kind": "discrete",
        "description": "Verbal, written, and interview communication fluency (1-10).",
    },
    "problem_solving": {
        "label": "Problem Solving Ability",
        "min": 1.0,
        "max": 10.0,
        "default": 7.0,
        "step": 1.0,
        "unit": "/ 10",
        "kind": "discrete",
        "description": "Analytical debugging and structured problem-solving rating (1-10).",
    },
    "internships": {
        "label": "Internships",
        "min": 0,
        "max": 6,
        "default": 1,
        "step": 1,
        "unit": "completed",
        "kind": "discrete",
        "description": "Number of industry or research internships completed.",
    },
    "certifications": {
        "label": "Certifications",
        "min": 0,
        "max": 12,
        "default": 2,
        "step": 1,
        "unit": "earned",
        "kind": "discrete",
        "description": "Number of verified technical or professional certifications.",
    },
    "projects": {
        "label": "Projects",
        "min": 0,
        "max": 15,
        "default": 2,
        "step": 1,
        "unit": "completed",
        "kind": "discrete",
        "description": "Number of academic or personal hands-on projects built.",
    },
}

TARGET_COLUMN = "placement_status"
CLASS_NAMES = ["Not Placed", "Placed"]
DISPLAY_CLASS_NAMES = {"Not Placed": "Likely Not Placed", "Placed": "Likely Placed"}
RANDOM_STATE = 42
MODEL_VERSION = "GNB-v2.0"

DATASET_SOURCE_LABELS = {
    "synthetic_demo": "Synthetic Demonstration Dataset",
    "user_provided": "User-Provided CSV Dataset",
    "student_db": "Student Records Database",
}
