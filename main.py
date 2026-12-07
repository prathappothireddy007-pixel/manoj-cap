"""End-to-end CLI pipeline for Student Placement Prediction using Naive Bayes.

Executes:
  - Module 1: Student Data Collection (CSV + SQLite)
  - Module 2: Data Preprocessing, Feature Selection & Naive Bayes Training
  - Module 3: Placement Prediction, Evaluation & Result Visualization
"""

from __future__ import annotations

import argparse

from src.config import MODEL_BUNDLE_PATH
from src.data_collection import collect_and_store_data, load_collected_data
from src.evaluation import evaluate_model
from src.model import load_model_bundle, train_naive_bayes_model
from src.predictor import predict_student_placement
from src.preprocessing import clean_dataset, inspect_dataset


def run_full_pipeline(n_samples: int = 1000) -> dict:
    """Run Modules 1, 2, and 3 end-to-end and print a structured report."""
    print("=" * 72)
    print("Predicting Student Placement Success Using a Naive Bayes Classifier")
    print("Course: UBA5312 - Probabilistic Methods and Linear Algebra")
    print("=" * 72)

    # Module 1: Data Collection
    print("\n[Module 1] Collecting and storing demonstration dataset (CSV + SQLite)...")
    collect_and_store_data(n_samples=n_samples)
    raw_df = load_collected_data(source="csv")
    raw_summary = inspect_dataset(raw_df)
    print(
        f"Collected {raw_summary['total_rows']} raw records | "
        f"Missing values: {raw_summary['total_missing']} | "
        f"Out-of-range: {raw_summary['total_out_of_range']} | "
        f"Duplicates: {raw_summary['duplicate_rows']}"
    )

    # Module 2: Preprocessing & Model Training
    print("\n[Module 2] Cleaning dataset, selecting features, and training Naive Bayes...")
    cleaned_df, clean_report = clean_dataset(raw_df)
    print(
        f"Cleaned dataset: {clean_report.final_rows} rows "
        f"(Removed {clean_report.duplicates_removed} duplicates, "
        f"detected {clean_report.out_of_range_values_detected} invalid values, "
        f"detected {clean_report.missing_values_detected} missing values). "
        f"Status: {clean_report.readiness_status}"
    )
    print(f"Class distribution: {clean_report.class_distribution}")

    bundle = train_naive_bayes_model(
        cleaned_df,
        dataset_name="student_placement_raw.csv",
        dataset_source="synthetic_demo",
        clean_report=clean_report,
    )
    print("\nTop Factors Associated with Placement (Training Split Statistical Ranking):")
    print(
        bundle["feature_ranking"][
            ["label", "anova_f_score", "mutual_info", "pearson_corr", "p_value"]
        ].to_string(index=False)
    )
    print(f"\nClass Priors: {bundle['priors']}")
    print(
        f"5-Fold CV Accuracy: {bundle['cv_accuracy_mean']:.4f} "
        f"(+/- {bundle['cv_accuracy_std']:.4f})"
    )

    # Module 3: Evaluation & Visualization
    print("\n[Module 3] Evaluating model on unseen test set and generating plots...")
    metrics = evaluate_model(bundle, cleaned_df=cleaned_df)
    print(f"Test Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision     : {metrics['precision']:.4f}")
    print(f"Recall        : {metrics['recall']:.4f}")
    print(f"F1-Score      : {metrics['f1_score']:.4f}")
    print(f"ROC-AUC       : {metrics['roc_auc']:.4f}")
    print(f"Confusion Matrix ([[TN, FP], [FN, TP]]): {metrics['confusion_matrix']}")
    print(
        "Saved outputs: evaluation_metrics.json, confusion_matrix.png, "
        "roc_curve.png, feature_importance.png, feature_distributions.png"
    )

    return {"bundle": bundle, "metrics": metrics, "clean_report": clean_report}


def run_sample_prediction() -> None:
    """Run a sample student prediction using the saved Naive Bayes bundle."""
    bundle = load_model_bundle(MODEL_BUNDLE_PATH)
    sample_student = {
        "cgpa": 8.1,
        "academic_marks": 78.5,
        "attendance": 86.0,
        "active_backlogs": 0,
        "aptitude_score": 76.0,
        "technical_skills": 8,
        "programming_skills": 8,
        "communication_skills": 7,
        "problem_solving": 8,
        "internships": 1,
        "certifications": 2,
        "projects": 3,
    }
    result = predict_student_placement(bundle, sample_student)
    print("\n--- Sample Student Prediction ---")
    print(f"Predicted Status : {result['display_prediction']}")
    print(
        f"Probabilities    : Placed = {result['placed_probability']*100:.2f}% | "
        f"Not Placed = {result['not_placed_probability']*100:.2f}%"
    )
    print("Strengths:")
    for item in result["strengths"]:
        print(f"  + {item}")
    if result["recommendations"]:
        print("Top Recommendations:")
        for rec in result["recommendations"][:3]:
            print(f"  - [{rec['priority']}] {rec['area']}: {rec['action']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Student Placement Prediction Using Naive Bayes Classifier"
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1000,
        help="Number of base student records to generate (default: 1000)",
    )
    parser.add_argument(
        "--demo-predict",
        action="store_true",
        help="Run a sample student placement prediction after training",
    )
    args = parser.parse_args()

    run_full_pipeline(n_samples=args.samples)
    if args.demo_predict:
        run_sample_prediction()


if __name__ == "__main__":
    main()
