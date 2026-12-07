# Predicting Student Placement Success Using a Naive Bayes Classifier

Academic project implementation for **UBA5312 – Probabilistic Methods and Linear Algebra**  
**Institution:** SIMATS Engineering (Saveetha Institute of Medical And Technical Sciences)  
**Guided by:** Dr. N. Balamurugan | **Presented by:** B. Sai Manoj Kumar (192411251)

---

## Project Overview

This application predicts whether a student is **Likely Placed** or **Likely Not Placed** using a **Gaussian Naive Bayes Classifier**, explains the prediction via exact Bayes' theorem log-likelihood contributions, simulates profile improvements, evaluates model performance on unseen test data, and provides prioritized skill preparation recommendations.

### Key Capabilities

- **9-Page Responsive Dashboard** (Light & Dark Mode):
  - **Overview** — Dynamic KPIs, interactive Plotly visualizations, and recent prediction log
  - **Student Data** — Full CRUD student records database (SQLite), validation, duplicate check, CSV import/export
  - **Placement Prediction** — Academic/Skill/Experience form, preset profiles, posterior probabilities, *"Why This Result?"* log-likelihood chart, expandable *"How This Prediction Was Calculated"* (Bayes' Theorem & log-sum-exp), and **Placement Improvement Simulator**
  - **Dataset Management** — Active dataset inspection, quality audit, CSV upload with interactive column mapping, sample template download, cleaned export, and clearly labelled synthetic demonstration dataset generator
  - **Model Training** — Leakage-free preprocessing summary, configurable stratified split & feature selection, Train/Retrain controls, model persistence, and Probabilistic Methods & Linear Algebra math explorer
  - **Performance Analysis** — Unseen test-set Accuracy, Precision, Recall, F1-Score, ROC-AUC, 5-fold CV, interactive Confusion Matrix (TP/TN/FP/FN), ROC Curve, and Classification Report
  - **Skill Recommendations** — Decoupled educational advisory engine with High/Medium/Low priority recommendations and preparation checklist
  - **Prediction History** — Persistent SQLite history with search, status filter, detailed inspection, CSV export, and individual Markdown report download
  - **About Project** — Architecture diagram, module summaries, literature review from the project report, and ethical decision-support guidelines

---

## Architecture & Academic Modules

```text
Student Data Input -> Data Validation -> Data Preprocessing -> Feature Selection
-> Naive Bayes Model -> Probability Calculation -> Placement Prediction -> Result Analysis & Recommendations
```

1. **Module 1 — Student Data Collection (`src/data_collection.py`, `src/database.py`)**:
   Collects academic (`cgpa`, `academic_marks`, `attendance`, `active_backlogs`), skill (`aptitude_score`, `technical_skills`, `programming_skills`, `communication_skills`, `problem_solving`), and experience (`internships`, `certifications`, `projects`) records into CSV and SQLite. Identifiers (`student_id`, `student_name`) are strictly excluded from ML features.
2. **Module 2 — Data Preprocessing & Model Training (`src/preprocessing.py`, `src/model.py`)**:
   Performs duplicate removal, target label normalization, out-of-range detection, stratified train/test splitting, training-only median imputation and ANOVA/Mutual Information feature selection (zero data leakage), and fits `GaussianNB`.
3. **Module 3 — Placement Prediction & Result Analysis (`src/predictor.py`, `src/evaluation.py`, `src/recommendations.py`)**:
   Computes posterior probabilities with numerically stable `logsumexp`, evaluates unseen test metrics, generates visualizations, persists prediction history, and produces preparation recommendations.

---

## Setup & Execution Instructions

### 1. Install Dependencies
- **For Local Full Setup (Streamlit + Plotting + Tests + FastAPI):**
  ```bash
  pip install -r requirements-local.txt
  ```
- **For Vercel Serverless Deployment:** `requirements.txt` contains the slim FastAPI + Naive Bayes ML runtime dependencies automatically installed by Vercel.

### 2. Deploy to Vercel
- **Via Vercel Dashboard (Recommended):** Import `https://github.com/prathappothireddy007-pixel/manoj-cap` on [vercel.com/new](https://vercel.com/new) and click **Deploy** (Vercel automatically detects `vercel.json`, `api/index.py`, and `public/index.html`).
- **Via Vercel CLI:**
  ```bash
  npx vercel login
  npx vercel --prod
  ```

### 3. Run the CLI Pipeline (Optional — generates data, trains model, saves charts)
```bash
python main.py --demo-predict
```

### 3. Launch the Interactive Web Application
On Windows, double-click **`start.bat`** or run:
```bash
python -m streamlit run app.py
```

### 4. Run Automated Tests
```bash
python -m pytest -v
```

---

## Live Demonstration Guide

1. Open **Overview** to show dynamic cohort KPIs, CGPA distributions, and factor rankings.
2. Open **Student Data** to create/search/edit a student record in SQLite.
3. Open **Dataset Management** to inspect data quality checks or download the sample CSV template.
4. Open **Model Training** to inspect preprocessing counts, retrain the Gaussian Naive Bayes classifier, and walk through Bayes' theorem and learned class means/variances.
5. Open **Performance Analysis** to show unseen test Accuracy, Precision, Recall, F1-Score, ROC-AUC, and the interactive Confusion Matrix.
6. Open **Placement Prediction**, click **Fill Sample Data**, click **Predict Placement**, inspect **"Why This Result?"** and **"How This Prediction Was Calculated"**, and adjust sliders in the **Placement Improvement Simulator**.
7. Open **Skill Recommendations** and **Prediction History** to review prioritized preparation guidance and download an individual prediction report.

---

## Limitations & Ethical Notice

- The default bundled dataset (`student_placement_raw.csv`) is a **reproducible synthetic demonstration dataset** (`seed=42`) created for academic demonstration; its metrics reflect synthetic patterns rather than real institutional placement records.
- Predictions are **statistical probability estimates**, not guarantees of employment.
- This is an educational decision-support system and must never be used to automatically exclude or reject students from placement opportunities.
