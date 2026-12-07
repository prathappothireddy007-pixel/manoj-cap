@echo off
setlocal
cd /d "%~dp0"

echo ============================================================================
echo   Student Placement Prediction Using a Naive Bayes Classifier
echo ============================================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found in PATH. Please install Python or open from Anaconda Prompt.
    pause
    exit /b 1
)

if not exist "models\naive_bayes_bundle.joblib" (
    echo [1/2] Training Naive Bayes model and generating evaluation reports...
    python main.py --demo-predict
    if errorlevel 1 (
        echo [ERROR] Pipeline execution failed.
        pause
        exit /b 1
    )
    echo.
)

echo [2/2] Starting Streamlit web application...
python -m streamlit run app.py
if errorlevel 1 (
    echo [ERROR] Failed to start Streamlit. Try running: pip install -r requirements.txt
    pause
    exit /b 1
)

endlocal
