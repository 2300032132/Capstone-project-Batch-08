@echo off
cd /d "%~dp0"
echo ============================================
echo   LinguaLens - First-Time Setup and Launch
echo ============================================

set "PY_EXE=C:\Users\hi\AppData\Local\Programs\Python\Python314\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

if not exist "venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment...
    "%PY_EXE%" -m venv venv
    if errorlevel 1 (
        echo Failed to create virtual environment.
        pause
        exit /b 1
    )
)

call "venv\Scripts\activate.bat"

python -c "import streamlit" 2>nul
if errorlevel 1 (
    echo [2/3] Installing dependencies from requirements.txt...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo Dependency installation failed. Check internet connection.
        pause
        exit /b 1
    )
)

echo [3/3] Starting LinguaLens Studio at http://localhost:8501 ...
streamlit run app.py
if errorlevel 1 (
    echo Streamlit exited with an error.
    pause
)
