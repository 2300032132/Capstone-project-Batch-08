@echo off
cd /d "%~dp0"
if not exist "venv\Scripts\activate.bat" (
    echo Virtual environment not found. Running setup_and_run.bat instead...
    call setup_and_run.bat
    exit /b
)
call "venv\Scripts\activate.bat"
streamlit run app.py
if errorlevel 1 pause
