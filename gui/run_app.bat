@echo off
rem Starts the deposit advisor in your browser. The first run on a new computer sets up Python packages (needs internet, a few minutes).
cd /d "%~dp0"
if not exist models\deposit_model.joblib (
    echo Model not found. Run hotel_deposit.ipynb from top to bottom first.
    pause
    exit /b 1
)
if exist ..\.venv\Scripts\streamlit.exe goto start
echo First run: setting up, please wait...
py -3 -m venv ..\.venv 2>nul || python -m venv ..\.venv
if not exist ..\.venv\Scripts\python.exe (
    echo Python was not found. Install Python 3.13 from https://www.python.org/downloads/ and run this file again.
    pause
    exit /b 1
)
..\.venv\Scripts\python.exe -m pip install -r ..\requirements.txt
if errorlevel 1 (
    echo Setup failed. Check your internet connection and run this file again.
    pause
    exit /b 1
)
:start
..\.venv\Scripts\python.exe -m streamlit run app.py
if errorlevel 1 pause
