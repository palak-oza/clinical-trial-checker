@echo off
rem Start the Streamlit app. Runs first-time setup automatically if the virtual environment is missing.
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo No .venv found - running first-time setup...
  call setup.bat nopause
  if errorlevel 1 exit /b 1
)
if not exist .env copy .env.example .env >nul
.venv\Scripts\python.exe -m streamlit run app.py %*
