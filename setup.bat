@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher not found. Install Python 3.11 from https://www.python.org/downloads/windows/ and enable Add Python to PATH.
  exit /b 1
)
py -3.11 -m venv .venv
if errorlevel 1 exit /b 1
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 exit /b 1
pip install -r requirements.txt
if errorlevel 1 exit /b 1
if not exist .env copy .env.example .env >nul
if not exist data mkdir data
if not exist outputs mkdir outputs
echo.
echo Setup complete. Edit .env and add your GEMINI_API_KEY.
echo Then start the app with: run.bat
echo The first vector-index build downloads the configured SentenceTransformers model; embeddings are cached locally.
if "%~1"=="" pause
