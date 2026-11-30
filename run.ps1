# Start the Streamlit app. Runs first-time setup automatically if the virtual environment is missing.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .\.venv\Scripts\python.exe)) {
    Write-Host "No .venv found - running first-time setup..."
    & .\setup.ps1
}
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
& .\.venv\Scripts\python.exe -m streamlit run app.py @args
