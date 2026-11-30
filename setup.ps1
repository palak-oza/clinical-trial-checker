$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = Get-Command py -ErrorAction SilentlyContinue
if (-not $py) { throw "Python launcher not found. Install Python 3.11 from https://www.python.org/downloads/windows/ and enable Add Python to PATH." }
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
New-Item -ItemType Directory -Force data, outputs | Out-Null
Write-Host "Setup complete. Edit .env and add GEMINI_API_KEY."
Write-Host "Then start the app with: .\run.ps1"
Write-Host "The first vector-index build downloads the configured SentenceTransformers model; embeddings are cached locally."
