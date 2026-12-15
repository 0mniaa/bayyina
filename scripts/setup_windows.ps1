# Bayyina on Windows. Run from the repository root in PowerShell:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
#
# requirements.lock is Linux-shaped (it carries an editable path from the build machine and
# uvloop), so this installs requirements.windows.txt instead. Nothing here needs editing by hand.

$ErrorActionPreference = "Stop"

Write-Host "== Python 3.12" -ForegroundColor Cyan
$py = (Get-Command py -ErrorAction SilentlyContinue)
if (-not $py) {
    Write-Host "py launcher not found. Install Python 3.12: winget install Python.Python.3.12" -ForegroundColor Yellow
    exit 1
}
py -3.12 --version

Write-Host "== virtual environment" -ForegroundColor Cyan
if (-not (Test-Path ".\.venv")) { py -3.12 -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip

Write-Host "== dependencies" -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -m pip install -r requirements.windows.txt
& .\.venv\Scripts\python.exe -m pip install -e . --no-deps

Write-Host "== done" -ForegroundColor Green
Write-Host "Start the API with:  .\.venv\Scripts\python.exe -m uvicorn bayyina.main:app --port 8000"
Write-Host "Qdrant (Docker Desktop):  docker run -d -p 6333:6333 -v bayyina_qdrant:/qdrant/storage qdrant/qdrant:v1.20.3"
Write-Host "OCR on Windows needs tesseract + ghostscript + qpdf installed separately; text PDFs work without them."
Write-Host "To use a model you already have as safetensors, set: BAYYINA_EMBEDDINGS__BACKEND=hf and BAYYINA_EMBEDDINGS__MODEL_ID=<local dir or repo id>"
