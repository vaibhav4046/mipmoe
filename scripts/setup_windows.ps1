$ErrorActionPreference = "Stop"
Write-Host "=== MipMoE Windows 11 Setup ===" -ForegroundColor Cyan

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
  Write-Error "Python 3.10+ required. Install from python.org or: winget install Python.Python.3.11"
}

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
playwright install chromium

Write-Host ""
Write-Host "[NEXT] Install llama.cpp with CUDA (build b12969+ / v0.6.0+):" -ForegroundColor Yellow
Write-Host "  Download the latest CUDA release from https://github.com/ggml-org/llama.cpp/releases"
Write-Host "  and put llama-server.exe on PATH. No model weights are downloaded by this setup."
Write-Host "[TIP]  NVIDIA Control Panel -> CUDA Sysmem Fallback Policy -> Prefer No Sysmem Fallback" -ForegroundColor Yellow
Write-Host ""
Write-Host "Verify: python scripts/launch.py --dry-run" -ForegroundColor Green
