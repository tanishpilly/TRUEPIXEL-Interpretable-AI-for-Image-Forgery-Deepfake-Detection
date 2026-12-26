# TRUEPIXEL One-Click Launcher
$root = $PSScriptRoot
Write-Host "Starting TRUEPIXEL FastAPI Backend (http://127.0.0.1:8000)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root'; python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload"

Write-Host "Waiting for backend model initialization..." -ForegroundColor DarkGray
Start-Sleep -Seconds 6
Write-Host "Starting TRUEPIXEL React Frontend (http://127.0.0.1:5173)..." -ForegroundColor Magenta
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\frontend'; npm.cmd run dev"

Write-Host "TRUEPIXEL launched! Open http://127.0.0.1:5173" -ForegroundColor Green
