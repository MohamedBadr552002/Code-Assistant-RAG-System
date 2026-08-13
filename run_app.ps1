# PowerShell script to launch FastAPI Backend and Streamlit Frontend concurrently
Write-Host "===================================================" -ForegroundColor Cyan
Write-Host " Starting Voice & Text AI Assistant System" -ForegroundColor Cyan
Write-Host "===================================================" -ForegroundColor Cyan

Write-Host "[1/2] Starting FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
$backend = Start-Process -FilePath "python" -ArgumentList "main.py" -PassThru

Write-Host "Waiting 4 seconds for backend to initialize..." -ForegroundColor Yellow
Start-Sleep -Seconds 4

try {
    Write-Host "[2/2] Starting Streamlit Frontend on http://localhost:8501 ..." -ForegroundColor Green
    streamlit run app.py
} finally {
    if ($backend -and -not $backend.HasExited) {
        Write-Host "Stopping FastAPI Backend process (PID: $($backend.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $backend.Id -Force
    }
}
