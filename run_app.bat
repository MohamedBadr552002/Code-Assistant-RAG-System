@echo off
echo ===================================================
echo  Starting Voice & Text AI Assistant System
echo ===================================================

echo [1/2] Launching FastAPI Backend Server (Port 8000)...
start "FastAPI Backend" cmd /k "python main.py"

echo Waiting 4 seconds for FastAPI backend to initialize...
timeout /t 4 /nobreak >nul

echo [2/2] Launching Streamlit Frontend UI (Port 8501)...
streamlit run app.py

pause
