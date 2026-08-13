#!/bin/bash
# Shell script to start FastAPI backend and Streamlit frontend concurrently

echo "==================================================="
echo " Starting Voice & Text AI Assistant System"
echo "==================================================="

echo "[1/2] Starting FastAPI Backend on http://127.0.0.1:8000..."
python main.py &
BACKEND_PID=$!

echo "Waiting 4 seconds for backend to initialize..."
sleep 4

echo "[2/2] Starting Streamlit Frontend on http://localhost:8501..."
streamlit run app.py

# Cleanup backend process when Streamlit exits
trap "kill $BACKEND_PID" EXIT
