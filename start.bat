@echo off
cd /d "%~dp0"
echo Starting Audio Deepfake Detection System...
echo Launching FastAPI backend on http://localhost:8000
start "AudioDeepfake-Backend" cmd /k "call .venv\Scripts\activate.bat && python -m uvicorn server.main:app --reload --port 8000"
echo Launching Streamlit dashboard on http://localhost:8501
start "AudioDeepfake-Frontend" cmd /k "call .venv\Scripts\activate.bat && streamlit run streamlit_app.py --server.port 8501"
echo.
echo Backend API docs: http://localhost:8000/docs
echo Frontend dashboard: http://localhost:8501
pause