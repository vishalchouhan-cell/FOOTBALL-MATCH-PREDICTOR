@echo off
REM Starts the web app: http://127.0.0.1:8000  (API documentation at http://127.0.0.1:8000/docs)
REM Keep this window open while you use the app; close it to stop the app.
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
echo Starting the app at http://127.0.0.1:8000 ...
echo (For LLM match briefs, Ollama must be running with the model in config.yaml.)
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8000"
python -m uvicorn api.app:app --port 8000
pause
