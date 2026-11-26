@echo off
REM Prepares the upcoming round for the app: downloads this season's results and FPL data,
REM fetches the latest Guardian predicted line-ups (key in .env), reads the absences with the
REM LLM (Ollama) or the rule-based parser, and forecasts every fixture -> data\live\upcoming.json
REM Replay a past weekend instead (no downloads):  python src\live.py --as-of 2026-02-21
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
python src\live.py
pause
