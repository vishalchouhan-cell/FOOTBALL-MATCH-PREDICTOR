@echo off
REM Writes match briefs with the local LLM for 30 matches (the 10 the team news moved most, 20 at
REM random) and the latest round, checks each against the facts, and reports how many passed.
REM Needs Ollama running; uses qwen2.5:7b if installed (ollama pull qwen2.5:7b), else qwen2.5:3b.
REM Takes about 10-20 minutes. Results: results\brief_checks.csv. The app then shows these briefs at once.
cd /d "%~dp0"
set PYTHONUTF8=1
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
python src\match_brief.py --sample 30
pause
