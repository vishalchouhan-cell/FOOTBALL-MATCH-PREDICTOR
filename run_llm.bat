@echo off
REM ---------------------------------------------------------------------------
REM  LLM extraction of absences with a local Ollama model (see config.yaml -> llm).
REM  One-time setup: install Ollama from https://ollama.com and run:  ollama pull qwen2.5:3b
REM  0. refresh the team-news blocks (rule parser)
REM  1. PILOT: 40 blocks that are NOT in the label sheet, + agreement with the rule parser
REM  2. all usable blocks - RESUMABLE: close the window any time, run again later
REM  3. Absence Impact Score with llm_ columns, extraction accuracy (if labels exist)
REM  Everything the LLM step prints is also written to logs\llm_log.txt
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not exist ".venv\Scripts\activate.bat" (
    echo Could not find .venv\Scripts\activate.bat in %cd%
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"

echo === Step 0: refresh team-news blocks ===
python src\match_news.py
echo.
echo === Step 1: pilot on 40 blocks outside the label sheet ===
python src\llm_extract.py --pilot 40
if errorlevel 1 (
    echo.
    echo Stopped: see the message above. Then run this file again.
    pause
    exit /b 1
)
echo.
echo Pilot finished: check its agreement with the rule parser above.
echo Press any key to start the full run, or close this window to stop here.
pause >nul
echo.
echo === Step 2: all usable blocks (you can close this window and resume later) ===
python src\llm_extract.py
echo.
echo === Step 3: scores and extraction accuracy ===
python src\absence_impact.py
python src\extraction_eval.py
echo.
echo Done.
pause
