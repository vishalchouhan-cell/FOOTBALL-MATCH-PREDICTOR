@echo off
REM ---------------------------------------------------------------------------
REM  Collects the team-news data and links it to fixtures:
REM    1. Guardian articles  (needs .env with GUARDIAN_API_KEY; months on disk are skipped)
REM    2. Fantasy Premier League player data (seasons on disk are skipped)
REM    3. Team-news blocks matched to fixtures -> data\processed\team_news_blocks.csv
REM    4. Absence Impact Score -> data\processed\team_news_features.csv, then the leakage check
REM    5. Label sheet data\labels\team_news_label_sheet.csv (created once, never overwritten)
REM  Log: logs\data_log.txt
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
if not exist logs mkdir logs
echo Data collection started %date% %time% > logs\data_log.txt
echo Collecting data... this takes a few minutes. Progress:
call :run "Guardian articles"           src\collect_news.py
call :run "Player data (FPL)"           src\collect_players.py
call :run "Match team news to fixtures" src\match_news.py
call :run "Absence Impact Score"        src\absence_impact.py
call :run "Leakage check"               src\check_leakage.py
call :run "Label sheet (first run only)" "src\extraction_eval.py --make-sheet"
echo Data collection finished %date% %time% >> logs\data_log.txt
echo.
echo Done. Output is in logs\data_log.txt
pause
exit /b 0

:run
echo.>> logs\data_log.txt
echo ===== STEP: %~1 (%~2) ===== >> logs\data_log.txt
python %~2 >> logs\data_log.txt 2>&1
echo ===== EXIT CODE %errorlevel% : %~1 ===== >> logs\data_log.txt
echo   %~1 ... exit code %errorlevel%
exit /b 0
