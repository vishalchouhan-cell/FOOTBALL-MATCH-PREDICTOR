@echo off
REM ---------------------------------------------------------------------------
REM  Statistics pipeline, run inside .venv: tactical features, the course benchmark
REM  models, leakage check, playing-style vectors and the walk-forward evaluation.
REM  Double-click this file. Everything is written to logs\run_log.txt.
REM  Note: models\, results\ and assets\ are overwritten.
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set MPLBACKEND=Agg

if not exist ".venv\Scripts\activate.bat" (
    echo Could not find .venv\Scripts\activate.bat in %cd%
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"
if not exist logs mkdir logs

echo Pipeline run started %date% %time% > logs\run_log.txt
python --version >> logs\run_log.txt 2>&1
echo Running... this takes about 5-10 minutes. Progress:

echo.>> logs\run_log.txt
echo ===== STEP: Install requirements ===== >> logs\run_log.txt
python -m pip install -r requirements.txt >> logs\run_log.txt 2>&1
echo ===== EXIT CODE %errorlevel% : Install requirements ===== >> logs\run_log.txt
echo   Install requirements ... exit code %errorlevel%

call :run "Tactical profiles"            src\tactical_profiler.py
call :run "Tactical features"            src\feature_engineering_tactical.py
call :run "Classical models"             src\train_classical_models.py
call :run "Boosting models"              src\train_boosting_models.py
call :run "1D-CNN and autoencoder"       src\train_cnn_autoencoder.py
call :run "Bi-LSTM and stacking"         src\train_lstm_stacking.py
call :run "Leakage check"                src\check_leakage.py
call :run "Style map and drift chart"    src\style_vectors.py
call :run "Walk-forward evaluation"      src\evaluate_walk_forward.py

echo Pipeline run finished %date% %time% >> logs\run_log.txt
echo.
echo Done. Output is in logs\run_log.txt
pause
exit /b 0

:run
echo.>> logs\run_log.txt
echo ===== STEP: %~1 (%~2) ===== >> logs\run_log.txt
python %~2 >> logs\run_log.txt 2>&1
echo ===== EXIT CODE %errorlevel% : %~1 ===== >> logs\run_log.txt
echo   %~1 ... exit code %errorlevel%
exit /b 0
