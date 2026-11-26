@echo off
REM Team-news evaluation: score team news (rules + LLM), check extraction accuracy, test what the
REM news adds, then explain the final model (SHAP), check its calibration and export it for the app.
REM Log: logs\news_eval_log.txt; results in results\ and assets\, model in models\final_model.json
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set MPLBACKEND=Agg
if not exist logs mkdir logs
echo ===== Team-news evaluation %date% %time% ===== > logs\news_eval_log.txt
echo [1/4] Absence Impact Scores (rules, LLM v2, LLM v1)...
python src\absence_impact.py >> logs\news_eval_log.txt 2>&1 || goto :fail
echo [2/4] Extraction accuracy against the labels...
python src\extraction_eval.py >> logs\news_eval_log.txt 2>&1 || goto :fail
echo [3/4] Does team news improve forecasts? (takes a few minutes)
python src\evaluate_news.py >> logs\news_eval_log.txt 2>&1 || goto :fail
echo [4/4] SHAP explanations, calibration and final model export...
python src\explain_model.py >> logs\news_eval_log.txt 2>&1 || goto :fail
echo Done. See logs\news_eval_log.txt
pause
exit /b 0
:fail
echo A step failed - see the end of logs\news_eval_log.txt
pause
exit /b 1
