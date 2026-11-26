@echo off
REM Extraction experiments for the report:
REM   1. free-text robustness: the 60 labelled blocks rewritten without field labels,
REM      rule parser vs the LLM with the template prompt and with a general prompt
REM   2. model size: qwen2.5:3b vs qwen2.5:7b (if installed: ollama pull qwen2.5:7b)
REM   3. label agreement: your own labels vs the first labels, once you have filled in
REM      data\labels\team_news_label_sheet_author.csv (created by this script if missing)
REM Needs Ollama running. Takes about 30-60 minutes; if stopped, run it again to continue.
REM Results: results\extraction_robustness.csv, results\label_agreement.csv, results\extraction_eval*.csv
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
python src\extraction_eval.py --make-author-sheet
echo.
echo [1/2] Free-text robustness and model sizes...
python src\robustness_eval.py || goto :fail
echo.
echo [2/2] Extraction accuracy and label agreement...
python src\extraction_eval.py || goto :fail
echo.
echo Done.
pause
exit /b 0
:fail
echo A step failed - see the messages above.
pause
exit /b 1
