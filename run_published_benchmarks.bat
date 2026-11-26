@echo off
REM The best-known published approach (pi-ratings with gradient-boosted trees) on the project's own
REM test matches, and the team news in betting terms (closing-line value, flat-stake backtests).
REM Needs the outputs of run_pipeline.bat and run_news_eval.bat. About a minute; no downloads, no Ollama.
REM Output is written to logs\published_benchmarks_log.txt and results\.
cd /d "%~dp0"
set PYTHONUTF8=1
set MPLBACKEND=Agg
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
if not exist logs mkdir logs
echo Running... this takes about a minute.
python src\published_benchmarks.py > logs\published_benchmarks_log.txt 2>&1
type logs\published_benchmarks_log.txt
pause
