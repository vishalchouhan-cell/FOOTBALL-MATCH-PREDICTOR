@echo off
REM Runs the automated tests (tests\test_*.py) on small synthetic data: no downloads, no Ollama,
REM nothing in data\, results\ or models\ is changed. Takes under a minute.
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
set PYTHONUTF8=1
set MPLBACKEND=Agg
python -m unittest discover -s tests -v
set result=%errorlevel%
if %result%==0 (echo All tests passed.) else (echo Some tests FAILED - see above.)
pause
exit /b %result%
