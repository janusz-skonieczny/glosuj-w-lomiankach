@echo off
rem Starts Chess Analyzer with a console window, for troubleshooting.
cd /d "%~dp0"
python -X faulthandler main.py
echo.
echo Chess Analyzer closed. Copy any error above.
pause
