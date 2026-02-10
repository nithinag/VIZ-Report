@echo off
cd /d "%~dp0"
echo Starting Texas Counties Population Analysis...
echo.
call venv\Scripts\python.exe Project_Final_Source_Code.py
pause
