@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    echo Run "Setup Python dependencies.cmd" first. See README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m streamclip serve --series --browser
if errorlevel 1 pause
