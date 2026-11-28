@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    echo Run "Setup Python dependencies.cmd" first.
    pause
    exit /b 1
)
echo Installing the CPU runtime and the NudeNet model from PyPI.
".venv\Scripts\python.exe" -m pip --isolated --disable-pip-version-check install --index-url https://pypi.org/simple --only-binary=:all: --no-deps --require-hashes -r requirements-censor-win.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m streamclip.censor_setup
if errorlevel 1 goto failed
echo Automatic censorship is ready.
pause
exit /b 0
:failed
echo Setup failed. See the message above.
pause
exit /b 1
