@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PIP_CONFIG_FILE=NUL"
if exist ".venv\.streamclip-installed" (
    echo A project environment already exists. It has been left as-is.
    echo Run Diagnostics.cmd to check it. See README.md for a fresh installation.
    pause
    exit /b 0
)
echo Downloads packages from PyPI and the official PyTorch CUDA wheel index.
choice /C YN /M "Continue"
if errorlevel 2 exit /b 1
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -c "import sys; assert sys.maxsize > 2**32" >nul 2>&1
    if errorlevel 1 (
        python -c "import sys; assert sys.version_info[:2] in ((3,11),(3,12)) and sys.maxsize > 2**32" || goto :failed
        python -m venv .venv || goto :failed
    ) else (
        py -3.11 -m venv .venv || goto :failed
    )
)
".venv\Scripts\python.exe" -m pip --isolated --disable-pip-version-check install --index-url https://pypi.org/simple setuptools==78.1.0 wheel==0.45.1 || goto :failed
".venv\Scripts\python.exe" -m pip --isolated --disable-pip-version-check install --no-deps --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130 || goto :failed
".venv\Scripts\python.exe" -m pip --isolated --disable-pip-version-check install --no-build-isolation --index-url https://pypi.org/simple -r requirements-win.txt || goto :failed
".venv\Scripts\python.exe" -m pip --disable-pip-version-check check || goto :failed
type nul > ".venv\.streamclip-installed"
echo Ready. Run "Setup Ollama and models.cmd", then "Start StreamClip.cmd".
pause
exit /b 0

:failed
echo Setup did not finish. See README.md for how to retry the installation.
pause
exit /b 1
