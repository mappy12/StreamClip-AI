@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    echo Run "Setup Python dependencies.cmd" first. See README.md.
    pause
    exit /b 1
)
echo Downloads Ollama and Qwen3 when missing. Whisper large-v3 downloads if needed.
echo This can transfer several GB. Keep this window open during setup.
choice /C YN /M "Continue"
if errorlevel 2 exit /b 1
if not exist ".tools\ollama-0.40.16\ollama.exe" if not exist ".tools\ollama.exe" (
    powershell -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0scripts\get-ollama.ps1" || goto :failed
)
".venv\Scripts\python.exe" -m streamclip weights large-v3 || goto :failed
".venv\Scripts\python.exe" -m streamclip qwen || goto :failed
choice /C YN /M "Download the optional Qwen3-VL model for visual analysis (3.3 GB)"
if errorlevel 2 goto :ready
".venv\Scripts\python.exe" -m streamclip qwen --vision || goto :failed
:ready
echo Ready. Run "Start StreamClip.cmd".
pause
exit /b 0

:failed
echo Setup did not finish. Details are above and in work\ollama.log when Ollama is running.
pause
exit /b 1
