@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    echo Run "Setup Python dependencies.cmd" first. See README.md.
    pause
    exit /b 1
)
echo Downloads Ollama, Qwen3 and your selected Whisper model if missing.
echo This can transfer several GB. Keep this window open during setup.
choice /C YN /M "Continue"
if errorlevel 2 exit /b 1
if not exist ".tools\ollama-0.40.16\ollama.exe" if not exist ".tools\ollama.exe" (
    powershell -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0scripts\get-ollama.ps1" || goto :failed
)
set "STREAMCLIP_WHISPER_CHOICE=large-v3"
choice /C LM /M "Whisper model [L=large-v3, M=medium for 8 GB GPUs like RTX 3070]"
if errorlevel 2 set "STREAMCLIP_WHISPER_CHOICE=medium"
".venv\Scripts\python.exe" -m streamclip weights %STREAMCLIP_WHISPER_CHOICE% || goto :failed
".venv\Scripts\python.exe" -m streamclip qwen || goto :failed
choice /C YN /M "Download the optional Qwen3-VL model for visual analysis (3.3 GB)"
if errorlevel 2 goto :ready
".venv\Scripts\python.exe" -m streamclip qwen --vision || goto :failed
:ready
if "%STREAMCLIP_WHISPER_CHOICE%"=="medium" echo In the app, enable the 8 GB VRAM option or choose Whisper medium.
echo Ready. Run "Start StreamClip.cmd".
pause
exit /b 0

:failed
echo Setup did not finish. Details are above and in work\ollama.log when Ollama is running.
pause
exit /b 1
