@echo off
setlocal
set SAYHAND_LOCAL_KEY=local
cd /d "%~dp0"

echo [1/2] Starting local Whisper voice server on http://127.0.0.1:8787/v1 ...
start "SayHand Local Voice (Whisper)" cmd /c "uv run --with faster-whisper --with nvidia-cublas-cu12 --with nvidia-cudnn-cu12 --with fastapi --with uvicorn --with python-multipart python tools\local_whisper.py"

echo [2/2] Waiting 3s and launching SayHand...
timeout /t 3 /nobreak >nul
start "" "%LOCALAPPDATA%\Programs\SayHand\sayhand-0.3.0-windows-x64\sayhand.exe"
