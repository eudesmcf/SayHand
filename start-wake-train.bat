@echo off
setlocal
cd /d "%~dp0"
uv run --with sounddevice --with numpy --with scipy python tools\wake_train.py
pause
