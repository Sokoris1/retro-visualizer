@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=py -3
%PY% --version >nul 2>&1 || set PY=python
%PY% --version >nul 2>&1 || (
  echo Python not found. Install it from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during installation.
  pause
  exit /b
)
%PY% -c "import numpy, PIL, imageio_ffmpeg, moderngl, tkinter" >nul 2>&1 || %PY% -m pip install numpy pillow imageio-ffmpeg moderngl
%PY% -c "import pygame" >nul 2>&1 || %PY% -m pip install pygame-ce
%PY% visualizer.py
if errorlevel 1 pause
