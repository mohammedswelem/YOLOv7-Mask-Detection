@echo off
title YOLOv7 Face Mask Detection - Web UI
echo ============================================
echo   YOLOv7 Face Mask Detection - Web UI
echo   By Mohammed Swelem
echo ============================================
echo.

:: Navigate to the project directory
cd /d "%~dp0"

:: Locate Python 3.11
set PYTHON="C:\Users\moham\AppData\Local\Python\pythoncore-3.11-64\python.exe"
if not exist %PYTHON% (
    where py >nul 2>nul
    if %ERRORLEVEL% equ 0 (
        set PYTHON=py -3.11
    )
)

%PYTHON% --version >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python 3.11 not found.
    echo Please install Python 3.11 from:
    echo https://www.python.org/downloads/release/python-3119/
    pause
    exit /b 1
)

echo Found:
%PYTHON% --version
echo.

:: Only run pip install if any required module is missing
echo [1/2] Checking installed Python modules...
%PYTHON% -c "import flask, torch, torchvision, cv2, numpy, yaml, scipy, matplotlib, PIL, tqdm, seaborn, pandas" >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [*] Missing modules detected. Installing dependencies...
    %PYTHON% -m pip install --upgrade pip setuptools wheel --quiet
    %PYTHON% -m pip install -r requirements.txt torchvision flask
    if %ERRORLEVEL% neq 0 (
        echo [WARNING] Retrying core web/vision packages...
        %PYTHON% -m pip install torchvision flask
    )
) else (
    echo [OK] All required modules are already installed.
)

echo.
echo ============================================
echo [2/2] Launching Web UI...
echo ============================================
echo.
echo   Browser will open automatically when ready:
echo       http://127.0.0.1:5000
echo.
echo   Press Ctrl+C to stop the server.
echo ============================================
echo.

%PYTHON% app.py

echo.
echo Server stopped.
pause
