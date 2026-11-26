@echo off
title AURA-Quant Portfolio Balancing Dashboard
echo ================================================================================
echo               AURA-Quant: Financial Portfolio Balancing Engine
echo             Birla Institute of Technology (BIT), Mesra - CSE Dept
echo ================================================================================
echo.

cd /d "%~dp0"

:: 1. Check if Python is installed and accessible in PATH
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not found on your system or not added to PATH.
    echo Please install Python (3.9 - 3.13) from https://www.python.org/
    echo and make sure to check "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)

:: 2. Check if app.py exists in this directory
if not exist "app.py" (
    echo [ERROR] "app.py" not found in the current directory!
    echo Please make sure run_dashboard.bat and app.py are in the same folder.
    echo.
    pause
    exit /b 1
)

:: 3. Check for dependencies and auto-install if missing
echo [*] Checking Python dependencies (streamlit, plotly, pandas, numpy, scipy)...
python -c "import streamlit, plotly, pandas, numpy, scipy" >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [*] Required packages missing. Automatically installing dependencies via pip...
    echo [*] This only happens once. Please wait 1-2 minutes...
    echo.
    python -m pip install streamlit plotly pandas numpy scipy
    if %ERRORLEVEL% NEQ 0 (
        echo [ERROR] Failed to install required packages. Please check your internet connection.
        pause
        exit /b 1
    )
    echo [*] Dependencies installed successfully!
)

:: 4. Launch Streamlit Application
echo.
echo [*] Launching dashboard in your default browser...
echo [*] Press Ctrl+C in this terminal window to stop the server when finished.
echo ================================================================================
echo.

python -m streamlit run app.py

pause
