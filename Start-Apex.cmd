@echo off
rem Double-click this file to start Apex. Drag a folder onto it to work in that folder.
rem The first time, it installs the Python packages of Apex and then sets up the model. It asks before each large download.
setlocal
cd /d "%~dp0"
set "VENV=%USERPROFILE%\.apex\venv"
set "PY=%VENV%\Scripts\python.exe"
if exist "%PY%" goto check
set "PY=python"
python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul
if errorlevel 1 set "PY=py"
"%PY%" -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul
if errorlevel 1 goto nopython
:check
"%PY%" -c "import apex_harness, fastapi, uvicorn, httpx, psutil, huggingface_hub, pypdf, cryptography, qrcode" >nul 2>nul
if not errorlevel 1 goto start
echo Apex needs some Python packages. It downloads them from the internet into %VENV%
echo To cancel, close this window.
pause
if not exist "%VENV%\Scripts\python.exe" "%PY%" -m venv "%VENV%"
set "PY=%VENV%\Scripts\python.exe"
if not exist "%PY%" goto failed
"%PY%" -m ensurepip >nul 2>nul
"%PY%" -m pip install --disable-pip-version-check -e .
if errorlevel 1 goto failed
:start
"%PY%" -m apex_harness start %*
if errorlevel 1 goto stopped
exit /b 0

:nopython
echo Apex needs Python 3.10 or newer, and this computer does not have it.
echo What to do: install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
echo Then double-click this file again.
goto stopped

:failed
echo The Python packages could not be installed.
echo What to do: check the internet connection, then double-click this file again.

:stopped
echo.
echo Read the message above, then press a key to close this window.
pause >nul
exit /b 1
