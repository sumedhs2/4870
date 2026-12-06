@echo off
setlocal
cd /d "%~dp0"

set "PY_EXE="
if exist "%LOCALAPPDATA%\Python\bin\python.exe" set "PY_EXE=%LOCALAPPDATA%\Python\bin\python.exe"
if not defined PY_EXE (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        echo %%P | findstr /I "WindowsApps" >nul
        if errorlevel 1 if not defined PY_EXE set "PY_EXE=%%P"
    )
)
if not defined PY_EXE (
    echo ERROR: Python not found. Install Python 3 and re-run.
    exit /b 1
)

"%PY_EXE%" "scripts\bench_tensor_g1.py" %*
exit /b %ERRORLEVEL%
