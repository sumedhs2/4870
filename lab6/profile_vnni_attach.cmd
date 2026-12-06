@echo off
setlocal EnableExtensions
rem Run this file from the root of lab6_complete_windows_with_data.
rem Uses the already-working oneAPI Intel executable, then ATTACHES VTune.
set "ROOT=%~dp0"
cd /d "%ROOT%" || goto :fail
set "LAB6_DATA=%ROOT%data"
set "QBITS=8"
set "LAB6_MODE=simd"
set "LAB6_BENCH=0"
set "LAB6_THREADS=4"
rem Keep it alive long enough for VTune to attach.
set "LAB6_RUNS=30000"

if not exist "%ROOT%out\Lab6InferenceVNNI.exe" (
  echo ERROR: Missing "%ROOT%out\Lab6InferenceVNNI.exe"
  goto :fail
)
if not exist "%LAB6_DATA%\model\conv1_weights.bin" (
  echo ERROR: Missing model files at "%LAB6_DATA%"
  goto :fail
)
where vtune >nul 2>&1
if errorlevel 1 (
  echo ERROR: VTune command not found. Launch this script from an Intel oneAPI command prompt.
  goto :fail
)

echo Starting already-working VNNI inference in a separate console...
echo LAB6_DATA=%LAB6_DATA%
echo Runs=%LAB6_RUNS%
start "Lab6 VNNI inference" /D "%ROOT%" "%ROOT%out\Lab6InferenceVNNI.exe"
if errorlevel 1 goto :fail

echo.
echo Attaching VTune. This bypasses VTune's failing executable launcher.
echo If VTune fails, try: vtune -collect hotspots -knob sampling-mode=sw -- notepad.exe
rem Let VTune choose an available new result folder; it prints the path.
vtune -collect hotspots -knob sampling-mode=sw -target-process Lab6InferenceVNNI.exe
set "RC=%ERRORLEVEL%"
echo.
echo VTune exit code: %RC%
echo Check the VTune output above for the saved results directory.
pause
exit /b %RC%

:fail
echo.
echo No changes were made to your program or model data.
pause
exit /b 1
