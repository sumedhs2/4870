@echo off
setlocal
cd /d "%~dp0"
if not exist out\Lab6Inference.exe (
  echo Build first using build_windows.cmd in the Developer Command Prompt.
  exit /b 1
)
set "LAB6_DATA=%CD%\data"
set QBITS=8
set LAB6_RUNS=100
set LAB6_BENCH=1
out\Lab6Inference.exe
