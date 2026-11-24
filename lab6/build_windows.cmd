@echo off
setlocal
cd /d "%~dp0"
where cl >nul 2>&1
if errorlevel 1 (
  echo ERROR: Microsoft C++ compiler ^(cl.exe^) is unavailable in this terminal.
  echo Open "Developer Command Prompt for Visual Studio" or "x64 Native Tools Command Prompt".
  echo If cl still is missing, open Visual Studio Installer, Modify, Desktop development with C++.
  exit /b 1
)
if not exist out mkdir out
if not exist out\obj mkdir out\obj
set COMMON=/nologo /std:c++17 /EHsc /O2 /MD /W3 /I"src" /Foout\obj\
echo Building Lab6Tests...
cl %COMMON% /Fe:"out\Lab6Tests.exe" "src\tests\test_layers.cpp" "src\Model.cpp" "src\Quantization.cpp" "src\Utils.cpp" "src\layers\Layer.cpp" "src\layers\Convolutional.cpp" "src\layers\Dense.cpp" "src\layers\MaxPooling.cpp" "src\layers\Softmax.cpp"
if errorlevel 1 exit /b 1
echo Building Lab6Inference...
cl %COMMON% /Fe:"out\Lab6Inference.exe" "src\ML.cpp" "src\Model.cpp" "src\Quantization.cpp" "src\Utils.cpp" "src\layers\Layer.cpp" "src\layers\Convolutional.cpp" "src\layers\Dense.cpp" "src\layers\MaxPooling.cpp" "src\layers\Softmax.cpp"
if errorlevel 1 exit /b 1
echo.
echo Build succeeded. Run: out\Lab6Tests.exe
exit /b 0
