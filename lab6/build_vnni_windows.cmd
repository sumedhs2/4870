@echo off
setlocal
REM Save this script next to Lab6.sln in lab6_complete_windows_with_data.
REM Run from an Intel oneAPI command prompt with Visual C++ environment available.
cd /d "%~dp0"

where icx >nul 2>&1
if errorlevel 1 (
  echo ERROR: Intel icx compiler is not on PATH.
  echo Open the Intel oneAPI command prompt, or initialize your installed oneAPI environment.
  echo No additional software is required if you already installed Intel oneAPI C++.
  exit /b 1
)

if not exist "src\ML.cpp" (
  echo ERROR: Put build_vnni_windows.cmd in the extracted project root, beside Lab6.sln.
  exit /b 1
)

if not exist "out" mkdir "out"
if not exist "out\obj_vnni" mkdir "out\obj_vnni"

echo Building a genuine AVX-VNNI target with Intel icx...
echo Your CPU must support AVX-VNNI before you RUN the resulting executable.

icx /nologo /std:c++17 /EHsc /O2 /MD /I"src" -mavx2 -mavxvnni /Fo"out\obj_vnni\\" ^
 "src\ML.cpp" "src\Model.cpp" "src\Quantization.cpp" "src\Utils.cpp" ^
 "src\layers\Layer.cpp" "src\layers\Convolutional.cpp" ^
 "src\layers\Dense.cpp" "src\layers\MaxPooling.cpp" "src\layers\Softmax.cpp" ^
 /Fe:"out\Lab6InferenceVNNI.exe"

if errorlevel 1 (
 echo.
 echo VNNI compilation failed. Copy the exact compiler error output; do not run an old EXE.
 exit /b 1
)

echo.
echo Built out\Lab6InferenceVNNI.exe
where dumpbin >nul 2>&1
if not errorlevel 1 (
 echo Checking whether VPDPBUSD appears in the executable:
 dumpbin /disasm "out\Lab6InferenceVNNI.exe" | findstr /i "vpdpbusd"
)
echo.
echo After confirming your CPU supports AVX-VNNI, run:
echo   set "LAB6_DATA=%%CD%%\data"
echo   set "QBITS=8"
echo   set "LAB6_MODE=simd"
echo   set "LAB6_RUNS=100"
echo   set "LAB6_THREADS=4"
echo   out\Lab6InferenceVNNI.exe
exit /b 0
