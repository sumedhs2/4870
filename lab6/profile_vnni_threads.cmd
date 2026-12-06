@echo off
setlocal EnableExtensions
REM Profile the Intel AVX-VNNI algorithm in VTune Threading mode with PDB symbols.
REM Run in an Intel oneAPI command prompt, from any working directory.
REM Does not change the existing out\Lab6InferenceVNNI.exe executable.
set "ROOT=%~dp0"
cd /d "%ROOT%" || goto :fail

where icx >nul 2>&1
if errorlevel 1 (
  echo ERROR: icx not found. Use the Intel oneAPI command prompt.
  goto :fail
)
where vtune >nul 2>&1
if errorlevel 1 (
  echo ERROR: vtune not found. Use the Intel oneAPI command prompt.
  goto :fail
)
if not exist "src\ML.cpp" (
  echo ERROR: Place this CMD in the extracted lab6_complete_windows_with_data project root.
  goto :fail
)
set "LAB6_DATA=%ROOT%data"
if not exist "%LAB6_DATA%\model\conv1_weights.bin" (
  echo ERROR: Could not find model data at "%LAB6_DATA%"
  goto :fail
)
if not exist out mkdir out
if not exist out\obj_vnni_profile mkdir out\obj_vnni_profile

set "PROFILE_EXE=%ROOT%out\Lab6InferenceVNNIProfile.exe"
set "PROFILE_PDB=%ROOT%out\Lab6InferenceVNNIProfile.pdb"
echo.
echo Building optimized AVX-VNNI application with source symbols...
echo Original executable will NOT be overwritten.
icx /nologo /std:c++17 /EHsc /MD /Zi /O2 /I"src" -mavx2 -mavxvnni /Fo"out\obj_vnni_profile\\" ^
 "src\ML.cpp" "src\Model.cpp" "src\Quantization.cpp" "src\Utils.cpp" ^
 "src\layers\Layer.cpp" "src\layers\Convolutional.cpp" ^
 "src\layers\Dense.cpp" "src\layers\MaxPooling.cpp" "src\layers\Softmax.cpp" ^
 /Fe:"%PROFILE_EXE%" /link /DEBUG:FULL /PDB:"%PROFILE_PDB%" /OPT:REF /OPT:ICF
if errorlevel 1 (
  echo.
  echo ERROR: Profiling build failed. Please share the compiler's error output.
  goto :fail
)
if not exist "%PROFILE_EXE%" (
  echo ERROR: Compiler did not produce expected EXE.
  goto :fail
)
if not exist "%PROFILE_PDB%" (
  echo WARNING: Could not find symbol file at "%PROFILE_PDB%".
  echo VTune may still show unnamed func@ addresses. Look for a .pdb in out.
)

set "QBITS=8"
set "LAB6_MODE=simd"
set "LAB6_BENCH=0"
REM i7-1265U has 10 physical cores (2 P-cores + 8 E-cores) and 12 logical threads.
set "LAB6_THREADS=4"
set "LAB6_RUNS=1000"
echo.
echo Launching VTune Threading analysis (%LAB6_THREADS% threads, %LAB6_RUNS% runs)...
vtune -collect threading -data-limit=500 -- out\Lab6InferenceVNNIProfile.exe
set "RC=%ERRORLEVEL%"

echo.
echo VTune exit code: %RC%
echo Open the new result directory (r###tr) in VTune; check Summary and Platform/Bottom-up.
echo If functions remain unnamed, add this folder to VTune symbol search: %ROOT%out
pause
exit /b %RC%
:fail
echo.
echo Nothing was changed in the original VNNI executable.
pause
exit /b 1
