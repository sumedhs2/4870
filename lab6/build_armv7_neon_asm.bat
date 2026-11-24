@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem Generate ARMv7-A / Cortex-A9 assembly, objects, and vectorization reports.
rem Requires an ARM GNU cross-toolchain in PATH (for example Vitis arm-none-eabi).
rem Override auto detection by setting ARM_PREFIX before running this script.

if not defined ARM_PREFIX (
    for %%P in (arm-none-eabi arm-linux-gnueabihf arm-xilinx-eabi) do (
        if not defined ARM_PREFIX (
            where %%P-g++ >nul 2>&1
            if not errorlevel 1 set "ARM_PREFIX=%%P"
        )
    )
)

if not defined ARM_PREFIX (
    echo ERROR: No ARM GNU C++ cross-compiler found in PATH.
    echo Open a Vitis command prompt, or install an ARM GNU cross-toolchain.
    echo Expected: arm-none-eabi-g++ or arm-linux-gnueabihf-g++.
    exit /b 1
)

where %ARM_PREFIX%-g++ >nul 2>&1
if errorlevel 1 (
    echo ERROR: %ARM_PREFIX%-g++ not found in PATH.
    exit /b 1
)
where %ARM_PREFIX%-objdump >nul 2>&1
if errorlevel 1 (
    echo ERROR: %ARM_PREFIX%-objdump not found in PATH.
    exit /b 1
)

rem ARM Linux hard-float toolchains use the hard-float ABI; bare-metal default
rem uses softfp here. To match your actual ZedBoard build, set ARM_FLOAT_ABI.
set "FLOAT_ABI=softfp"
if /I "%ARM_PREFIX%"=="arm-linux-gnueabihf" set "FLOAT_ABI=hard"
if defined ARM_FLOAT_ABI set "FLOAT_ABI=%ARM_FLOAT_ABI%"
if not defined ARM_OPT set "ARM_OPT=-O2"

set "COMMON=-std=c++17 %ARM_OPT% -ftree-vectorize -mcpu=cortex-a9 -mfpu=neon-vfpv3 -mfloat-abi=%FLOAT_ABI% -Isrc -g -fverbose-asm"

if not exist "out\armv7\asm" mkdir "out\armv7\asm"
if not exist "out\armv7\obj" mkdir "out\armv7\obj"
if not exist "out\armv7\disasm" mkdir "out\armv7\disasm"
if not exist "out\armv7\reports" mkdir "out\armv7\reports"

echo Compiler: %ARM_PREFIX%-g++
echo CPU: Cortex-A9, FPU: NEON-vfpv3, Float ABI: %FLOAT_ABI%, Optimization: %ARM_OPT%
echo.

for %%F in (
    "src\tests\test_layers.cpp"
    "src\ML.cpp"
    "src\Model.cpp"
    "src\Quantization.cpp"
    "src\Utils.cpp"
    "src\layers\Layer.cpp"
    "src\layers\Convolutional.cpp"
    "src\layers\Dense.cpp"
    "src\layers\MaxPooling.cpp"
    "src\layers\Softmax.cpp"
) do (
    call :CompileOne "%%~F"
    if errorlevel 1 exit /b 1
)

echo.
echo SUCCESS: Generated all ARMv7 assembly and disassembly files.
echo See out\armv7\asm, out\armv7\disasm, and out\armv7\reports.
exit /b 0

:CompileOne
set "SRC=%~1"
set "NAME=%~n1"
echo [ARMv7] %SRC%

rem GCC compiler assembly + reports on auto-vectorized and missed loops.
"%ARM_PREFIX%-g++" %COMMON% -fopt-info-vec-optimized -fopt-info-vec-missed -S "%SRC%" -o "out\armv7\asm\%NAME%.s" 2> "out\armv7\reports\%NAME%.vec.txt"
if errorlevel 1 (
    echo ERROR: ARM assembly generation failed for %SRC%.
    echo See out\armv7\reports\%NAME%.vec.txt
    exit /b 1
)

rem Build a real ARM .o file for machine-code disassembly.
"%ARM_PREFIX%-g++" %COMMON% -c "%SRC%" -o "out\armv7\obj\%NAME%.o"
if errorlevel 1 (
    echo ERROR: ARM object generation failed for %SRC%.
    exit /b 1
)

rem Disassemble, demangle C++ symbols, and interleave source where possible.
"%ARM_PREFIX%-objdump" -d -r -C -S "out\armv7\obj\%NAME%.o" > "out\armv7\disasm\%NAME%.asm"
if errorlevel 1 (
    echo ERROR: ARM disassembly failed for %SRC%.
    exit /b 1
)
exit /b 0
