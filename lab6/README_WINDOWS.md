# Lab 6 on Windows — Visual Studio + Intel oneAPI

This package includes the cleaned source, actual model data, Windows build scripts, and IDE build files. It does not require GNU Make, Ubuntu, or WSL. The original Makefile remains for Linux and the lab machines.

## Start with the Developer Command Prompt (most direct)

Run `where cl`. If the compiler is present, run `build_windows.cmd`, then `out\Lab6Tests.exe`, then `run_windows.cmd` from the package root. This bypasses the VS project files entirely. See `START_HERE_WINDOWS.txt`.

## Alternative: Start in Visual Studio

1. Extract the ZIP.
2. In Visual Studio: **File > Open > Project/Solution**, then choose **`Lab6.sln`** (do not open `src/Model.cpp` as a loose file).
3. In the toolbar, select **Release** and **x64**.
4. In Solution Explorer, right-click **Lab6Tests** > **Set as Startup Project**.
5. Choose **Build > Build Solution** (Ctrl+Shift+B), then **Debug > Start Without Debugging** (Ctrl+F5).
6. Expected test output ends with `ALL SYNTHETIC LAYER TESTS PASSED`.

Two projects are included:

- `Lab6Tests`: synthetic reference-vs-optimized tests, without weight files.
- `Lab6Inference`: real model inference/benchmarks; uses the `data/image_0.bin` and `data/model/*.bin` included here.

This VS 2026 solution targets **v145**. If Visual Studio reports a missing file such as `Microsoft.VCToolsVersion.VC.14.52.props`, the actual MSVC build-tool component is missing or incomplete. In Visual Studio Installer select **Modify** for Visual Studio 2026, enable **Desktop development with C++**, ensure **MSVC Build Tools for x64/x86 (Latest)** and a Windows SDK are included, then apply. If your installed tools are different, right-click the top-level solution and choose **Retarget solution**. Do not download another IDE or copy Microsoft .props files manually. Alternatively use **File > Open > Folder** on this bundle's root; CMakePresets.json provides Windows x64 Debug/Release configurations. Visual Studio C++ CMake tools must be part of your VS installation for that second path.

## Using Intel oneAPI (optional, for the actual VNNI experiment)

Intel oneAPI is NOT required for the baseline. Run the baseline tests first.

1. In Visual Studio, right-click the project in Solution Explorer and select Intel Compiler > Use Intel oneAPI DPC++/C++ Compiler, or use Project > Properties > Configuration Properties > General > Platform Toolset and select **Intel C++ Compiler <installed version>**. Choose the normal Intel C++ compiler, not the SYCL-specific DPC++ toolset, for this ordinary C++ program. If that option isn't present, your installed Intel toolchain may not have Visual Studio integration for your VS version; the default MSVC build still works.
2. For AVX-VNNI **only on a CPU that actually supports AVX-VNNI**, set Project > Properties > C/C++ > Command Line > Additional Options to `-mavx2 -mavxvnni` for the relevant project and configuration, and rebuild. Intel `icx` supports GCC-style instruction flags; exact configuration menus may depend on the installed Intel version. The source uses explicit `VPDPBUSD` intrinsics only when the compiler defines `__AVXVNNI__` (or `__AVX512VNNI__` and `__AVX512VL__`).
3. Do not enable these instructions on a CPU without this instruction set. The executable can crash with an illegal-instruction exception. `-mavx2` by itself does **not** enable VNNI. AVX-512 VNNI (`-mavx512vnni -mavx512vl -mavx2`) is a distinct option if supported by the target CPU and compiler.
4. Benchmark in **Release x64**, not Debug, and use the same machine, data, and repeat count for comparisons.

**Important:** the Intel oneAPI installation does not automatically make your CPU support new instructions; check its instruction capabilities before running VNNI binaries. Lab 6 requires benchmark results from the lab computers for the leaderboard.

## Alternative: native CMake, using Visual Studio

You can also open the extracted root folder with **File > Open > Folder**, select `windows-x64-release` in the configuration dropdown, build target `lab6_layer_tests` and run it. This is why `CMakeLists.txt` and `CMakePresets.json` are included.

To compile without VNNI from a Windows developer terminal with CMake available:

```bat
cmake --preset windows-x64-release
cmake --build --preset windows-x64-release
ctest --preset windows-x64-release
```

## Running real model data in Visual Studio

Select `Lab6Inference` as Startup Project. The `data/` folder is already in the bundle root. The VS inference project sets its working directory and `LAB6_DATA` environment variable under Project > Properties > Configuration Properties > Debugging. Use an absolute path for `LAB6_DATA` if unsure about the default working directory. For instance, `LAB6_DATA=C:\\Users\\YourUser\\Downloads\\lab6_code_windows\\data`. The runner also accepts `LAB6_MODE=naive` or `tiled` or `threaded` or `simd`, `QBITS=8`, `LAB6_RUNS=100`, and `LAB6_BENCH=1` as environment variables.

The `.sln`/`.vcxproj` and CMake files were created here and **verified structurally**. CMake compilation and its synthetic tests passed on Linux with GCC; Windows/MSVC and Intel oneAPI compilation **could not be executed in this environment**. Any Windows-specific errors should be addressed from the actual Visual Studio Build Output, rather than assuming it works.
