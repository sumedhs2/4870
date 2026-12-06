# Lab 6 on Windows

Use a Visual Studio developer terminal with the C++ tools installed. From the Lab 6 directory, run:

```bat
cmake --preset windows-x64-release
cmake --build --preset windows-x64-release
ctest --preset windows-x64-release
```

You can also open [Lab6.sln](Lab6.sln) and select **Release | x64**. **Lab6Tests** runs the synthetic layer tests. **Lab6Inference** needs the original input data and weights. Set `LAB6_DATA` to the course data directory.

## AVX-VNNI

The portable baseline builds with MSVC. The AVX-VNNI path requires a compiler such as Intel oneAPI or Clang with `-mavxvnni` support, and an AVX-VNNI-capable x86 processor. See [build_vnni_windows.cmd](build_vnni_windows.cmd) for the explicit VNNI build. Keep the image, run count, and precision fixed when comparing implementations.
