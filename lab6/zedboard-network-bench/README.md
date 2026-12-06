# Lab 6 ZedBoard benchmarks — lab network transfer edition

These are the corrected versions of the two C benchmarks. They do not require
any manual SD-card copying or renaming of model files. Both use **your existing
`data/` tree**, uploaded over HTTP by `scripts/file_transfer_vitis` and
`scripts/upload_data`.

## Why the previous program failed

The previous `full_network` source opened `0:/IMG0.BIN`. Your upload script
instead creates `data/` and uploads `data/image_0.bin`,
`data/model/conv1_weights.bin`, etc. The corrected application mounts FatFs
with `/` (just like your original `ML.cpp`) and opens `data/image_0.bin`.

## Exact procedure

1. **Do not reformat or reupload** if `upload_data` has already succeeded and
   the files are still present. Your `upload_data` script calls **REFORMAT**,
   so running it again would reformat the file-transfer server's storage.
2. In the existing Vitis application, replace `zedboard_full_network_bench.c`
   with `src/zedboard_full_network_bench.c` from this package.
3. Ensure only **one** of the two benchmark `.c` files is included in the Vitis
   application. Each defines `main()`.
4. Build and launch the application using the exact same Vitis/flash workflow
   you used to obtain the previous UART log. Do **not** launch the transfer
   server immediately before the benchmark unless files need to be uploaded.
5. Capture all `RESULT_FULL` lines and `DONE` from UART.
6. Repeat with `zedboard_conv2_bench.c` in the application (remove the full
   network `.c` file first), to capture the `RESULT` lines.
7. Run `python tools/analyze_results.py zedboard_uart.txt` from a host with
   Python 3 to generate CSV and latency plots for the report.

There are **100 timed runs + a warmup** per setting. `-O3` and identical
compiler flags should be used for every configuration.

## What the programs open

| Program | Uploaded paths |
| --- | --- |
| Full network | `data/image_0.bin`; `data/model/conv{1..6}_{weights,biases}.bin`; `data/model/dense{1,2}_{weights,biases}.bin`; `data/image_0_data/layer_11_output.bin` |
| Conv2 only | `data/image_0_data/layer_0_output.bin`; `data/model/conv2_weights.bin`; `data/model/conv2_biases.bin`; `data/image_0_data/layer_1_output.bin` |

All paths are relative to the FatFs root, consistent with `ML.cpp`'s
`Path basePath("data")` and `f_mount(&fatfs, "/", 1)`.

## Troubleshooting

- `Missing data/image_0.bin (FatFs=4)` usually means the `data/` directory
  is absent on the mounted filesystem, or the application points to another drive.
- `Missing data/model/... (FatFs=...)` means the relevant uploaded model file
  isn't visible to FatFs. If long-name handling is unavailable in this BSP,
  review xilffs LFN settings; the original model's filenames use long names.
- If no files are found, use the original `file_transfer_vitis` server and
  verify `curl http://192.168.1.2/data/image_0.bin` returns the image bytes
  before attempting another upload. The server and benchmark run as separate
  applications, so do not expect them to run simultaneously.
- An ELF that links doesn't prove the data can be read; the first file-open
  result is the decisive diagnostic.

## Scope

The tests are FP32 CPU-only and vary the Conv2 implementation. Do not compare
these results directly to INT8 AVX-VNNI on your x86 laptop. The host smoke
checks verify data loading and reference output consistency, not ZedBoard
latency. Vitis 2020.1 and physical board execution still need verification.
