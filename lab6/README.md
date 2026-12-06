# Lab 6: Profiling and optimizing CNN inference

The course CNN was the same across the CPU benchmarks. I compared a scalar baseline with spatial tiling, threading, and vector instructions, then explored how the workload mapped to the ZedBoard and Pixel 6a. Keeping the network fixed made it possible to measure the effect of the implementation choices.

## Pixel 6a CPU measurements

| Signed INT8 path | Mean inference | Max output error |
| --- | ---: | ---: |
| Scalar | 143.710 ms | 0 |
| Spatially tiled | 25.154 ms | 0 |
| Threaded | 10.017 ms | 0 |
| SIMD | 2.910 ms | 0 |

These values come from the [Tensor G1 CPU benchmark CSV](results/tensor_g1/modes_q8.csv). The [signed INT8 NNAPI program](scripts/bench_tensor_g1_tpu.cpp) is a separate test targeting the Edge TPU. See the [Team 3 report](report/lab6_report_team03.pdf) for the desktop AVX-VNNI, ARM, and board comparisons.

## Build and test

From the lab directory on Linux:

```sh
make -C src
make -C src test
```

The [Windows guide](README_WINDOWS.md) has the CMake and Visual Studio routes. The synthetic layer tests generate their own inputs. For full inference, point `LAB6_DATA` at the course data directory containing `image_0.bin` and `model/`.

Use [collect_tiling.py](scripts/collect_tiling.py) to reproduce the tile-size sweep. The [ADB runner](scripts/bench_tensor_g1.py) exercises CPU paths on Android, while the [bare-metal benchmarks](zedboard-network-bench/) profile Conv2 and full inference on the ZedBoard.
