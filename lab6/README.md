# Lab 6 | CPU and Tensor G1 inference benchmarking

This is a **refactor of the uploaded source**, not a replacement neural network.
The layer shapes, weight-file names, per-layer quantization parameters, and MAC
accelerator interface were retained. The course CNN architecture and file format are shared across the tested backends.

## Layout

- `src/ML.cpp`: model construction, command-line environment options, timed inference, output comparison.
- `src/layers/Convolutional.cpp`: scalar, cache-tiled, threaded, VNNI/NEON, and legacy MAC paths.
- `src/layers/Dense.cpp`: scalar, tiled, threaded, safe VNNI, and legacy MAC paths.
- `src/Parallel.h`: one shared host thread pool, serial fallback on bare-metal.
- `src/tests/test_layers.cpp`: generated small test cases for convolution, dense (ReLU/softmax/none), and pooling.
- `analysis/`: supplied tiling plot/notebook and the previous ZedBoard test log (kept for reference).
- `scripts/collect_tiling.py`: rebuild and benchmark spatial tile sizes 2, 4, 8, 16, 32.

## Building and testing on the lab computer

From the bundle root:

```sh
cd src
make
make test
```

To compile the explicit x86 `VPDPBUSD` path:

```sh
make x86-vnni
# On an AVX-VNNI-capable lab PC only:
LAB6_DATA=../data LAB6_MODE=simd LAB6_RUNS=100 ./build/ml-vnni
```

**CPU instruction warning:** `-mavxvnni` requires AVX-VNNI support; AVX2 alone
is not sufficient. Some CPUs support AVX-512 VNNI (`-mavx512vnni -mavx512vl`)
instead. Verify the lab computer's flags before running the binary.
The code also builds without any explicit VNNI flag: in that case the SIMD
function uses the portable tiled implementation, not a hand-written SSE2/AVX kernel.

## Data required for full inference

Use the course input image and model weights to run full inference. The required layout is:

```text
data/
  image_0.bin
  model/
    conv1_weights.bin
    conv1_biases.bin
    ... (all model files referenced by ML.cpp)
```

Or set `LAB6_DATA=/absolute/path/to/your/data` to use another dataset.

## Benchmarks

The lab requires at least **100** inferences for before/after comparisons.
The new runner defaults to 100 timed inferences and prints **mean** and **minimum**
latency. One warm-up run is excluded from timing.

```sh
# All modes on the same data, 100 inferences each
LAB6_DATA=../data LAB6_BENCH=1 LAB6_RUNS=100 QBITS=8 ./build/ml

# Try different host thread counts (restart the executable for each change)
LAB6_DATA=../data LAB6_MODE=threaded LAB6_THREADS=8 ./build/ml

# Use original fp32 precision (optional quantization in this lab)
LAB6_DATA=../data QBITS=32 LAB6_BENCH=1 ./build/ml

# Full tiled benchmark sweep/plot, requires Python 3; matplotlib for PNG
cd ..
python3 scripts/collect_tiling.py
```

To change the spatial tile size manually, rebuild with e.g.
`-DLAB6_TILE_SIZE=16` (default: 8). The channel tile remains 32.

### Notes for the report

The lab handout requires identification of ZedBoard cache sizes, reordering
memory accesses, charts for weight/input/output access patterns, a before/after
comparison over at least 100 inferences, a tiled size sweep, and a latency plot.
The provided `analysis/tiling_access_patterns.png` is preserved, but its
contents have **not** been independently verified against the cleaned code.
Multithreading and x86 SIMD comparisons are labeled optional by the handout,
while ZedBoard SIMD support is discussed separately. Use measured timings
from your lab hardware, **not** the synthetic tests, in the report.

## What changed

1. Removed legacy test-driver, quantization sweep, old commented code, and
   obsolete personal debugging remarks from `ML.cpp` (~926 to ~305 lines).
2. Moved the duplicated thread pools into `src/Parallel.h`; threading is
   disabled on bare-metal ZedBoard builds. The convolution NEON kernel is
   opt-in via `LAB6_ENABLE_NEON` rather than enabled automatically.
3. Corrected dense VNNI: `VPDPBUSD` multiplies **uint8 x int8**, requiring
   `uint8(x) ^ 0x80` and `(zi + 128)` weight-sum bias correction. Replaced
   unsafe unaligned/out-of-bounds loads with padded local 32-byte buffers.
4. Ensured all optimized dense modes apply the configured activation, including
   softmax for the final classification layer; tiled quantization uses integer accumulators.
5. Implemented safe scalar fallback for pooling and standalone softmax modes.
6. Fixed `LayerData::saveData`, fixed alternate file paths for load/save,
   and made its buffer allocation use the matching array deleter.
7. Added independent layer correctness tests. The cache detects changes to the
   first/last weights and biases; model weights are assumed fixed after loading.
8. Preserved the Lab 5 hardware MAC path as a legacy option in the layers.

## Verification and limitations

- Compiles with GCC 14 / C++17, `-O3`, normal host flags.
- The synthetic layer tests pass for 32/8/4/2 bits, including VNNI using an
  AVX-512 VNNI + VL build on a compatible x86 test CPU.
- A non-VNNI build also passed under AddressSanitizer and UndefinedBehaviorSanitizer.
- An end-to-end synthetic full-model run with generated random weights also
  matched the naive output to four reported decimal places on the same x86
  test machine. It is a smoke test, not accuracy or performance validation.
- **Not verified:** the full classification model accuracy on unseen images,
  actual ZedBoard/Vitis compiler/linker support, on-board NEON and MAC paths,
  original claimed latency, the accuracy of archived analysis plots, or all
  possible layer dimensions/input distributions.
- The measured speed of this refactor may differ from your earlier ~0.45 ms.
The supplied model weights and image_0 have now been run: FP32 output matches the
saved intermediate layer references within a maximum absolute 4.2e-6; the 8-bit
paths run, and real-data VNNI has been checked on a compatible Linux x86 host.

On Windows, the shared thread pool is now enabled with standard C++ threads.
The earlier Windows port accidentally disabled it by checking a GCC-only macro.

**Do not upload the ZIP blindly**: copy your real data into place, rerun
correctness and timing on the actual lab computer, and conform to the course's
submission naming/report requirements (`lab6_code_<group>.zip` and PDF report).

## Tensor G1 and board results

The [team report](report/lab6_report_team03.pdf) covers x86 threading and AVX-VNNI, ZedBoard profiling, ARM NEON, and the Pixel 6a. The [Tensor G1 runner](scripts/bench_tensor_g1.py) sweeps CPU execution modes and tile sizes. The [native NNAPI benchmark](scripts/bench_tensor_g1_tpu.cpp) targets the Pixel's Edge TPU with signed INT8. The CPU mode sweeps are in [results/tensor_g1](results/tensor_g1/). The [ZedBoard network benchmark](zedboard-network-bench/) contains the bare-metal comparison source.
