# Team 3 INT8 accelerator for the ZedBoard

This standalone copy starts from the 200 MHz Lab 7 experiment. It uses
the ZedBoard's four-bank VHDL MAC array, with one, two, three or four
lanes enabled at run time. Each enabled lane computes a different output
channel and retains its signed 32-bit partial sum until the final tap.
The input byte is shared across the lanes; weights arrive from separate
banks. This maps directly to the starter's existing memory bandwidth.

## Hardware and software interface

~~~mermaid
flowchart LR
  ARM["ARM C++ scheduler"] -->|Configuration AXI-Lite| CFG["Shape, gain, bias, lane count"]
  DDR["DDR"] <--> CDMA["AXI CDMA"]
  CDMA <--> BRAM["Ping-pong activation banks"]
  CDMA --> WT["Four ping-pong weight bank pairs"]
  BRAM --> F["Address and tap stream"]
  WT --> F
  CFG --> F
  F --> PE["Switchable 1-4 INT8 MAC lanes"]
  CFG --> PE
  PE --> Q["Round-robin, requantization, optional pooling"]
  Q --> BRAM
~~~

Register 0x4C000008 holds the last active lane ID, from 0 through 3.
It resets to 3 and only accepts width changes while idle. Disabled lanes
consume no MAC work and produce no results. The combiner wraps at the
last enabled lane, and BRAM writeback completes after all enabled lanes
finish. Software sizes each group to the available output channels and
stages the next group in the alternate weight banks while the current
group runs. Width is selected at group boundaries and is independent of
post-processing and pooling. Activation banks swap between course-model
layers, keeping intermediate tensors on chip.

The ARM rounds the layer gain to unsigned Q0.32, packs signed INT8
weights, and folds a half-output-unit rounding correction into the
bias. The FPGA accumulates a signed dot product, shifts the scaled
product, optionally applies ReLU, adds the signed zero point and
saturates to INT8. A CPU implementation checks the resulting bytes
using the same arithmetic. The board also checks AXI-Lite, runs a
CDMA round trip, and publishes progress and results over JTAG.

## Workloads

1. Course CNN on the three embedded images. This is a full inference.
   The accelerator handles six convolutions, three max pools and two
   dense layers. The ARM handles softmax. All 200 outputs per image
   are compared to the fixed-point ARM reference. The app repeats the
   first image at one and two lanes to measure the speed/width tradeoff.
2. MobileNetV2-shaped inverted residual block. A deterministic signed
   INT8 input goes through a 14x14 expansion from 24 to 144 channels,
   padded 3x3 depthwise convolution, 1x1 projection back to 24 channels
   and a residual add. The FPGA runs all three convolutions. The ARM
   handles padding, ReLU6's upper clamp, and the residual add. Depthwise
   uses four-channel tiles with zero cross-channel weights in each tile.
   The shared engine computes 36 taps per output rather than 9 useful
   depthwise taps. Tiling avoids loading all 144 channels in each
   depthwise group; the extra groups require CDMA transfers.
   The checker compares 4,704 output bytes with an independent sparse
   depthwise CPU calculation. The weights and inputs are fixtures.

[Google's MobileNetV2 paper](https://openaccess.thecvf.com/content_cvpr_2018/papers/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.pdf)
reports roughly 300 million multiply-adds for the standard full model.
[Google Coral's benchmark](https://coral.ai/docs/edgetpu/benchmarks/)
reports 2.6 ms on its Edge TPU Dev Board for full 224x224 MobileNetV2
trained on ImageNet. Their time covers model execution. The ZedBoard
bottleneck benchmark covers one synthetic block with transfers and
ARM stages. Treat that and the course CNN as different workloads.
ImageNet inference, pretrained model accuracy and a same-network
Edge TPU comparison are outside these measurements.

## Measured rack results

The 200 MHz Team 3 bitstream completed the physical ZedBoard test.
All lane modes passed the RTL regression. On the board, four lanes
matched all 600 course-model logits across three images and all three
top classes matched the embedded FP32 predictions. The first image
also matched all 200 logits at one and two lanes.

| Mode | Scope | Measured latency | Correctness |
| --- | --- | ---: | --- |
| Four lanes | Course CNN, three images, mean | 199.763 ms | 600/600 logits |
| One lane | Course CNN, first image | 691.136 ms | 200/200 logits |
| Two lanes | Course CNN, first image | 363.400 ms | 200/200 logits |
| Four lanes | Course CNN, first image | 199.756 ms | 200/200 logits |
| Four lanes with ARM staging | MobileNetV2-shaped block | 5.051 ms | 4,704/4,704 bytes |
| ARM reference | Same MobileNetV2-shaped block | 141.393 ms | Comparison reference |

The MobileNetV2-shaped workload has about 1.61 million useful MACs.
The FPGA executes about 2.37 million including the zeros within the
four-channel depthwise tiles. The measured time includes the CDMA
transfers, padding, activation clipping and residual add.

Vivado verified an actual 200 MHz fabric clock. Post-route setup slack
was -5.424 ns, total negative slack was -8,852.370 ns across 6,206
endpoints, and worst hold slack was +0.018 ns. The functional rack pass
is evidence for this test and board; the build remains experimental.

The [raw JTAG result](rack-results/jtag_200mhz.log) records the board run.
The build steps below regenerate the ELF and XSA.

## Baselines on the rack

| Build | Workload | Mean end-to-end latency |
| --- | --- | ---: |
| Lab 7 four-MAC, 50 MHz | Course CNN, three images | 687.68 ms |
| Lab 7 four-MAC, overclocked 200 MHz | Course CNN, three images | 192.89 ms |

The 200 MHz baseline missed timing. The build script for this copy also
emits an experimental XSA when post-route setup timing fails. A
successful test at room conditions does not qualify timing over
voltage, temperature or different boards. Pipelining the activation
BRAM writeback and proving timing closure are prerequisites for a
reliable higher-frequency build.

## Build and test

From vivado on the lab host, use the Vivado 2020.1 batch entry point:

    /remote/Xilinx/2020.1/Vivado/2020.1/bin/vivado -mode batch -source build_bitstream.tcl

This writes lab7_200mhz_experimental.xsa and the timing reports.
Build the application against that XSA in Vitis, using DDR for linker
sections and Cortex-A9 core 0. The application uses lab7_main.cpp,
MLP.h and real_model_data.h. The tools directory also contains XSCT
build and board scripts. Build the benchmark with -O2.

The supplied GHDL runner checks the original four-lane fixture. The
Python testbench generator accepts a lane count from 1 through 4.
Run the generated VHDL testbench with its requested width to check
the tap, result and BRAM write signals, including suppression of
outputs from disabled lanes. A native build can run the software
reference by defining HOST_TEST.
