# Team 3 12×12 systolic INT8 accelerator

We built a 12×12 INT8 mesh to process multiple spatial positions and
output channels together. It reuses the AXI DMA and AXI-Lite
convolution controller. The [four-lane design](../four-lane/) provides
the comparison point for the same two workloads.

## Data flow

~~~mermaid
flowchart LR
  ARM["C scheduler, tile packing and requantization"] <-->|AXI-Lite| CTRL["Tile controller, bias, accumulation and pooling"]
  DDR <-->|HP0 AXI DMA| BUF["Activation replicas and weight banks"]
  BUF -->|"12 activation bytes and 12 weight bytes per tap"| MESH["VHDL 12×12 systolic mesh"]
  MESH -->|"Signed 32-bit dot products"| CTRL
  CTRL -->|"Result banks"| DDR
~~~

Each processing element registers and forwards its activation east and
its weight south. Row and column skew align the matching tap at each
cell. A registered INT8 multiply feeds the signed 32-bit accumulator.
Twelve rows represent spatial positions, and twelve columns represent
output channels. The firmware uses groups of up to twelve channels for
convolutions. Taps stay within the existing activation and weight
buffer limits. The controller handles padding of partial mesh tiles,
accumulation across input-channel groups, and optional 2×2 pooling.
The separate input replicas supply the active spatial rows in parallel.
The DMA bridge transfers one signed operand per 32-bit bus word, and a
32-bit word per output. That layout and the repeated tile uploads
limit speed even when the mesh itself has enough MAC throughput.

This uses one shared PL clock for the mesh and its memory interfaces.
Peak tile compute is 7.2 GMAC/s at 50 MHz, 14.4 at 100 MHz, and 28.8 at
200 MHz. These are arithmetic peaks, excluding underfilled tiles,
tile fill and drain, DMA, result storage and CPU work.

## Build and test

Use Vivado/Vitis 2020.1 on the rack Linux host. Run from a clean build
directory outside the source tree:

    /remote/Xilinx/2020.1/Vivado/2020.1/bin/vivado -mode batch       -source /path/to/team3_systolic_12x12/project/scripts/build_systolic.tcl

Use SYSTOLIC_CLOCK_MHZ to select a frequency. The default is 50 MHz.
The build generates the course PS and board interfaces, adds the
DMA design, and writes reports and an XSA in the working directory's
build_reports folder. The suffix timed or experimental describes the
post-route setup and hold check. Experimental images should be treated
as bench trials.

Build with tools/build_app.tcl using the XSA and absolute source folder
as the two script arguments. Select -O2 for latency measurements. The
tools/test_rack.sh script takes the XSA and ELF and reports results
through JTAG on an assigned rack host.

A native C11 build of software/lab7_bringup.c with HOST_TEST exercises
the CPU model of the DMA and convolution controller. The XSim results
cover signed products, both array parameter sizes, partial tiles,
accumulation, ReLU, pooling, and the AXI Stream DMA bridge.

## Workloads

The course CNN runs the same three embedded images as the earlier
Team 3 project. It checks all 200 logits against the ARM fixed-point
reference for each input. The 12×12 version uses the earlier DMA
controller's int32 accumulation and performs activation
requantization on the ARM. The four-lane Team 3 firmware used FPGA
requantization and kept more activations on chip. Differences in
measured latency include these dataflow and software changes.

The second workload reuses the same MobileNetV2-shaped 14×14 INT8
bottleneck and deterministic tensors as the four-lane benchmark.
It uses the mesh for expansion, tiled depthwise and projection
convolutions. The CPU handles padding, requantization, ReLU6 and the
residual addition. Correctness is measured across all 4,704 output
bytes. This exercises one block with test weights.

## Measured ZedBoard results
| Build | Worst setup slack | Course CNN mean | MobileNetV2-shaped block | Board check |
| --- | ---: | ---: | ---: | --- |
| 50 MHz | +0.887 ns | 167.726 ms | 19.596 ms | 600/600 logits, 4704/4704 block bytes |
| 100 MHz | -4.541 ns | 114.911 ms | 14.313 ms | 600/600 logits, 4704/4704 block bytes |
| 200 MHz | -9.154 ns | — | — | Failed before completing image 1 |

The previous four-lane Team 3 design at 200 MHz ran the same course
CNN in 199.763 ms and the same synthetic bottleneck in 5.051 ms.
The 12×12 array improved the course workload in both passing builds.
The previous four-lane design remained faster for the small
bottleneck, with fewer transfers and on-chip requantization.

The 100 MHz run averaged 55.627 ms for uploads, 16.772 ms for
accelerator operations, and approximately 11.193 ms for readback
per full course inference. The rest includes packing, ARM-side
requantization and softmax, plus driver overhead. The worst 100 MHz
setup path ran from a shape register into the tile controller; the
100 MHz bench result remains outside timing specification.

The timing-clean 50 MHz implementation used 9,074 LUTs, 8,608
registers, 38 block RAM tiles and 151 DSP slices. Regenerate the XSA and
ELF with the 50 MHz build steps above. See the reports under
[50 MHz](results/50mhz/), [100 MHz](results/100mhz/), and
[200 MHz](results/200mhz/), along with the physical board logs in
[results](results/).
