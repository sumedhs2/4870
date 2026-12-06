# Lab 7 VHDL accelerator

This project uses the official course starter and its CDMA, BRAM banks,
AXI-Lite and AXI Stream interfaces. Four signed INT8 MACs accumulate
32-bit partial sums, one for each of the four weight banks.

## Build and run

From the vivado directory on the lab Linux host, run:

    /remote/Xilinx/2020.1/Vivado/2020.1/bin/vivado -mode batch -source build_bitstream.tcl

For GUI project generation, source lab7_template.tcl. The generated
top is conv_accelerator_bd_wrapper. The batch build exports
vivado/lab7_template.xsa and writes timing and utilization reports.
Generate the project in a fresh working directory when rebuilding.

In Vitis 2020.1, create a standalone Empty Application for
ps7_cortexa9_0 using this XSA. Copy lab7_main.cpp, MLP.h, and
real_model_data.h to src and keep the linker sections in DDR. Launch
on hardware over JTAG with FPGA programming and PS initialization
enabled. Use UART at 115200 8N1.

The app checks AXI-Lite idle and performs a DDR-to-BRAM round trip over
CDMA. Then it times the CPU and FPGA on three embedded images and
checks all 200 logits per image. It reports latency, throughput,
speedup and agreement with the embedded FP32 top predictions.

## Architecture

~~~mermaid
flowchart LR
  ARM["ARM: configure, stage filters, softmax"] -->|AXI-Lite| CFG["Control and shape registers"]
  ARM --> DDR["PS DDR"]
  DDR <-->|HP0| CDMA["AXI CDMA"]
  CDMA <-->|32-bit transfers| ACT["Two 128 KiB activation banks"]
  CDMA --> FIL["Four pairs of 2 KiB weight banks"]
  CFG --> CORE["Convolution / dense engine"]
  ACT -->|Input bank| CORE
  FIL -->|Four active weight banks| CORE
  CORE -->|Output bank| ACT
~~~

~~~mermaid
flowchart LR
  INDEX["Index generator"] -->|Byte addresses and TLAST| RD["BRAM stream provider"]
  RD -->|Shared activation and four weights| MAC["Four pipelined MACs"]
  MAC -->|32-bit dot products| MUX["Buffered round-robin combiner"]
  MUX -->|Dot product and channel ID| Q["Scale, ReLU, zero point, saturation"]
  Q -->|INT8 and channel ID| STORE["Output address, 2x2 max, word read-modify-write"]
  STORE -->|Last write committed| DONE["conv_complete"]
~~~

The input is CHW. A stream transfer occurs on TVALID and TREADY;
addresses and payload hold during stalls. The MAC keeps its output
partial sum local until TLAST. Each result is tagged with its channel
ID. Output storage uses separate position counters for each channel.
It preserves neighboring bytes in the 32-bit BRAM word. The first
pixel of a 2x2 window initializes the pooled byte and the remaining
three update its maximum.

The ARM stages the next four filters in the alternate banks while the
current group runs. Activation roles swap after each layer, so even
the two dense layers consume the previous layer's output directly in
BRAM. The Dense 1 filters are reordered to match CHW activations. Final
logits use signed bytes in units of 1/8 logit before ARM softmax.

## Control and configuration

AXI-Lite offsets are relative to 0x4C000000.

| Offset or signal | Source | Effect |
| --- | --- | --- |
| 0x00 bit 0 | ARM writes zero; output storage completes | Starts inference for one four-channel group; reads one when idle |
| 0x04 bits 0–1 | ARM | Swap filter banks and activation banks |
| 0x04 bits 2–3 | ARM | Enable 2x2 pooling and ReLU |
| 0x0C–0x14 | ARM | Filter width, height and input channels |
| 0x18–0x1C | ARM | Output width and height before pooling |
| 0x20–0x2C | ARM | Input address increments for loop boundaries |
| 0x30–0x34 | ARM | Stored elements per channel and initial output byte offset |
| 0x38–0x44 | ARM | Four initial accumulator biases |
| 0x48–0x4C | ARM | Q0.32 unsigned scale and signed INT8 output zero point |
| accelerator_controls_activation_bram | Configuration block | Gives the engine ownership of activation BRAM while running |
| TVALID, TREADY | Stream producer and consumer | Jointly enable a transfer |
| TLAST, TID | Index generator and output combiner | Final tap or result marker and channel ID |
| BRAM_en, BRAM_we | BRAM reader and output storage | Enable access and select the word write |
| clk, rst | PS and peripheral reset | 50 MHz fabric clock and synchronous reset |
| conv_complete | Output storage | Returns the engine to idle after the final write |

## Convolution 2 analysis

A 60x60x32 input and 32 filters of 5x5x32 produce 56x56x32 values
before pooling. This layer uses 80,281,600 MACs, or 160,563,200
multiply/add operations, plus 75,264 max comparisons. Unique input,
weight, bias and pooled-output data total 115,200, 25,600, 128 and
25,088 bytes respectively.

A CPU loop loading two signed bytes per MAC consumes 160,563,200
operand bytes before cache reuse. If an uncached CPU at 666 MHz
uses four cycles excluding memory and pays two serialized 50 ns
loads, compute costs about 6 ns/MAC and memory costs 100 ns/MAC.
Those assumptions predict an uncached memory bottleneck. Compare
the actual cached ARM run using measured board data.

The FPGA shares one input across four MACs, for five useful operand
bytes per tap or 1.25 bytes/MAC before accounting for word fetches.
Its output-stationary tile covers one spatial position and four
channels, with 800 taps. At 50 MHz, the peak is 200 MMAC/s and the
ideal tap time for this layer is 401.408 ms. Fill, writeback, BRAM
stalls and CDMA add overhead. Short filters can be limited by
writeback, which takes four clocks per accepted INT8 output.

## Verification and report data

Run sh tb/run_ghdl.sh for the starter regression. Define HOST_TEST
to build lab7_main.cpp without the board BSP and run the CPU path.
The checked host reference agreed with all three embedded FP32
top predictions. These images provide prediction agreement.

## Physical ZedBoard results

Verified on xilinx-3 on December 4, 2026, with Vivado/Vitis 2020.1,
the 50 MHz bitstream, and ARM software compiled with -O2. The AXI-Lite
and CDMA smoke test passed. JTAG collected the benchmark because the
rack USB serial device was unavailable while the hardware server used it.

| Image | ARM CPU (ms) | FPGA path (ms) | Predicted class | Matching logits |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3690.569 | 687.654 | 163 | 200/200 |
| 2 | 3690.233 | 687.718 | 160 | 200/200 |
| 3 | 3689.843 | 687.667 | 40 | 200/200 |

The FPGA path averaged 687.680 ms per image (1.45 images/s), 5.37x
faster than this application's ARM reference. All three predictions
agreed with the embedded FP32 predictions. Labeled data is required
to report classification accuracy. Post-route setup slack was
+3.995 ns and hold slack was +0.035 ns.

See [the JTAG report](rack-results/jtag_report.log) for raw measurements
in microseconds. Rebuild the ELF and XSA using the steps above. The
[timing](vivado/lab7_timing.rpt) and [utilization](vivado/lab7_utilization.rpt)
reports describe the tested hardware platform.
