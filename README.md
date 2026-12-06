# CPRE 4870 | Neural-network inference and FPGA acceleration

Iowa State University Team 3 coursework. The projects follow a CNN from training and fixed-point software inference to CPU optimization, RTL verification, and physical ZedBoard measurements.

| Work | What to look at |
| --- | --- |
| [Lab 1](lab1/) | Tiny ImageNet training notebook and CNN design |
| [Lab 2](lab2/) | C++ inference framework and fixed-point arithmetic |
| [Lab 3](lab3/) | Staged and pipelined MAC RTL, testbenches, and software harness |
| [Lab 5](lab5/) | DNN framework, accelerator interface, and ZedBoard support |
| [Lab 6](lab6/) | Tiling, threading, AVX-VNNI, ARM NEON, and a signed INT8 Tensor G1 TPU benchmark. See the [team report](lab6/report/lab6_report_team03.pdf) and [measurement tables](lab6/results/). |
| [Lab 7](lab7/) | Board-tested 50 MHz INT8 convolution and dense-layer accelerator with AXI CDMA, BRAM buffering, and RTL tests |
| [Final project](final-project/) | Configurable four-lane INT8 accelerator and a separate 12×12 systolic array, with measured timing and correctness on a physical ZedBoard |

Start with the [Lab 7 architecture](lab7/README.md#architecture) for the baseline design and the [final project comparison](final-project/README.md) for the performance trade-offs. The lab READMEs document toolchains and reproducible build steps. Physical results come from the recorded rack runs. Host and RTL tests cover separate parts of the design.
