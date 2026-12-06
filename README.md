# CPRE 4870: From CNN inference to FPGA acceleration

Iowa State University, Team 3. I started with a small image classifier and worked through how much of its inference time came from arithmetic, memory access, and moving data to an accelerator. The course work moves from a C++ implementation to INT8 hardware on a ZedBoard.

## Hardware results

The [Lab 7 baseline](lab7/) ran the course CNN in **687.680 ms per image** at 50 MHz. The [final project's 12×12 systolic array](final-project/systolic-12x12/) cut that to **167.726 ms** at the same clock and met post-route timing. Both results come from physical board runs on the three embedded inputs. The systolic build matched all 600 logits against its fixed-point reference.

The [final project comparison](final-project/) also covers the four-lane design and the experimental 100 and 200 MHz runs. The trade-off was workload size. The mesh did better on the full course CNN, while the four-lane design needed fewer transfers for the smaller synthetic bottleneck.

## Labs

| Lab | Implementation |
| --- | --- |
| [1. Model training](lab1/) | Tiny ImageNet CNN notebook |
| [2. Inference framework](lab2/) | C++ layers and fixed-point arithmetic |
| [3. MAC datapaths](lab3/) | Staged and pipelined VHDL MACs, testbenches, and a C++ harness |
| [5. Hardware integration](lab5/) | C++ inference framework and ZedBoard acceleration path |
| [6. Inference profiling](lab6/) | Tiling, threading, AVX-VNNI, ARM NEON, and the Tensor G1 TPU |
| [7. INT8 accelerator](lab7/) | AXI CDMA, BRAM buffering, and an end-to-end ZedBoard benchmark |

Start with the [Lab 7 architecture diagrams](lab7/README.md#architecture) to follow a layer from the ARM scheduler through BRAM and the MACs.
