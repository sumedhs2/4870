# Final Project | INT8 acceleration on Zynq-7020

Team 3 developed two ZedBoard accelerators to compare the effects of data reuse, parallel MAC throughput, and host-to-FPGA transfers.

- [Configurable four-lane accelerator](four-lane/) shares a single activation across up to four output channels, double-buffers weights, and requantizes output on the FPGA.
- [12×12 systolic array](systolic-12x12/) maps 12 spatial positions and 12 output channels to a pipelined VHDL mesh. The ARM software packs tiles and requantizes results.

## Physical ZedBoard results

| Design | Clock | Worst setup slack | Course CNN mean | Synthetic MobileNetV2-shaped block |
| --- | ---: | ---: | ---: | ---: |
| [Lab 7 baseline](../lab7/) | 50 MHz | +3.995 ns | 687.680 ms | |
| Configurable four-lane | 200 MHz | −5.424 ns | 199.763 ms | 5.051 ms |
| 12×12 systolic | 50 MHz | +0.887 ns | 167.726 ms | 19.596 ms |
| 12×12 systolic | 100 MHz | −4.541 ns | 114.911 ms | 14.313 ms |
| 12×12 systolic | 200 MHz | −9.154 ns | Failed before first image completed | |

The timed 50 MHz systolic build matched all 600 course-model logits and all 4,704 synthetic block output bytes. The faster 100 MHz measurement is an experimental board result with negative setup slack. The four-lane design ran the smaller block faster because it used fewer transfers and requantized on the FPGA. Each comparison includes the CPU and data transfers required by that design.

The block benchmark uses deterministic input and weights. The course CNN runs three embedded images. The corresponding READMEs link each workload to the board logs and Vivado reports.
