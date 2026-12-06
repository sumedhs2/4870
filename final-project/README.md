# Final project: Two INT8 accelerators on Zynq-7020

We built two versions of the accelerator to see where more MACs helped and where memory traffic set the limit. Both ran on the ZedBoard and were checked against a fixed-point ARM reference.

| Design | Clock | Post-route setup slack | Course CNN | Synthetic bottleneck |
| --- | ---: | ---: | ---: | ---: |
| [Lab 7 baseline](../lab7/) | 50 MHz | +3.995 ns | 687.680 ms | |
| [Four-lane accelerator](four-lane/) | 200 MHz | −5.424 ns | 199.763 ms | 5.051 ms |
| [12×12 systolic array](systolic-12x12/) | 50 MHz | +0.887 ns | 167.726 ms | 19.596 ms |
| 12×12 systolic array | 100 MHz | −4.541 ns | 114.911 ms | 14.313 ms |
| 12×12 systolic array | 200 MHz | −9.154 ns | Failed on image 1 | |

The four-lane design shares an activation across output channels and requantizes in hardware. It was faster on the small MobileNetV2-shaped block. The mesh computes multiple spatial positions and channels together, which paid off on the full CNN even with ARM-side tile packing and requantization.

The 50 MHz mesh met timing and matched **600/600 course-model logits** and **4,704/4,704 block output bytes**. Builds with negative slack are experimental. The CNN figures average three embedded images, and the bottleneck uses synthetic inputs and weights. Both figures include the host work and transfers required by the design.

The two implementation guides include the build commands, board logs, and post-route reports.
