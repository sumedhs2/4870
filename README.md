# CPRE 4870 coursework

Iowa State University team coursework on neural-network inference and hardware acceleration. The labs progress from model training and fixed-point inference through RTL verification, platform benchmarking, and FPGA accelerator bring-up.

| Lab | What to look at |
| --- | --- |
| [Lab 1](lab1/) | Tiny ImageNet CNN notebook. Start with the notebook to see the model and training workflow. |
| [Lab 2](lab2/) | C++ inference framework, fixed-point arithmetic, and model layers. |
| [Lab 3](lab3/) | Staged and pipelined multiply-accumulate RTL, testbenches, and a software test harness. |
| [Lab 5](lab5/) | Team DNN framework, accelerator interface, and ZedBoard support code. |
| [Lab 6](lab6/) | Benchmark and tiling work with Windows and ARM build inputs and platform comparison scripts. |
| [Lab 7](lab7/) | INT8 convolution accelerator, DMA and RTL tests, architecture diagrams, model export, and host bring-up. |

For a hardware walkthrough, start with the [Lab 7 architecture](lab7/design/) and then look at the [RTL and tests](lab7/hardware/) and [host software](lab7/software/). For build targets and tooling, see each lab’s included Makefile, scripts, or notebook.

This portfolio contains source from the fall team checkout and the course workspace. The projects rely on their original lab environment, including course data and, for hardware labs, the appropriate simulator or Vivado and ZedBoard setup. The portfolio snapshot has not been rebuilt end to end.
