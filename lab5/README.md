# Lab 5: Integrate the MAC with the inference framework

This lab connects Matthew Dwyer's CprE 487/587 C++ framework to the ZedBoard accelerator. The inference code sets up the layers and chooses the arithmetic path. The driver and cache layer handle access to the hardware and reuse between calls.

| Entry point | Role |
| --- | --- |
| [Model runner](src/ML.cpp) | Loads the course model and runs inference |
| [MAC driver](src/MacDriver.h) | Connects layer code to the hardware interface |
| [Accelerator cache](src/AccelCache.h) | Tracks shared accelerator data |
| [Board support](zedboard/) | Host-to-board file transfer and setup |

Run `make help` for the host build and test targets. For the board build, use an XSA from the matching hardware design and the [Vitis scripts](scripts/README.md).
