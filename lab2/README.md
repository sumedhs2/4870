# Lab 2: C++ inference and fixed-point arithmetic

This lab implements the course CNN as a C++ inference program using Matthew Dwyer's CprE 487/587 framework. The main program constructs the model, loads the supplied weights and inputs, and runs the layers in order.

- [Model construction and inference](src/ML.cpp)
- [Fixed-point representation](src/Fixed.h)
- [Convolution, dense, pooling, and softmax implementations](src/layers/)
- [Build targets](Makefile) and [board scripts](scripts/README.md)

Run `make build` on a supported lab machine. The full model run needs the original model weights and image files. Lab 6 uses this workload to compare optimized inference paths.
