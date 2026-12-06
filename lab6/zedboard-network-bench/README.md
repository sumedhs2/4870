# Lab 6: Bare-metal network benchmarks

These Vitis programs measure full-network inference and Conv2 in isolation on the ZedBoard. They read model assets from the same FatFs `data/` directory as the course inference program.

| Application | Input |
| --- | --- |
| [Full network](src/zedboard_full_network_bench.c) | `data/image_0.bin`, the convolution and dense weights, and `data/image_0_data/layer_11_output.bin` |
| [Conv2](src/zedboard_conv2_bench.c) | `data/image_0_data/layer_0_output.bin`, Conv2 weights and biases, and `data/image_0_data/layer_1_output.bin` |

Build one source file at a time in a standalone Vitis application. Each has its own `main`. Use the original course data and keep the compiler flags fixed when comparing variants. The benchmark runs a warm-up and 100 timed iterations.

Save the board's serial output and run:

```sh
python tools/analyze_results.py zedboard_uart.txt
```

The CSV output distinguishes full inference from Conv2-only measurements. These programs measure FP32 CPU implementations. The INT8 VNNI and TPU runs are separate experiments.
