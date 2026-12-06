# Lab 6 benchmark tools

| Tool | Purpose |
| --- | --- |
| [collect_tiling.py](collect_tiling.py) | Rebuilds the native executable with different tile sizes and records inference latency. |
| [bench_tensor_g1.py](bench_tensor_g1.py) | Builds and runs the Android CPU benchmark through ADB. |
| [bench_tensor_g1_tpu.cpp](bench_tensor_g1_tpu.cpp) | Runs a separate signed INT8 NNAPI benchmark against the Pixel TPU. |
| [create_vitis](create_vitis) | Creates a Vitis workspace from an XSA. |
| [flash_vitis](flash_vitis) | Builds and loads the application on the connected ZedBoard. |

For the board tools, work from the Lab 6 directory with Vitis 2020.1 available. Use a hardware export built for the target board:

```sh
./scripts/create_vitis -xsa_path path/to/design.xsa
./scripts/flash_vitis
```

The Vitis GUI and the command-line tools need separate workspaces if used concurrently. The data-upload helper reformats the target storage when called, so use it only to initialize a fresh lab card.
